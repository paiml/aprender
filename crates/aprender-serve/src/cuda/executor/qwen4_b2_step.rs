//! Q4-CUDA-08g (#8079): Fused B=2 GDN + MoE layer step executors over `Qwen4B2FastKernels`.
use crate::cuda::executor::qwen4_b2_runner::Qwen4B2FastKernels;
use crate::qwen4_b2_plan::{validate_b2_moe_routing, Qwen4B2KernelSpec};
use crate::qwen4_b2_step_plan::{check_gdn_b2_lens, check_moe_b2_lens};
use crate::qwen4_gpu_plan::{combine_launch_sync_generic, run_launch_then_sync};
use std::ffi::c_void;
use trueno_gpu::driver::{CudaStream, GpuBuffer, LaunchConfig};
use trueno_gpu::GpuError;
#[rustfmt::skip]
fn spec_cfg(s: Qwen4B2KernelSpec) -> LaunchConfig { LaunchConfig { grid: s.grid, block: s.block, shared_mem: s.shared_mem_bytes } }
/// Borrowed GPU buffers for a single B=2 fused GDN recurrent decode step.
#[rustfmt::skip]
pub struct Qwen4B2GdnBuffers<'a> {
    #[doc = "Slot 0 Q."] pub q0: &'a GpuBuffer<f32>, #[doc = "Slot 0 K."] pub k0: &'a GpuBuffer<f32>, #[doc = "Slot 0 V."] pub v0: &'a GpuBuffer<f32>,
    #[doc = "Slot 0 alpha."] pub al0: &'a GpuBuffer<f32>, #[doc = "Slot 0 beta raw."] pub br0: &'a GpuBuffer<f32>,
    #[doc = "Slot 1 Q."] pub q1: &'a GpuBuffer<f32>, #[doc = "Slot 1 K."] pub k1: &'a GpuBuffer<f32>, #[doc = "Slot 1 V."] pub v1: &'a GpuBuffer<f32>,
    #[doc = "Slot 1 alpha."] pub al1: &'a GpuBuffer<f32>, #[doc = "Slot 1 beta raw."] pub br1: &'a GpuBuffer<f32>,
    #[doc = "dt_bias."] pub dt_bias: &'a GpuBuffer<f32>, #[doc = "ssm_a."] pub ssm_a: &'a GpuBuffer<f32>,
    #[doc = "Recurrent state `[nv, dv, dk]`."] pub state: &'a mut GpuBuffer<f32>,
    #[doc = "Slot 0 output."] pub o0: &'a mut GpuBuffer<f32>, #[doc = "Slot 1 output."] pub o1: &'a mut GpuBuffer<f32>,
}
/// Borrowed GPU buffers for a fused B=2 MoE step (shared-expert gate+up, routed gate+up, down+shared).
#[rustfmt::skip]
pub struct Qwen4B2MoeBuffers<'a> {
    #[doc = "Slot 0 input."] pub x0: &'a GpuBuffer<f32>, #[doc = "Slot 1 input."] pub x1: &'a GpuBuffer<f32>,
    #[doc = "Routed gate experts Q8_0."] pub gate_exps: &'a GpuBuffer<u8>, #[doc = "Routed up experts Q8_0."] pub up_exps: &'a GpuBuffer<u8>,
    #[doc = "Routed down experts Q8_0."] pub down_exps: &'a GpuBuffer<u8>,
    #[doc = "Shared gate Q8_0."] pub sh_gate: &'a GpuBuffer<u8>, #[doc = "Shared up Q8_0."] pub sh_up: &'a GpuBuffer<u8>, #[doc = "Shared down Q8_0."] pub sh_down: &'a GpuBuffer<u8>,
    #[doc = "Top-k expert IDs."] pub top_ids: &'a GpuBuffer<u32>, #[doc = "Top-k routing weights."] pub top_weights: &'a GpuBuffer<f32>,
    #[doc = "Shared-expert gate scalar `[1]`."] pub shexp_gate: &'a GpuBuffer<f32>,
    #[doc = "Slot 0 routed hidden `[tk * nf]`."] pub hid0: &'a mut GpuBuffer<f32>, #[doc = "Slot 1 routed hidden `[tk * nf]`."] pub hid1: &'a mut GpuBuffer<f32>,
    #[doc = "Slot 0 shared hidden `[nf]`."] pub sh_hid0: &'a mut GpuBuffer<f32>, #[doc = "Slot 1 shared hidden `[nf]`."] pub sh_hid1: &'a mut GpuBuffer<f32>,
    #[doc = "Slot 0 MoE output `[h]`."] pub out0: &'a mut GpuBuffer<f32>, #[doc = "Slot 1 MoE output `[h]`."] pub out1: &'a mut GpuBuffer<f32>,
}
/// Launch fused B=2 GDN recurrent state update (`qwen4_fused_gdn_decode2_tiled`) with unconditional sync.
#[rustfmt::skip]
pub fn run_gdn_decode2(k: &mut Qwen4B2FastKernels, stream: &CudaStream, b: &mut Qwen4B2GdnBuffers<'_>) -> Result<(), GpuError> {
    let cfg = k.config();
    check_gdn_b2_lens([b.q0.len(), b.k0.len(), b.q1.len(), b.k1.len()], [b.v0.len(), b.v1.len(), b.o0.len(), b.o1.len()], [b.al0.len(), b.br0.len(), b.al1.len(), b.br1.len(), b.dt_bias.len(), b.ssm_a.len()], b.state.len(), &cfg).map_err(GpuError::InvalidLaunchConfig)?;
    let (mut pq0, mut pk0, mut pv0, mut pa0, mut pb0) = (b.q0.as_ptr(), b.k0.as_ptr(), b.v0.as_ptr(), b.al0.as_ptr(), b.br0.as_ptr());
    let (mut pq1, mut pk1, mut pv1, mut pa1, mut pb1) = (b.q1.as_ptr(), b.k1.as_ptr(), b.v1.as_ptr(), b.al1.as_ptr(), b.br1.as_ptr());
    let (mut pdt, mut pa, mut pst, mut po0, mut po1) = (b.dt_bias.as_ptr(), b.ssm_a.as_ptr(), b.state.as_ptr(), b.o0.as_ptr(), b.o1.as_ptr());
    let mut args: [*mut c_void; 15] = [(&raw mut pq0).cast(), (&raw mut pk0).cast(), (&raw mut pv0).cast(), (&raw mut pa0).cast(), (&raw mut pb0).cast(), (&raw mut pq1).cast(), (&raw mut pk1).cast(), (&raw mut pv1).cast(), (&raw mut pa1).cast(), (&raw mut pb1).cast(), (&raw mut pdt).cast(), (&raw mut pa).cast(), (&raw mut pst).cast(), (&raw mut po0).cast(), (&raw mut po1).cast()];
    let (sp, m) = (k.plan().gdn_decode2, &mut k.gdn_decode2);
    // SAFETY: Buffer lengths were validated by check_gdn_b2_lens; stream syncs unconditionally.
    run_launch_then_sync(|| unsafe { stream.launch_kernel(m, sp.name, &spec_cfg(sp), &mut args) }, || stream.synchronize(), GpuError::InvalidLaunchConfig)
}
/// Launch fused B=2 MoE (`shexp_gate_up2` + `moe_gate_up2` + `moe_down_shared2`) with unconditional sync.
#[rustfmt::skip]
pub fn run_moe_b2_fused(k: &mut Qwen4B2FastKernels, stream: &CudaStream, b: &mut Qwen4B2MoeBuffers<'_>) -> Result<(), GpuError> {
    let (cfg, plan) = (k.config(), k.plan());
    check_moe_b2_lens([b.x0.len(), b.x1.len()], [b.hid0.len(), b.hid1.len()], [b.sh_hid0.len(), b.sh_hid1.len()], [b.out0.len(), b.out1.len()], [b.gate_exps.len(), b.up_exps.len(), b.down_exps.len(), b.sh_gate.len(), b.sh_up.len(), b.sh_down.len()], [b.top_ids.len(), b.top_weights.len(), b.shexp_gate.len()], &cfg).map_err(GpuError::InvalidLaunchConfig)?;
    let (mut host_ids, mut host_wts) = (vec![0u32; b.top_ids.len()], vec![0.0f32; b.top_weights.len()]);
    b.top_ids.copy_to_host(&mut host_ids)?;
    b.top_weights.copy_to_host(&mut host_wts)?;
    let tk = cfg.top_k() as usize;
    validate_b2_moe_routing(&host_ids[..tk], &host_wts[..tk], &cfg).map_err(GpuError::InvalidLaunchConfig)?;
    let (mut px0, mut px1, mut pge, mut pue, mut pde) = (b.x0.as_ptr(), b.x1.as_ptr(), b.gate_exps.as_ptr(), b.up_exps.as_ptr(), b.down_exps.as_ptr());
    let (mut psg, mut psu, mut psd, mut pids, mut pwts, mut psgate) = (b.sh_gate.as_ptr(), b.sh_up.as_ptr(), b.sh_down.as_ptr(), b.top_ids.as_ptr(), b.top_weights.as_ptr(), b.shexp_gate.as_ptr());
    let (mut ph0, mut ph1, mut psh0, mut psh1, mut po0, mut po1) = (b.hid0.as_ptr(), b.hid1.as_ptr(), b.sh_hid0.as_ptr(), b.sh_hid1.as_ptr(), b.out0.as_ptr(), b.out1.as_ptr());
    let (mut h_dim, mut nf_dim) = (cfg.n_embd(), cfg.n_ff());
    let mut a_sh: [*mut c_void; 8] = [(&raw mut psg).cast(), (&raw mut psu).cast(), (&raw mut px0).cast(), (&raw mut px1).cast(), (&raw mut psh0).cast(), (&raw mut psh1).cast(), (&raw mut h_dim).cast(), (&raw mut nf_dim).cast()];
    let mut a_gu: [*mut c_void; 7] = [(&raw mut px0).cast(), (&raw mut px1).cast(), (&raw mut pge).cast(), (&raw mut pue).cast(), (&raw mut pids).cast(), (&raw mut ph0).cast(), (&raw mut ph1).cast()];
    let mut a_dn: [*mut c_void; 11] = [(&raw mut ph0).cast(), (&raw mut ph1).cast(), (&raw mut pde).cast(), (&raw mut pids).cast(), (&raw mut pwts).cast(), (&raw mut psh0).cast(), (&raw mut psh1).cast(), (&raw mut psd).cast(), (&raw mut psgate).cast(), (&raw mut po0).cast(), (&raw mut po1).cast()];
    // SAFETY: All MoE buffer lengths and routing IDs were validated above; stream syncs unconditionally below.
    let launch_res = unsafe {
        stream.launch_kernel(&mut k.shexp_gate_up2, plan.shexp_gate_up2.name, &spec_cfg(plan.shexp_gate_up2), &mut a_sh)
            .and_then(|()| stream.launch_kernel(&mut k.moe_gate_up2, plan.moe_gate_up2.name, &spec_cfg(plan.moe_gate_up2), &mut a_gu))
            .and_then(|()| stream.launch_kernel(&mut k.moe_down_shared2, plan.moe_down_shared2.name, &spec_cfg(plan.moe_down_shared2), &mut a_dn))
    };
    combine_launch_sync_generic(launch_res, stream.synchronize(), GpuError::InvalidLaunchConfig)
}
#[cfg(test)]
#[path = "qwen4_b2_step_tests.rs"]
mod tests;
