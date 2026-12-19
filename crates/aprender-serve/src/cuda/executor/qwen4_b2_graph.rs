//! Q4-CUDA-08j (#8079): Single `cudaGraphExec_t` 8-node B=2 Qwen4 MTP decode driver over `Qwen4B2GpuSession`.
use crate::cuda::executor::qwen4_b2_session::{Qwen4B2GdnSlot0Buffers, Qwen4B2GpuSession};
use crate::qwen4_b2_graph_plan::{
    build_b2_graph_report, check_b2_graph_lm_lens, Qwen4B2GraphBenchReport,
};
use crate::qwen4_b2_plan::{validate_b2_moe_routing, Qwen4B2Config, Qwen4B2KernelSpec};
use crate::qwen4_b2_step_plan::{check_gdn_b2_lens, check_moe_b2_lens, Qwen4MtpVerifyOutcome};
use crate::qwen4_decode_graph_plan::{finish_capture, run_capture_seq};
use std::ffi::c_void;
use std::time::Instant;
use trueno_gpu::driver::{
    CaptureMode, CudaContext, CudaGraphExec, CudaStream, GpuBuffer, LaunchConfig,
};
use trueno_gpu::GpuError;
#[rustfmt::skip]
fn bad(msg: impl Into<String>) -> GpuError { GpuError::InvalidLaunchConfig(msg.into()) }
#[rustfmt::skip]
fn spec_cfg(s: Qwen4B2KernelSpec) -> LaunchConfig { LaunchConfig { grid: s.grid, block: s.block, shared_mem: s.shared_mem_bytes } }
/// Owned GPU buffers baked into the 8-node B=2 `cudaGraphExec_t` (dropped AFTER `graph_exec`).
#[rustfmt::skip]
pub struct Qwen4B2GraphOwnedBuffers {
    #[doc = "Slot 0 Q."] pub q0: GpuBuffer<f32>, #[doc = "Slot 0 K."] pub k0: GpuBuffer<f32>, #[doc = "Slot 0 V."] pub v0: GpuBuffer<f32>,
    #[doc = "Slot 0 alpha."] pub al0: GpuBuffer<f32>, #[doc = "Slot 0 beta raw."] pub br0: GpuBuffer<f32>,
    #[doc = "Slot 1 Q."] pub q1: GpuBuffer<f32>, #[doc = "Slot 1 K."] pub k1: GpuBuffer<f32>, #[doc = "Slot 1 V."] pub v1: GpuBuffer<f32>,
    #[doc = "Slot 1 alpha."] pub al1: GpuBuffer<f32>, #[doc = "Slot 1 beta raw."] pub br1: GpuBuffer<f32>,
    #[doc = "dt_bias."] pub dt_bias: GpuBuffer<f32>, #[doc = "ssm_a."] pub ssm_a: GpuBuffer<f32>,
    #[doc = "GDN out0."] pub gdn_o0: GpuBuffer<f32>, #[doc = "GDN out1."] pub gdn_o1: GpuBuffer<f32>, #[doc = "MoE x0."] pub x0: GpuBuffer<f32>, #[doc = "MoE x1."] pub x1: GpuBuffer<f32>,
    #[doc = "Gate exps Q8_0."] pub gate_exps: GpuBuffer<u8>, #[doc = "Up exps Q8_0."] pub up_exps: GpuBuffer<u8>, #[doc = "Down exps Q8_0."] pub down_exps: GpuBuffer<u8>,
    #[doc = "Shared gate Q8_0."] pub sh_gate: GpuBuffer<u8>, #[doc = "Shared up Q8_0."] pub sh_up: GpuBuffer<u8>, #[doc = "Shared down Q8_0."] pub sh_down: GpuBuffer<u8>,
    #[doc = "Top-k IDs."] pub top_ids: GpuBuffer<u32>, #[doc = "Top-k weights."] pub top_weights: GpuBuffer<f32>, #[doc = "Shared gate scalar."] pub shexp_gate: GpuBuffer<f32>,
    #[doc = "MoE hid0."] pub hid0: GpuBuffer<f32>, #[doc = "MoE hid1."] pub hid1: GpuBuffer<f32>, #[doc = "Shared hid0."] pub sh_hid0: GpuBuffer<f32>, #[doc = "Shared hid1."] pub sh_hid1: GpuBuffer<f32>,
    #[doc = "MoE out0 / LM in0."] pub out0: GpuBuffer<f32>, #[doc = "MoE out1 / LM in1."] pub out1: GpuBuffer<f32>, #[doc = "LM-head BF16 weights."] pub w_lm: GpuBuffer<u16>,
    #[doc = "Slot 0 logits."] pub logits0: GpuBuffer<f32>, #[doc = "Slot 1 logits."] pub logits1: GpuBuffer<f32>, #[doc = "Slot 0 argmax ID."] pub out_id0: GpuBuffer<u32>, #[doc = "Slot 1 argmax ID."] pub out_id1: GpuBuffer<u32>,
}
/// Single-graph B=2 MTP decode driver (`graph_exec` dropped first, before `buffers` and `session`).
#[rustfmt::skip]
pub struct Qwen4B2GraphDriver {
    graph_exec: Option<CudaGraphExec>, buffers: Option<Qwen4B2GraphOwnedBuffers>,
    session: Qwen4B2GpuSession, replay_count: u64, elapsed_ms: f64,
}
#[rustfmt::skip]
impl Qwen4B2GraphDriver {
    /// Initialize a 1-GDN-layer B=2 CUDA Graph MTP driver on `cuMemAlloc` device memory.
    pub fn new(ctx: &CudaContext, cfg: Qwen4B2Config, max_seq: u32, mtp_enabled: bool) -> Result<Self, GpuError> {
        let session = Qwen4B2GpuSession::new(ctx, cfg, 1, 0, max_seq, mtp_enabled)?;
        Ok(Self { graph_exec: None, buffers: None, session, replay_count: 0, elapsed_ms: 0.0 })
    }
    #[doc = "Update B=2 MoE hidden inputs in-place without replacing device allocations or re-capturing."]
    pub fn update_moe_inputs(&mut self, stream: &CudaStream, x0: &[f32], x1: &[f32]) -> Result<(), GpuError> {
        let h = self.session.config().n_embd() as usize;
        if x0.len() != h || x1.len() != h { return Err(bad("b2_graph moe input length mismatch")); }
        let b = self.buffers.as_mut().ok_or_else(|| bad("b2 graph not captured"))?;
        stream.synchronize()?; b.x0.copy_from_host(x0)?; b.x1.copy_from_host(x1)
    }
    #[doc = "Validate and update B=2 MoE routing IDs/weights in-place without re-capturing (atomic on error)."]
    pub fn update_routing(&mut self, stream: &CudaStream, top_ids: &[u32], top_weights: &[f32]) -> Result<(), GpuError> {
        validate_b2_moe_routing(top_ids, top_weights, &self.session.config()).map_err(bad)?;
        let b = self.buffers.as_mut().ok_or_else(|| bad("b2 graph not captured"))?;
        stream.synchronize()?; b.top_ids.copy_from_host(top_ids)?; b.top_weights.copy_from_host(top_weights)
    }
    #[doc = "Borrow underlying GPU session."] #[must_use] pub fn session(&self) -> &Qwen4B2GpuSession { &self.session }
    #[doc = "Build an honest `Qwen4B2GraphBenchReport` using wall-clock replay timing measured by `Instant`."] #[must_use] pub fn report(&self) -> Qwen4B2GraphBenchReport {
        build_b2_graph_report(self.graph_exec.is_some(), self.replay_count, self.session.telemetry(), self.elapsed_ms)
    }
    fn validate_buffers(&self, b: &Qwen4B2GraphOwnedBuffers) -> Result<(), GpuError> {
        let cfg = self.session.config();
        check_gdn_b2_lens([b.q0.len(), b.k0.len(), b.q1.len(), b.k1.len()], [b.v0.len(), b.v1.len(), b.gdn_o0.len(), b.gdn_o1.len()], [b.al0.len(), b.br0.len(), b.al1.len(), b.br1.len(), b.dt_bias.len(), b.ssm_a.len()], self.session.gdn_states()[0].len(), &cfg).map_err(bad)?;
        check_moe_b2_lens([b.x0.len(), b.x1.len()], [b.hid0.len(), b.hid1.len()], [b.sh_hid0.len(), b.sh_hid1.len()], [b.out0.len(), b.out1.len()], [b.gate_exps.len(), b.up_exps.len(), b.down_exps.len(), b.sh_gate.len(), b.sh_up.len(), b.sh_down.len()], [b.top_ids.len(), b.top_weights.len(), b.shexp_gate.len()], &cfg).map_err(bad)?;
        check_b2_graph_lm_lens(b.w_lm.len(), [b.logits0.len(), b.logits1.len()], [b.out_id0.len(), b.out_id1.len()], &cfg).map_err(bad)?;
        let (mut ids, mut wts) = (vec![0u32; b.top_ids.len()], vec![0.0f32; b.top_weights.len()]);
        b.top_ids.copy_to_host(&mut ids)?; b.top_weights.copy_to_host(&mut wts)?;
        let tk = cfg.top_k() as usize;
        validate_b2_moe_routing(&ids[..tk], &wts[..tk], &cfg).map_err(bad)
    }
    fn enqueue_b2_graph_nodes(&mut self, stream: &CudaStream, b: &Qwen4B2GraphOwnedBuffers) -> Result<(), GpuError> {
        let st_ptr = self.session.gdn_states()[0].as_ptr();
        let k = self.session.kernels_mut();
        let (cfg, plan) = (k.config(), k.plan());
        let (mut pq0, mut pk0, mut pv0, mut pa0, mut pb0) = (b.q0.as_ptr(), b.k0.as_ptr(), b.v0.as_ptr(), b.al0.as_ptr(), b.br0.as_ptr());
        let (mut pq1, mut pk1, mut pv1, mut pa1, mut pb1) = (b.q1.as_ptr(), b.k1.as_ptr(), b.v1.as_ptr(), b.al1.as_ptr(), b.br1.as_ptr());
        let (mut pdt, mut pa, mut pst, mut pgo0, mut pgo1) = (b.dt_bias.as_ptr(), b.ssm_a.as_ptr(), st_ptr, b.gdn_o0.as_ptr(), b.gdn_o1.as_ptr());
        let mut a_gdn: [*mut c_void; 15] = [(&raw mut pq0).cast(), (&raw mut pk0).cast(), (&raw mut pv0).cast(), (&raw mut pa0).cast(), (&raw mut pb0).cast(), (&raw mut pq1).cast(), (&raw mut pk1).cast(), (&raw mut pv1).cast(), (&raw mut pa1).cast(), (&raw mut pb1).cast(), (&raw mut pdt).cast(), (&raw mut pa).cast(), (&raw mut pst).cast(), (&raw mut pgo0).cast(), (&raw mut pgo1).cast()];
        let (mut px0, mut px1, mut pge, mut pue, mut pde) = (b.x0.as_ptr(), b.x1.as_ptr(), b.gate_exps.as_ptr(), b.up_exps.as_ptr(), b.down_exps.as_ptr());
        let (mut psg, mut psu, mut psd, mut pids, mut pwts, mut psgate) = (b.sh_gate.as_ptr(), b.sh_up.as_ptr(), b.sh_down.as_ptr(), b.top_ids.as_ptr(), b.top_weights.as_ptr(), b.shexp_gate.as_ptr());
        let (mut ph0, mut ph1, mut psh0, mut psh1, mut po0, mut po1) = (b.hid0.as_ptr(), b.hid1.as_ptr(), b.sh_hid0.as_ptr(), b.sh_hid1.as_ptr(), b.out0.as_ptr(), b.out1.as_ptr());
        let (mut h_d, mut nf_d) = (cfg.n_embd(), cfg.n_ff());
        let mut a_sh: [*mut c_void; 8] = [(&raw mut psg).cast(), (&raw mut psu).cast(), (&raw mut px0).cast(), (&raw mut px1).cast(), (&raw mut psh0).cast(), (&raw mut psh1).cast(), (&raw mut h_d).cast(), (&raw mut nf_d).cast()];
        let mut a_gu: [*mut c_void; 7] = [(&raw mut px0).cast(), (&raw mut px1).cast(), (&raw mut pge).cast(), (&raw mut pue).cast(), (&raw mut pids).cast(), (&raw mut ph0).cast(), (&raw mut ph1).cast()];
        let mut a_dn: [*mut c_void; 11] = [(&raw mut ph0).cast(), (&raw mut ph1).cast(), (&raw mut pde).cast(), (&raw mut pids).cast(), (&raw mut pwts).cast(), (&raw mut psh0).cast(), (&raw mut psh1).cast(), (&raw mut psd).cast(), (&raw mut psgate).cast(), (&raw mut po0).cast(), (&raw mut po1).cast()];
        let (mut pwlm, mut pl0, mut pl1, mut pid0, mut pid1) = (b.w_lm.as_ptr(), b.logits0.as_ptr(), b.logits1.as_ptr(), b.out_id0.as_ptr(), b.out_id1.as_ptr());
        let mut a_lm0: [*mut c_void; 3] = [(&raw mut pwlm).cast(), (&raw mut po0).cast(), (&raw mut pl0).cast()];
        let mut a_lm1: [*mut c_void; 3] = [(&raw mut pwlm).cast(), (&raw mut po1).cast(), (&raw mut pl1).cast()];
        let mut a_am0: [*mut c_void; 2] = [(&raw mut pl0).cast(), (&raw mut pid0).cast()];
        let mut a_am1: [*mut c_void; 2] = [(&raw mut pl1).cast(), (&raw mut pid1).cast()];
        // SAFETY: All device pointers come from validated `Qwen4B2GraphOwnedBuffers` owned by `self` and resident `gdn_states[0]`.
        unsafe {
            stream.launch_kernel(&mut k.gdn_decode2, plan.gdn_decode2.name, &spec_cfg(plan.gdn_decode2), &mut a_gdn)?;
            stream.launch_kernel(&mut k.shexp_gate_up2, plan.shexp_gate_up2.name, &spec_cfg(plan.shexp_gate_up2), &mut a_sh)?;
            stream.launch_kernel(&mut k.moe_gate_up2, plan.moe_gate_up2.name, &spec_cfg(plan.moe_gate_up2), &mut a_gu)?;
            stream.launch_kernel(&mut k.moe_down_shared2, plan.moe_down_shared2.name, &spec_cfg(plan.moe_down_shared2), &mut a_dn)?;
            stream.launch_kernel(&mut k.lm_head_bf16, plan.lm_head_bf16.name, &spec_cfg(plan.lm_head_bf16), &mut a_lm0)?;
            stream.launch_kernel(&mut k.lm_head_bf16, plan.lm_head_bf16.name, &spec_cfg(plan.lm_head_bf16), &mut a_lm1)?;
            stream.launch_kernel(&mut k.device_argmax, plan.device_argmax.name, &spec_cfg(plan.device_argmax), &mut a_am0)?;
            stream.launch_kernel(&mut k.device_argmax, plan.device_argmax.name, &spec_cfg(plan.device_argmax), &mut a_am1)
        }
    }
    /// Take ownership of `bufs` and capture all 8 B=2 kernels into one `CudaGraphExec`.
    pub fn capture(&mut self, stream: &CudaStream, bufs: Qwen4B2GraphOwnedBuffers) -> Result<(), GpuError> {
        stream.synchronize()?;
        let valid = self.validate_buffers(&bufs);
        let graph = run_capture_seq(self, valid, || stream.synchronize(), |s| { s.graph_exec = None; s.buffers = None; }, || stream.begin_capture(CaptureMode::ThreadLocal), |s| s.enqueue_b2_graph_nodes(stream, &bufs).map_err(|e| e.to_string()), || stream.end_capture().map_err(|e| e.to_string()), bad)?;
        let exec = graph.instantiate()?;
        self.buffers = Some(bufs); self.graph_exec = Some(exec); Ok(())
    }
    /// Replay the 8-node B=2 CUDA Graph, verify `draft_tok`, replay slot-0 `tok0` on reject, and restore `S_t` on error.
    pub fn step_graph_mtp(&mut self, stream: &CudaStream, draft_tok: u32) -> Result<Qwen4MtpVerifyOutcome, GpuError> {
        if self.graph_exec.is_none() || self.buffers.is_none() { return Err(bad("b2 graph not captured")); }
        self.session.begin_b2_step(stream)?;
        let exec = self.graph_exec.as_ref().ok_or_else(|| bad("b2 graph not captured"))?;
        let t0 = Instant::now();
        let launch_res = finish_capture(stream.launch_graph(exec).map_err(|e| e.to_string()), stream.synchronize().map_err(|e| e.to_string())).map_err(bad);
        if let Err(e) = launch_res {
            return match self.session.restore_gdn_snapshots(stream) { Ok(()) => Err(e), Err(re) => Err(bad(format!("{e}; snapshot restore failed: {re}"))) };
        }
        self.replay_count += 1; self.elapsed_ms += t0.elapsed().as_secs_f64() * 1000.0;
        let b = self.buffers.as_mut().ok_or_else(|| bad("b2 graph not captured"))?;
        let (mut t0, mut t1) = ([0u32; 1], [0u32; 1]);
        if let Err(e) = b.out_id0.copy_to_host(&mut t0).and_then(|()| b.out_id1.copy_to_host(&mut t1)) {
            return match self.session.restore_gdn_snapshots(stream) { Ok(()) => Err(e), Err(re) => Err(bad(format!("{e}; snapshot restore failed: {re}"))) };
        }
        let mut replay = [Qwen4B2GdnSlot0Buffers { q0: &b.q0, k0: &b.k0, v0: &b.v0, al0: &b.al0, br0: &b.br0, dt_bias: &b.dt_bias, ssm_a: &b.ssm_a, o0: &mut b.gdn_o0 }];
        self.session.finalize_tokens_b2_step(stream, draft_tok, t0[0], t1[0], &mut replay)
    }
}
#[cfg(test)]
#[path = "qwen4_b2_graph_tests.rs"]
mod tests;
