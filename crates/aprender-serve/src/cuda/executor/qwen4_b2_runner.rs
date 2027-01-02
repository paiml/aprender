//! Q4-CUDA-08f (#8079): Pre-compiled CUDA module cache & B=2 fast-kernel executor for Qwen4.
use crate::qwen4_b2_plan::{
    check_init_streams_lens, check_lm_head_lens, plan_b2_layer_kernels, Qwen4B2Config,
    Qwen4B2KernelSpec, Qwen4B2LaunchPlan,
};
use crate::qwen4_gpu_plan::{run_launch_then_sync, run_two_launches_then_sync};
use std::ffi::c_void;
use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
#[rustfmt::skip]
use trueno_gpu::kernels::{Kernel, Qwen4Bf16GemvKernel, Qwen4DeviceArgmaxKernel, Qwen4FusedGdnDecode2Kernel, Qwen4HcPostDownKernel, Qwen4HcStreamMixSumKernel, Qwen4InitStreamsKernel, Qwen4MoeIndirectDownShared2Kernel, Qwen4MoeIndirectGateUpSwiglu2Kernel, Qwen4PerStreamRmsNormKernel, Qwen4Q8_0Gemv2Kernel, Qwen4Q8_0Gemv2SmallNKernel, Qwen4SharedExpGateUpSwiglu2Kernel};
use trueno_gpu::GpuError;
#[rustfmt::skip]
fn spec_cfg(s: Qwen4B2KernelSpec) -> LaunchConfig { LaunchConfig { grid: s.grid, block: s.block, shared_mem: s.shared_mem_bytes } }
/// Pre-compiled CUDA modules for all 12 merged Qwen4 B=2 speculative-decode kernels.
#[rustfmt::skip]
pub struct Qwen4B2FastKernels {
    cfg: Qwen4B2Config, plan: Qwen4B2LaunchPlan,
    #[doc = "Init streams module."] pub init_streams: CudaModule, #[doc = "Per-stream RMSNorm module."] pub per_stream_rms: CudaModule, #[doc = "HC post-down module."] pub hc_post_down: CudaModule,
    #[doc = "HC stream mix module."] pub hc_stream_mix: CudaModule, #[doc = "4-warp B=2 Q8 GEMV module."] pub q8_gemv2: CudaModule, #[doc = "1-warp small-N Q8 GEMV module."] pub q8_gemv2_small_n: CudaModule,
    #[doc = "Fused B=2 GDN decode module."] pub gdn_decode2: CudaModule, #[doc = "Indirect B=2 MoE gate+up module."] pub moe_gate_up2: CudaModule, #[doc = "Indirect B=2 MoE down+shared module."] pub moe_down_shared2: CudaModule,
    #[doc = "Shared-expert B=2 gate+up module."] pub shexp_gate_up2: CudaModule, #[doc = "BF16 LM-head GEMV module."] pub lm_head_bf16: CudaModule, #[doc = "4B device argmax module."] pub device_argmax: CudaModule,
}
#[rustfmt::skip]
impl Qwen4B2FastKernels {
    /// Compile all 12 merged B=2 PTX kernels for a validated `Qwen4B2Config`.
    pub fn compile(ctx: &CudaContext, cfg: Qwen4B2Config) -> Result<Self, GpuError> {
        let plan = plan_b2_layer_kernels(&cfg);
        let (h, nf, nx, tk, c, lr) = (cfg.n_embd(), cfg.n_ff(), cfg.num_experts(), cfg.top_k(), cfg.n_streams(), cfg.hc_low_rank());
        let (nk, dk, nv, dv, v, eps) = (cfg.gdn_nk(), cfg.gdn_dk(), cfg.gdn_nv(), cfg.gdn_dv(), cfg.vocab_size(), cfg.rms_eps());
        Ok(Self {
            cfg, plan,
            init_streams: CudaModule::from_ptx(ctx, &Qwen4InitStreamsKernel::new(c, h).emit_ptx())?,
            per_stream_rms: CudaModule::from_ptx(ctx, &Qwen4PerStreamRmsNormKernel::new(c, h, eps).emit_ptx())?,
            hc_post_down: CudaModule::from_ptx(ctx, &Qwen4HcPostDownKernel::new(lr, c).emit_ptx())?,
            hc_stream_mix: CudaModule::from_ptx(ctx, &Qwen4HcStreamMixSumKernel::new(c, h).emit_ptx())?,
            q8_gemv2: CudaModule::from_ptx(ctx, &Qwen4Q8_0Gemv2Kernel::new(h, h).emit_ptx())?,
            q8_gemv2_small_n: CudaModule::from_ptx(ctx, &Qwen4Q8_0Gemv2SmallNKernel::new(h, lr).emit_ptx())?,
            gdn_decode2: CudaModule::from_ptx(ctx, &Qwen4FusedGdnDecode2Kernel::new(nk, dk, nv, dv).emit_ptx())?,
            moe_gate_up2: CudaModule::from_ptx(ctx, &Qwen4MoeIndirectGateUpSwiglu2Kernel::new(h, nf, nx, tk).emit_ptx())?,
            moe_down_shared2: CudaModule::from_ptx(ctx, &Qwen4MoeIndirectDownShared2Kernel::new(h, nf, nx, tk).emit_ptx())?,
            shexp_gate_up2: CudaModule::from_ptx(ctx, &Qwen4SharedExpGateUpSwiglu2Kernel::new(h, nf).emit_ptx())?,
            lm_head_bf16: CudaModule::from_ptx(ctx, &Qwen4Bf16GemvKernel::new(v, h).emit_ptx())?,
            device_argmax: CudaModule::from_ptx(ctx, &Qwen4DeviceArgmaxKernel::new(v).emit_ptx())?,
        })
    }
    #[doc = "Validated B=2 config."] #[must_use] pub const fn config(&self) -> Qwen4B2Config { self.cfg } #[doc = "Precomputed launch plan."] #[must_use] pub const fn plan(&self) -> Qwen4B2LaunchPlan { self.plan }
    /// Scatter single-stream `x` (`h` floats) into `C` hyper-connection streams (`c * h` floats).
    pub fn run_init_streams(&mut self, stream: &CudaStream, x: &GpuBuffer<f32>, out: &mut GpuBuffer<f32>) -> Result<(), GpuError> {
        check_init_streams_lens(x.len(), out.len(), &self.cfg).map_err(GpuError::InvalidLaunchConfig)?;
        let (mut px, mut po) = (x.as_ptr(), out.as_ptr());
        let mut args: [*mut c_void; 2] = [(&raw mut px).cast(), (&raw mut po).cast()];
        let (m, sp) = (&mut self.init_streams, self.plan.init_streams);
        // SAFETY: Buffer lengths were validated by check_init_streams_lens; stream syncs unconditionally.
        run_launch_then_sync(|| unsafe { stream.launch_kernel(m, sp.name, &spec_cfg(sp), &mut args) }, || stream.synchronize(), GpuError::InvalidLaunchConfig)
    }
    /// Run BF16 LM-head GEMV followed by 4-byte device-side argmax; returns argmax token ID (`u32::MAX` on NaN).
    pub fn run_lm_head_argmax(&mut self, stream: &CudaStream, x: &GpuBuffer<f32>, w_bf16: &GpuBuffer<u16>, logits: &mut GpuBuffer<f32>, out_id: &mut GpuBuffer<u32>) -> Result<u32, GpuError> {
        check_lm_head_lens(x.len(), w_bf16.len(), logits.len(), out_id.len(), &self.cfg).map_err(GpuError::InvalidLaunchConfig)?;
        let (mut pw, mut px, mut pl, mut pid) = (w_bf16.as_ptr(), x.as_ptr(), logits.as_ptr(), out_id.as_ptr());
        let mut a1: [*mut c_void; 3] = [(&raw mut pw).cast(), (&raw mut px).cast(), (&raw mut pl).cast()];
        let mut a2: [*mut c_void; 2] = [(&raw mut pl).cast(), (&raw mut pid).cast()];
        let (lm_m, am_m, lm_s, am_s) = (&mut self.lm_head_bf16, &mut self.device_argmax, self.plan.lm_head_bf16, self.plan.device_argmax);
        run_two_launches_then_sync(
            // SAFETY: LM-head buffer lengths were validated by check_lm_head_lens; stream syncs unconditionally.
            || unsafe { stream.launch_kernel(lm_m, lm_s.name, &spec_cfg(lm_s), &mut a1) },
            // SAFETY: Logits and argmax buffer lengths were validated by check_lm_head_lens; stream syncs unconditionally.
            || unsafe { stream.launch_kernel(am_m, am_s.name, &spec_cfg(am_s), &mut a2) },
            || stream.synchronize(), GpuError::InvalidLaunchConfig,
        )?;
        let mut tid = [0u32; 1];
        out_id.copy_to_host(&mut tid)?;
        Ok(tid[0])
    }
}
#[cfg(test)]
#[path = "qwen4_b2_runner_tests.rs"]
mod tests;
