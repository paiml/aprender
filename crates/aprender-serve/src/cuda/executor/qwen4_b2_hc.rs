//! Q4-CUDA-08h (#8079): Launchers for the remaining 5 merged Qwen4 B=2 CUDA kernels
//! (`per_stream_rms`, `hc_post_down`, `hc_stream_mix`, `q8_gemv2`, `q8_gemv2_small_n`).
use crate::cuda::executor::qwen4_b2_runner::Qwen4B2FastKernels;
use crate::qwen4_b2_hc_plan::{
    check_hc_post_down_lens, check_hc_stream_mix_lens, check_per_stream_rms_lens,
    plan_q8_gemv2_launch,
};
use crate::qwen4_b2_plan::{Qwen4B2KernelSpec, QWEN4_B2_SMALL_N_MAX};
use crate::qwen4_gpu_plan::run_launch_then_sync;
use std::ffi::c_void;
use trueno_gpu::driver::{CudaStream, GpuBuffer, LaunchConfig};
use trueno_gpu::GpuError;
#[rustfmt::skip]
fn spec_cfg(s: Qwen4B2KernelSpec) -> LaunchConfig { LaunchConfig { grid: s.grid, block: s.block, shared_mem: s.shared_mem_bytes } }
/// Launch `qwen4_per_stream_rms_norm` with unconditional post-launch sync.
#[rustfmt::skip]
pub fn run_per_stream_rms(k: &mut Qwen4B2FastKernels, stream: &CudaStream, x: &GpuBuffer<f32>, w: &GpuBuffer<f32>, out: &mut GpuBuffer<f32>) -> Result<(), GpuError> {
    check_per_stream_rms_lens(x.len(), w.len(), out.len(), &k.config()).map_err(GpuError::InvalidLaunchConfig)?;
    let (mut px, mut pw, mut po) = (x.as_ptr(), w.as_ptr(), out.as_ptr());
    let mut args: [*mut c_void; 3] = [(&raw mut px).cast(), (&raw mut pw).cast(), (&raw mut po).cast()];
    let (sp, m) = (k.plan().per_stream_rms, &mut k.per_stream_rms);
    // SAFETY: Buffer lengths were validated by check_per_stream_rms_lens; stream syncs unconditionally.
    run_launch_then_sync(|| unsafe { stream.launch_kernel(m, sp.name, &spec_cfg(sp), &mut args) }, || stream.synchronize(), GpuError::InvalidLaunchConfig)
}
/// Launch `qwen4_hc_post_down` (`SiLU(di[0..lr]/c)` -> `low`, `2*sigmoid(di[lr..lr+c]/c)` -> `inj`).
#[rustfmt::skip]
pub fn run_hc_post_down(k: &mut Qwen4B2FastKernels, stream: &CudaStream, di: &GpuBuffer<f32>, low: &mut GpuBuffer<f32>, inj: &mut GpuBuffer<f32>) -> Result<(), GpuError> {
    check_hc_post_down_lens(di.len(), low.len(), inj.len(), &k.config()).map_err(GpuError::InvalidLaunchConfig)?;
    let (mut pdi, mut plow, mut pinj) = (di.as_ptr(), low.as_ptr(), inj.as_ptr());
    let mut args: [*mut c_void; 3] = [(&raw mut pdi).cast(), (&raw mut plow).cast(), (&raw mut pinj).cast()];
    let (sp, m) = (k.plan().hc_post_down, &mut k.hc_post_down);
    // SAFETY: Buffer lengths were validated by check_hc_post_down_lens; stream syncs unconditionally.
    run_launch_then_sync(|| unsafe { stream.launch_kernel(m, sp.name, &spec_cfg(sp), &mut args) }, || stream.synchronize(), GpuError::InvalidLaunchConfig)
}
/// Launch `qwen4_hc_stream_mix_sum` (`out[j] = (1/c) * sum_s sigmoid(mix[s*h+j]) * xn[s*h+j]`).
#[rustfmt::skip]
pub fn run_hc_stream_mix_sum(k: &mut Qwen4B2FastKernels, stream: &CudaStream, mix: &GpuBuffer<f32>, xn: &GpuBuffer<f32>, out: &mut GpuBuffer<f32>) -> Result<(), GpuError> {
    check_hc_stream_mix_lens(mix.len(), xn.len(), out.len(), &k.config()).map_err(GpuError::InvalidLaunchConfig)?;
    let (mut pm, mut pxn, mut po) = (mix.as_ptr(), xn.as_ptr(), out.as_ptr());
    let mut args: [*mut c_void; 3] = [(&raw mut pm).cast(), (&raw mut pxn).cast(), (&raw mut po).cast()];
    let (sp, m) = (k.plan().hc_stream_mix, &mut k.hc_stream_mix);
    // SAFETY: Buffer lengths were validated by check_hc_stream_mix_lens; stream syncs unconditionally.
    run_launch_then_sync(|| unsafe { stream.launch_kernel(m, sp.name, &spec_cfg(sp), &mut args) }, || stream.synchronize(), GpuError::InvalidLaunchConfig)
}
/// Launch B=2 Q8_0 GEMV, automatically selecting `1warp` (`n_out <= 128`) vs `4warp` (`n_out > 128`).
#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
pub fn run_q8_gemv2(k: &mut Qwen4B2FastKernels, stream: &CudaStream, k_dim: u32, n_out: u32, w: &GpuBuffer<u8>, x0: &GpuBuffer<f32>, x1: &GpuBuffer<f32>, y0: &mut GpuBuffer<f32>, y1: &mut GpuBuffer<f32>) -> Result<(), GpuError> {
    let sp = plan_q8_gemv2_launch(k_dim, n_out, w.len(), x0.len(), x1.len(), y0.len(), y1.len()).map_err(GpuError::InvalidLaunchConfig)?;
    let (mut pw, mut px0, mut px1, mut py0, mut py1) = (w.as_ptr(), x0.as_ptr(), x1.as_ptr(), y0.as_ptr(), y1.as_ptr());
    let (mut kd, mut nd) = (k_dim, n_out);
    let mut args: [*mut c_void; 7] = [(&raw mut pw).cast(), (&raw mut px0).cast(), (&raw mut px1).cast(), (&raw mut py0).cast(), (&raw mut py1).cast(), (&raw mut kd).cast(), (&raw mut nd).cast()];
    let m = if n_out <= QWEN4_B2_SMALL_N_MAX { &mut k.q8_gemv2_small_n } else { &mut k.q8_gemv2 };
    // SAFETY: Buffer lengths and launch dimensions were validated by plan_q8_gemv2_launch; stream syncs unconditionally.
    run_launch_then_sync(|| unsafe { stream.launch_kernel(m, sp.name, &spec_cfg(sp), &mut args) }, || stream.synchronize(), GpuError::InvalidLaunchConfig)
}
#[cfg(test)]
#[path = "qwen4_b2_hc_tests.rs"]
mod tests;
