//! CCG-1.3a1 (#8079): Live CUDA state & launcher for fused Qwen4 PLE gate-value (`qwen4_ple_gate_val`).

use crate::qwen4_gpu_plan::run_launch_then_sync;
use crate::qwen4_ple_cuda_plan::{check_ple_gate_val_dims, check_ple_gate_val_lens};
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use trueno_gpu::kernels::{Kernel, Qwen4PleGateValKernel};
use trueno_gpu::GpuError;

/// Compiled CUDA state for Qwen4 Layer-1 PLE fused gate-value execution.
pub struct PleCudaState {
    c: u32,
    h: u32,
    gate_val: Qwen4PleGateValKernel,
    m_gate_val: CudaModule,
}

#[rustfmt::skip]
impl PleCudaState {
    /// Compile `qwen4_ple_gate_val` PTX for `c` HC streams of width `h`.
    pub fn new(ctx: &CudaContext, c: u32, h: u32) -> Result<Self, GpuError> {
        check_ple_gate_val_dims(c, h).map_err(GpuError::InvalidLaunchConfig)?;
        let gate_val = Qwen4PleGateValKernel::new(c, h);
        let m_gate_val = CudaModule::from_ptx(ctx, &gate_val.emit_ptx())?;
        Ok(Self { c, h, gate_val, m_gate_val })
    }

    /// Launch `qwen4_ple_gate_val` (`gv[t, s, d] = sigmoid(signed_sqrt(dot(key, qry)/sqrt(h))) * val[t, d]`) with unconditional sync.
    pub fn run_gate_val(
        &mut self, stream: &CudaStream, key: &GpuBuffer<f32>, qry: &GpuBuffer<f32>,
        val: &GpuBuffer<f32>, gv_out: &mut GpuBuffer<f32>, seq: u32,
    ) -> Result<(), GpuError> {
        check_ple_gate_val_lens(key.len(), qry.len(), val.len(), gv_out.len(), self.c, self.h, seq)
            .map_err(GpuError::InvalidLaunchConfig)?;
        let cfg = LaunchConfig { grid: self.gate_val.grid_for(seq), block: self.gate_val.block(), shared_mem: self.gate_val.shared_mem_bytes() };
        let (mut pk, mut pq, mut pv, mut po, mut s) = (key.as_ptr(), qry.as_ptr(), val.as_ptr(), gv_out.as_ptr(), seq);
        let mut args: [*mut c_void; 5] = [(&raw mut pk).cast(), (&raw mut pq).cast(), (&raw mut pv).cast(), (&raw mut po).cast(), (&raw mut s).cast()];
        let (name, m) = (self.gate_val.name(), &mut self.m_gate_val);
        run_launch_then_sync(|| unsafe { stream.launch_kernel(m, name, &cfg, &mut args) }, || stream.synchronize(), GpuError::InvalidLaunchConfig)
    }
}

/// Live production entrypoint called by `PleGgufState::step` when built with `--features cuda`.
/// Caches the compiled `PleCudaState` per `(c, h)` and returns `None` if no CUDA device is available.
#[rustfmt::skip]
pub(crate) fn try_gate_val_cuda(key: &[f32], qry: &[f32], val: &[f32], c: usize, h: usize, seq: usize) -> Option<Vec<f32>> {
    let (c_u32, h_u32, seq_u32) = (u32::try_from(c).ok()?, u32::try_from(h).ok()?, u32::try_from(seq).ok()?);
    check_ple_gate_val_lens(key.len(), qry.len(), val.len(), key.len(), c_u32, h_u32, seq_u32).ok()?;
    static CACHE: OnceLock<Mutex<Option<(CudaContext, CudaStream, PleCudaState)>>> = OnceLock::new();
    let mut guard = CACHE.get_or_init(|| Mutex::new(None)).lock().ok()?;
    let need_init = !matches!(guard.as_ref(), Some((_, _, st)) if st.c == c_u32 && st.h == h_u32);
    if need_init {
        let ctx = CudaContext::new(0).ok()?;
        let stream = CudaStream::new(&ctx).ok()?;
        let st = PleCudaState::new(&ctx, c_u32, h_u32).ok()?;
        *guard = Some((ctx, stream, st));
    }
    let (ctx, stream, st) = guard.as_mut()?;
    let (dk, dq, dv) = (GpuBuffer::from_host(ctx, key).ok()?, GpuBuffer::from_host(ctx, qry).ok()?, GpuBuffer::from_host(ctx, val).ok()?);
    let mut dgv = GpuBuffer::from_host(ctx, &vec![0.0f32; key.len()]).ok()?;
    st.run_gate_val(stream, &dk, &dq, &dv, &mut dgv, seq_u32).ok()?;
    let mut out = vec![0.0f32; key.len()];
    dgv.copy_to_host(&mut out).ok()?;
    Some(out)
}

#[cfg(test)]
#[path = "qwen4_ple_cuda_tests.rs"]
mod tests;
