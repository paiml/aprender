//! CCG-1.3a1 (#8079): Live CUDA state & launcher for fused Qwen4 PLE gate-value (`qwen4_ple_gate_val`).

use crate::qwen4_gpu_plan::run_launch_then_sync;
use crate::qwen4_ple_cuda_plan::{check_ple_gate_val_dims, check_ple_gate_val_lens};
use std::ffi::c_void;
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

    #[doc = "HC stream count `c`."] #[must_use] pub const fn c(&self) -> u32 { self.c }
    #[doc = "Hidden width `h`."] #[must_use] pub const fn h(&self) -> u32 { self.h }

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

#[cfg(test)]
#[path = "qwen4_ple_cuda_tests.rs"]
mod tests;
