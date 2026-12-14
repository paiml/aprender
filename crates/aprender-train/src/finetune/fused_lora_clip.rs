//! PMAT-477: Fused LoRA gradient clipping — zero D2H sync for CUDA graph capture.
//!
//! Replaces per-layer synchronous `clip_gradients()` with ALB-078 fused pipeline:
//! 1. 6x `squared_sum_launch_into` (async, into contiguous partials buffer)
//! 2. 1x `clip_scale_reduce_cuda` (GPU-side norm + scale computation)
//! 3. 6x `gradient_clip_gpu_scale_cuda` (GPU-side scale read, no D2H)
//!
//! This eliminates 6 `stream.synchronize()` calls per backward step (168 per
//! backward pass across 28 layers), enabling CUDA graph capture of the backward loop.
//!
//! # Contract: cuda-graph-backward-v1.yaml
//!
//! - F-GRAPH-BWD-001: Loss trajectory matches ungraphed within 0.1
//! - F-GRAPH-BWD-002: Graph capture succeeds (no CUDA_ERROR)
//! - F-GRAPH-BWD-003: Throughput >= 1.10x ungraphed at batch=4

#[cfg(feature = "cuda")]
use crate::autograd::cuda_optim::{
    clip_scale_reduce_cuda, gradient_clip_gpu_scale_cuda, squared_sum_launch_into,
};
#[cfg(feature = "cuda")]
use crate::transformer::cuda_block::CudaLoraGradWorkspace;
#[cfg(feature = "cuda")]
use trueno_gpu::driver::{CudaContext, CudaStream, GpuBuffer};
#[cfg(feature = "cuda")]
use trueno_gpu::kernels::SquaredSumKernel;

/// Pre-allocated state for fused clipping across all 14 LoRA gradient buffers (`#8634`).
#[cfg(feature = "cuda")]
pub(crate) struct LoraFusedClipState {
    partials_buf: GpuBuffer<f32>,
    scale_buf: GpuBuffer<f32>,
    offsets: [u32; 14],
    total_partials: u32,
}

/// Initialize a `LoraFusedClipState` sized for all 14 LoRA gradient buffers.
#[cfg(feature = "cuda")]
pub(crate) fn init_lora_fused_clip(
    ws: &CudaLoraGradWorkspace,
    ctx: &std::sync::Arc<CudaContext>,
) -> Option<LoraFusedClipState> {
    let mut offsets = [0u32; 14];
    let mut total = 0u32;
    for (i, buf) in ws.lora_grad_bufs().into_iter().enumerate() {
        offsets[i] = total;
        total += SquaredSumKernel::new(buf.len() as u32).num_blocks();
    }
    let partials_buf = GpuBuffer::<f32>::new(ctx, total as usize).ok()?;
    let scale_buf = GpuBuffer::<f32>::new(ctx, 2).ok()?;
    Some(LoraFusedClipState { partials_buf, scale_buf, offsets, total_partials: total })
}

/// Apply fused gradient clipping to all 14 LoRA gradient buffers — zero D2H sync.
#[cfg(feature = "cuda")]
pub(crate) fn clip_lora_gradients_fused(
    ws: &mut CudaLoraGradWorkspace,
    max_norm: f32,
    s: &LoraFusedClipState,
    stream: &CudaStream,
) {
    for (i, buf) in ws.lora_grad_bufs().into_iter().enumerate() {
        let ptr = s.partials_buf.as_ptr() + u64::from(s.offsets[i]) * 4;
        if !buf.is_empty() {
            let _ = squared_sum_launch_into(buf, buf.len() as u32, ptr, stream);
        }
    }
    let _ =
        clip_scale_reduce_cuda(&s.partials_buf, s.total_partials, max_norm, &s.scale_buf, stream);
    let scale_ptr = s.scale_buf.as_ptr();
    for buf in ws.lora_grad_bufs_mut() {
        if !buf.is_empty() {
            let _ = gradient_clip_gpu_scale_cuda(buf, scale_ptr, buf.len() as u32, stream);
        }
    }
}
