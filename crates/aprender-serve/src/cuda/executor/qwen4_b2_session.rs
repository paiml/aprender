//! Q4-CUDA-08i (#8079): Multi-layer Qwen4 B=2 GPU speculative-decode session with lossless GDN rollback.
//! Caller contract (`APR_STREAM_NONBLOCKING`): callers enqueuing async producers on `stream` must
//! ensure all writes visible to legacy-stream `copy_to_host`/`copy_from_host` calls are synchronized;
//! `snapshot_gdn_states`, `restore_gdn_states`, and `verify_and_finalize_b2_step` synchronize `stream`
//! before reading or restoring device state.
use crate::cuda::executor::qwen4_b2_runner::Qwen4B2FastKernels;
use crate::cuda::executor::qwen4_b2_step::{
    run_gdn_decode2, run_moe_b2_fused, Qwen4B2GdnBuffers, Qwen4B2MoeBuffers,
};
use crate::qwen4_b2_plan::Qwen4B2Config;
use crate::qwen4_b2_session_plan::{check_b2_session_layers, Qwen4B2RollbackPlan};
use crate::qwen4_b2_step_plan::{Qwen4MtpTelemetry, Qwen4MtpVerifyOutcome};
use crate::qwen4_gpu_plan::checked_gdn_state_elems;
use trueno_gpu::driver::{CudaContext, CudaStream, GpuBuffer};
use trueno_gpu::GpuError;
#[rustfmt::skip]
fn bad(msg: impl Into<String>) -> GpuError { GpuError::InvalidLaunchConfig(msg.into()) }
/// Multi-layer GPU B=2 speculative-decode session owning all 12 compiled kernels and per-layer GDN rollback buffers.
#[rustfmt::skip]
pub struct Qwen4B2GpuSession {
    kernels: Qwen4B2FastKernels, state: Qwen4B2RollbackPlan,
    gdn_states: Vec<GpuBuffer<f32>>, gdn_snapshots: Vec<GpuBuffer<f32>>, state_elems: usize,
}
#[rustfmt::skip]
impl Qwen4B2GpuSession {
    /// Compile all 12 B=2 PTX kernels and allocate `cuMemAlloc` (`from_host_device`) GDN states + rollback snapshots.
    pub fn new(ctx: &CudaContext, cfg: Qwen4B2Config, num_gdn_layers: usize, num_qsa_layers: usize, max_seq: u32, mtp_enabled: bool) -> Result<Self, GpuError> {
        check_b2_session_layers(num_gdn_layers.saturating_add(num_qsa_layers), num_gdn_layers, num_qsa_layers).map_err(bad)?;
        let state = Qwen4B2RollbackPlan::new(max_seq, mtp_enabled, true).map_err(bad)?;
        let kernels = Qwen4B2FastKernels::compile(ctx, cfg)?;
        let state_elems = checked_gdn_state_elems(cfg.gdn_nv() as usize, cfg.gdn_dv() as usize, cfg.gdn_dk() as usize).map_err(bad)?;
        let zeros = vec![0.0f32; state_elems];
        let (mut gdn_states, mut gdn_snapshots) = (Vec::with_capacity(num_gdn_layers), Vec::with_capacity(num_gdn_layers));
        for _ in 0..num_gdn_layers {
            gdn_states.push(GpuBuffer::from_host_device(ctx, &zeros)?);
            gdn_snapshots.push(GpuBuffer::from_host_device(ctx, &zeros)?);
        }
        Ok(Self { kernels, state, gdn_states, gdn_snapshots, state_elems })
    }
    #[doc = "Mutable handle to compiled 12-kernel B=2 cache."] #[must_use] pub fn kernels_mut(&mut self) -> &mut Qwen4B2FastKernels { &mut self.kernels }
    #[doc = "Live cursor position."] #[must_use] pub const fn cur_pos(&self) -> u32 { self.state.cur_pos() }
    #[doc = "Live MTP and PLE telemetry."] #[must_use] pub const fn telemetry(&self) -> Qwen4MtpTelemetry { self.state.telemetry() }
    #[doc = "Per-layer resident GDN state buffers."] #[must_use] pub fn gdn_states(&self) -> &[GpuBuffer<f32>] { &self.gdn_states }
    /// Snapshot all per-layer GPU GDN states and cursor before executing a B=2 speculative step.
    pub fn begin_b2_step(&mut self, stream: &CudaStream) -> Result<u32, GpuError> {
        stream.synchronize()?;
        let pos = self.state.begin_speculative_step().map_err(bad)?;
        let mut scratch = vec![0.0f32; self.state_elems];
        for (st, snap) in self.gdn_states.iter().zip(self.gdn_snapshots.iter_mut()) {
            st.copy_to_host(&mut scratch)?;
            snap.copy_from_host(&scratch)?;
        }
        Ok(pos)
    }
    /// Restore all per-layer GPU GDN states from the pre-step snapshot (exact lossless rollback).
    pub fn restore_gdn_snapshots(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        stream.synchronize()?;
        let mut scratch = vec![0.0f32; self.state_elems];
        for (st, snap) in self.gdn_states.iter_mut().zip(self.gdn_snapshots.iter()) {
            snap.copy_to_host(&mut scratch)?;
            st.copy_from_host(&scratch)?;
        }
        Ok(())
    }
    /// Execute one B=2 fused GDN layer step against resident `gdn_states[layer_idx]`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_b2_gdn_layer(&mut self, layer_idx: usize, stream: &CudaStream, q0: &GpuBuffer<f32>, k0: &GpuBuffer<f32>, v0: &GpuBuffer<f32>, al0: &GpuBuffer<f32>, br0: &GpuBuffer<f32>, q1: &GpuBuffer<f32>, k1: &GpuBuffer<f32>, v1: &GpuBuffer<f32>, al1: &GpuBuffer<f32>, br1: &GpuBuffer<f32>, dt_bias: &GpuBuffer<f32>, ssm_a: &GpuBuffer<f32>, o0: &mut GpuBuffer<f32>, o1: &mut GpuBuffer<f32>) -> Result<(), GpuError> {
        let st = self.gdn_states.get_mut(layer_idx).ok_or_else(|| bad("invalid GDN layer index"))?;
        let mut bufs = Qwen4B2GdnBuffers { q0, k0, v0, al0, br0, q1, k1, v1, al1, br1, dt_bias, ssm_a, state: st, o0, o1 };
        run_gdn_decode2(&mut self.kernels, stream, &mut bufs)
    }
    /// Execute one B=2 fused MoE layer step (synchronizes `stream` before reading device routing IDs).
    pub fn step_b2_moe_layer(&mut self, stream: &CudaStream, bufs: &mut Qwen4B2MoeBuffers<'_>) -> Result<(), GpuError> {
        stream.synchronize()?;
        run_moe_b2_fused(&mut self.kernels, stream, bufs)
    }
    /// Run B=2 BF16 LM-head + 4B device argmax, verify `draft_tok`, and automatically roll back GDN states on reject.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_finalize_b2_step(&mut self, stream: &CudaStream, x0: &GpuBuffer<f32>, x1: &GpuBuffer<f32>, w_lm: &GpuBuffer<u16>, logits: &mut GpuBuffer<f32>, out_id: &mut GpuBuffer<u32>, draft_tok: u32) -> Result<Qwen4MtpVerifyOutcome, GpuError> {
        let tok0 = self.kernels.run_lm_head_argmax(stream, x0, w_lm, logits, out_id)?;
        let tok1 = self.kernels.run_lm_head_argmax(stream, x1, w_lm, logits, out_id)?;
        let (outcome, rollback) = self.state.commit_or_rollback(draft_tok, tok0, tok1, self.kernels.config().vocab_size()).map_err(bad)?;
        if rollback { self.restore_gdn_snapshots(stream)?; }
        Ok(outcome)
    }
}
#[cfg(test)]
#[path = "qwen4_b2_session_tests.rs"]
mod tests;
