//! Q4-CUDA-08i (#8079): Multi-layer Qwen4 B=2 GPU speculative-decode session with lossless GDN rollback.
//! Caller contract (`APR_STREAM_NONBLOCKING`): callers enqueuing async producers on `stream` must
//! ensure all writes visible to legacy-stream `copy_to_host`/`copy_from_host` calls are synchronized;
//! `begin_b2_step`, `restore_gdn_snapshots`, and `verify_and_finalize_b2_step` synchronize `stream`
//! before reading or restoring device state.
use crate::cuda::executor::qwen4_b2_runner::Qwen4B2FastKernels;
use crate::cuda::executor::qwen4_b2_step::{
    run_gdn_decode2, run_moe_b2_fused, Qwen4B2GdnBuffers, Qwen4B2MoeBuffers,
};
use crate::qwen4_b2_plan::Qwen4B2Config;
use crate::qwen4_b2_session_plan::{check_b2_session_layers, Qwen4B2RollbackPlan};
use crate::qwen4_b2_step_plan::{check_gdn_b2_lens, Qwen4MtpTelemetry, Qwen4MtpVerifyOutcome};
use crate::qwen4_gpu_plan::{checked_gdn_state_elems, run_launch_then_sync};
use std::ffi::c_void;
use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
use trueno_gpu::kernels::{gdn::Qwen4FusedGdnDecodeKernel, Kernel};
use trueno_gpu::GpuError;
#[rustfmt::skip]
fn bad(msg: impl Into<String>) -> GpuError { GpuError::InvalidLaunchConfig(msg.into()) }
/// Borrowed slot-0 GDN buffers used to replay authoritative `tok0` (`S_t -> S_{t+1}`) on draft rejection.
#[rustfmt::skip]
pub struct Qwen4B2GdnSlot0Buffers<'a> {
    #[doc = "Slot 0 Q."] pub q0: &'a GpuBuffer<f32>, #[doc = "Slot 0 K."] pub k0: &'a GpuBuffer<f32>, #[doc = "Slot 0 V."] pub v0: &'a GpuBuffer<f32>,
    #[doc = "Slot 0 alpha."] pub al0: &'a GpuBuffer<f32>, #[doc = "Slot 0 beta raw."] pub br0: &'a GpuBuffer<f32>,
    #[doc = "dt_bias."] pub dt_bias: &'a GpuBuffer<f32>, #[doc = "ssm_a."] pub ssm_a: &'a GpuBuffer<f32>, #[doc = "Slot 0 scratch out."] pub o0: &'a mut GpuBuffer<f32>,
}
/// Multi-layer GPU B=2 speculative-decode session owning compiled B=2 + B=1 replay kernels and GDN snapshots.
#[rustfmt::skip]
pub struct Qwen4B2GpuSession {
    kernels: Qwen4B2FastKernels, k_gdn1: Qwen4FusedGdnDecodeKernel, m_gdn1: CudaModule,
    state: Qwen4B2RollbackPlan, gdn_states: Vec<GpuBuffer<f32>>, gdn_snapshots: Vec<GpuBuffer<f32>>, state_elems: usize,
}
#[rustfmt::skip]
impl Qwen4B2GpuSession {
    /// Compile B=2 + B=1 GDN replay PTX kernels and allocate `cuMemAlloc` (`from_host_device`) GDN states + snapshots.
    pub fn new(ctx: &CudaContext, cfg: Qwen4B2Config, num_gdn_layers: usize, num_qsa_layers: usize, max_seq: u32, mtp_enabled: bool) -> Result<Self, GpuError> {
        check_b2_session_layers(num_gdn_layers.saturating_add(num_qsa_layers), num_gdn_layers, num_qsa_layers).map_err(bad)?;
        let state = Qwen4B2RollbackPlan::new(max_seq, mtp_enabled, true).map_err(bad)?;
        let kernels = Qwen4B2FastKernels::compile(ctx, cfg)?;
        if cfg.gdn_dk() != cfg.gdn_dv() { return Err(bad("GDN B=1 replay requires gdn_dk == gdn_dv")); }
        let k_gdn1 = Qwen4FusedGdnDecodeKernel::new(cfg.gdn_nk(), cfg.gdn_dk(), cfg.gdn_nv(), cfg.gdn_dv());
        let m_gdn1 = CudaModule::from_ptx(ctx, &k_gdn1.emit_ptx())?;
        let state_elems = checked_gdn_state_elems(cfg.gdn_nv() as usize, cfg.gdn_dv() as usize, cfg.gdn_dk() as usize).map_err(bad)?;
        let zeros = vec![0.0f32; state_elems];
        let (mut gdn_states, mut gdn_snapshots) = (Vec::with_capacity(num_gdn_layers), Vec::with_capacity(num_gdn_layers));
        for _ in 0..num_gdn_layers {
            gdn_states.push(GpuBuffer::from_host_device(ctx, &zeros)?);
            gdn_snapshots.push(GpuBuffer::from_host_device(ctx, &zeros)?);
        }
        Ok(Self { kernels, k_gdn1, m_gdn1, state, gdn_states, gdn_snapshots, state_elems })
    }
    #[doc = "Mutable handle to compiled 12-kernel B=2 cache."] #[must_use] pub fn kernels_mut(&mut self) -> &mut Qwen4B2FastKernels { &mut self.kernels }
    #[doc = "B=2 kernel configuration."] #[must_use] pub const fn config(&self) -> Qwen4B2Config { self.kernels.config() }
    #[doc = "Live cursor position."] #[must_use] pub const fn cur_pos(&self) -> u32 { self.state.cur_pos() }
    #[doc = "Live MTP and PLE telemetry."] #[must_use] pub const fn telemetry(&self) -> Qwen4MtpTelemetry { self.state.telemetry() }
    #[doc = "Per-layer resident GDN state buffers."] #[must_use] pub fn gdn_states(&self) -> &[GpuBuffer<f32>] { &self.gdn_states }
    /// Snapshot all per-layer GPU GDN states (`S_t`) and cursor (`t`) before executing a B=2 speculative step.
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
    /// Restore all per-layer GPU GDN states (`S_t`) from the pre-step snapshot (used on error recovery).
    pub fn restore_gdn_snapshots(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        stream.synchronize()?;
        let mut scratch = vec![0.0f32; self.state_elems];
        for (st, snap) in self.gdn_states.iter_mut().zip(self.gdn_snapshots.iter()) {
            snap.copy_to_host(&mut scratch)?;
            st.copy_from_host(&scratch)?;
        }
        Ok(())
    }
    /// Restore `S_t` from snapshots and replay slot-0 `tok0` (`S_t -> S_{t+1}`) so GDN state matches `cur_pos = t + 1`.
    pub fn rollback_and_replay_slot0(&mut self, stream: &CudaStream, slot0: &mut [Qwen4B2GdnSlot0Buffers<'_>]) -> Result<(), GpuError> {
        if slot0.len() != self.gdn_states.len() { return Err(bad("slot0 replay layer count mismatch")); }
        let cfg = self.kernels.config();
        let lc = LaunchConfig { grid: self.k_gdn1.grid(), block: self.k_gdn1.block(), shared_mem: self.k_gdn1.shared_mem_bytes() };
        self.restore_gdn_snapshots(stream)?;
        for (st, b) in self.gdn_states.iter_mut().zip(slot0.iter_mut()) {
            check_gdn_b2_lens([b.q0.len(), b.k0.len(), b.q0.len(), b.k0.len()], [b.v0.len(), b.v0.len(), b.o0.len(), b.o0.len()], [b.al0.len(), b.br0.len(), b.al0.len(), b.br0.len(), b.dt_bias.len(), b.ssm_a.len()], st.len(), &cfg).map_err(bad)?;
            let (mut pq, mut pk, mut pv, mut pal, mut pdt, mut pa, mut pbr, mut pst, mut po) = (b.q0.as_ptr(), b.k0.as_ptr(), b.v0.as_ptr(), b.al0.as_ptr(), b.dt_bias.as_ptr(), b.ssm_a.as_ptr(), b.br0.as_ptr(), st.as_ptr(), b.o0.as_ptr());
            let mut args: [*mut c_void; 9] = [(&raw mut pq).cast(), (&raw mut pk).cast(), (&raw mut pv).cast(), (&raw mut pal).cast(), (&raw mut pdt).cast(), (&raw mut pa).cast(), (&raw mut pbr).cast(), (&raw mut pst).cast(), (&raw mut po).cast()];
            // SAFETY: Buffer lengths were validated by check_gdn_b2_lens; stream syncs unconditionally.
            run_launch_then_sync(|| unsafe { stream.launch_kernel(&mut self.m_gdn1, self.k_gdn1.name(), &lc, &mut args) }, || stream.synchronize(), bad)?;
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
    /// Verify `draft_tok` against `(tok0, tok1)`, replay slot-0 `tok0` on reject, and restore `S_t` on any error.
    pub fn finalize_tokens_b2_step(&mut self, stream: &CudaStream, draft_tok: u32, tok0: u32, tok1: u32, slot0_replay: &mut [Qwen4B2GdnSlot0Buffers<'_>]) -> Result<Qwen4MtpVerifyOutcome, GpuError> {
        let mut next_state = self.state;
        let res = next_state.commit_or_rollback(draft_tok, tok0, tok1, self.kernels.config().vocab_size()).map_err(bad).and_then(|(out, rb)| {
            if rb { self.rollback_and_replay_slot0(stream, slot0_replay)?; }
            self.state = next_state; Ok(out)
        });
        match res {
            Ok(out) => Ok(out),
            Err(e) => match self.restore_gdn_snapshots(stream) { Ok(()) => Err(e), Err(re) => Err(bad(format!("{e}; snapshot restore failed: {re}"))) },
        }
    }
    /// Run B=2 BF16 LM-head + 4B argmax, verify `draft_tok`, replay slot-0 `tok0` on reject, and restore `S_t` on any error.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_finalize_b2_step(&mut self, stream: &CudaStream, x0: &GpuBuffer<f32>, x1: &GpuBuffer<f32>, w_lm: &GpuBuffer<u16>, logits: &mut GpuBuffer<f32>, out_id: &mut GpuBuffer<u32>, draft_tok: u32, slot0_replay: &mut [Qwen4B2GdnSlot0Buffers<'_>]) -> Result<Qwen4MtpVerifyOutcome, GpuError> {
        let toks = self.kernels.run_lm_head_argmax(stream, x0, w_lm, logits, out_id).and_then(|t0| Ok((t0, self.kernels.run_lm_head_argmax(stream, x1, w_lm, logits, out_id)?)));
        match toks {
            Ok((t0, t1)) => self.finalize_tokens_b2_step(stream, draft_tok, t0, t1, slot0_replay),
            Err(e) => match self.restore_gdn_snapshots(stream) { Ok(()) => Err(e), Err(re) => Err(bad(format!("{e}; snapshot restore failed: {re}"))) },
        }
    }
}
#[cfg(test)]
#[path = "qwen4_b2_session_tests.rs"]
mod tests;
