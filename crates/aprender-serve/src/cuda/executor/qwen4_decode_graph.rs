//! Q4-CUDA-06b (#8079): Single `cudaGraphExec_t` Qwen4 GPU decode+MTP runner with indirect MoE & rollback cursor.
#[rustfmt::skip]
use std::{collections::BTreeMap, ffi::c_void};
#[rustfmt::skip]
use trueno_gpu::{driver::{CaptureMode, CudaContext, CudaGraphExec, CudaModule, CudaStream, GpuBuffer, LaunchConfig}, kernels::{Kernel, Qwen4MoeIndirectDownSharedKernel, Qwen4MoeIndirectGateUpSwigluKernel}, GpuError};
/// Execution telemetry for captured Qwen4 GPU decode+MTP graphs.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
#[rustfmt::skip]
pub struct Qwen4GraphTelemetry {
    #[doc = "True once a PLE-active layer ran inside the graph (F-Q4F-004)."] pub ple_layer_ran: bool,
    #[doc = "True once cudaGraphExec_t has been captured and instantiated."] pub graph_captured: bool,
    #[doc = "Number of launch_graph replays executed."] pub replay_count: u64,
    #[doc = "Per-kernel launch counts recorded during eager/capture execution."] pub launches_by_kernel: BTreeMap<String, u64>,
    #[doc = "Number of MTP 1-step draft tokens proposed."] pub mtp_drafts_proposed: u64,
    #[doc = "Number of MTP draft tokens accepted (2 tokens committed per pass)."] pub mtp_drafts_accepted: u64,
    #[doc = "Number of MTP draft rejections rolled back to checkpoint + 1."] pub mtp_rollbacks: u64,
}
#[rustfmt::skip]
impl Qwen4GraphTelemetry {
    #[doc = "Total kernel launches recorded across all kernels."] #[must_use] pub fn total_launches(&self) -> u64 { self.launches_by_kernel.values().sum() }
}
/// Device-side KV/GDN sequence position cursor with lossless MTP rollback checkpoint.
#[rustfmt::skip]
pub struct Qwen4SlotCursor { d_pos: GpuBuffer<u32>, pos: u32, max_seq: u32, checkpoint: Option<u32> }
#[rustfmt::skip]
impl Qwen4SlotCursor {
    #[doc = "Allocate a 1-element device cursor initialized to pos = 0."] pub fn new(ctx: &CudaContext, max_seq: u32) -> Result<Self, GpuError> {
        if max_seq == 0 { return Err(GpuError::InvalidLaunchConfig("max_seq must be > 0".into())); }
        Ok(Self { d_pos: GpuBuffer::from_host(ctx, &[0u32])?, pos: 0, max_seq, checkpoint: None })
    }
    #[doc = "Current host-mirrored sequence position."] #[must_use] pub fn pos(&self) -> u32 { self.pos }
    #[doc = "Device pointer to the 1-element u32 position slot."] #[must_use] pub fn device_ptr(&self) -> u64 { self.d_pos.as_ptr() }
    #[doc = "Read the device position slot back to host."] pub fn read_device_pos(&self) -> Result<u32, GpuError> { let mut out = [0u32; 1]; self.d_pos.copy_to_host(&mut out)?; Ok(out[0]) }
    pub(crate) fn checked_next(base: u32, delta: u32, max_seq: u32) -> Result<u32, GpuError> {
        base.checked_add(delta).filter(|&n| n <= max_seq).ok_or_else(|| GpuError::InvalidLaunchConfig("slot cursor exceeds max_seq".into()))
    }
    fn set_pos(&mut self, base: u32, delta: u32) -> Result<u32, GpuError> {
        let next = Self::checked_next(base, delta, self.max_seq)?; self.d_pos.copy_from_host(&[next])?; self.pos = next; Ok(next)
    }
    #[doc = "Advance cursor by delta tokens, failing closed on max_seq overflow."] pub fn advance(&mut self, delta: u32) -> Result<u32, GpuError> { self.set_pos(self.pos, delta) }
    #[doc = "Save current position before launching a speculative MTP draft pass."] pub fn begin_mtp_speculation(&mut self) { self.checkpoint = Some(self.pos); }
    #[doc = "Commit an accepted MTP step (accepted_tokens = 2 for 1-step draft accept)."] pub fn commit_mtp_accept(&mut self, accepted_tokens: u32) -> Result<u32, GpuError> {
        let base = self.checkpoint.take().ok_or_else(|| GpuError::InvalidLaunchConfig("no active MTP checkpoint".into()))?; self.set_pos(base, accepted_tokens)
    }
    #[doc = "Roll back a rejected MTP draft to checkpoint + 1."] pub fn rollback_mtp_reject(&mut self) -> Result<u32, GpuError> {
        let base = self.checkpoint.take().ok_or_else(|| GpuError::InvalidLaunchConfig("no active MTP checkpoint".into()))?; self.set_pos(base, 1)
    }
}

/// Device-resident buffers for indirect-dispatch Q8_0 MoE Gate+Up SwiGLU & Down+Shared kernels.
#[rustfmt::skip]
pub struct Qwen4MoeGraphBuffers {
    #[doc = "Input hidden state [n_embd]."] pub x: GpuBuffer<f32>,
    #[doc = "Routed expert gate weights (Q8_0)."] pub gate_exps: GpuBuffer<u8>,
    #[doc = "Routed expert up weights (Q8_0)."] pub up_exps: GpuBuffer<u8>,
    #[doc = "Routed expert down weights (Q8_0)."] pub down_exps: GpuBuffer<u8>,
    #[doc = "Device-side top-k expert IDs [top_k] (mutated in-place without re-capture)."] pub top_ids: GpuBuffer<u32>,
    #[doc = "Device-side top-k routing weights [top_k]."] pub top_weights: GpuBuffer<f32>,
    #[doc = "Intermediate SwiGLU buffer [top_k * n_ff]."] pub hidden_mid: GpuBuffer<f32>,
    #[doc = "Shared-expert SwiGLU hidden [n_ff]."] pub shexp_hidden: GpuBuffer<f32>,
    #[doc = "Shared-expert down weights (Q8_0)."] pub down_shexp: GpuBuffer<u8>,
    #[doc = "Pre-sigmoided shared-expert scalar gate [1]."] pub shexp_gate: GpuBuffer<f32>,
    #[doc = "Output hidden state [n_embd]."] pub out: GpuBuffer<f32>,
}

/// Pre-loaded Qwen4 CUDA Graph decode+MTP runner (owns captured buffers; drops `graph_exec` first).
#[rustfmt::skip]
pub struct Qwen4DecodeGraphRunner {
    graph_exec: Option<CudaGraphExec>,
    buffers: Option<Qwen4MoeGraphBuffers>,
    k_gate_up: Qwen4MoeIndirectGateUpSwigluKernel,
    k_down_shared: Qwen4MoeIndirectDownSharedKernel,
    m_gate_up: CudaModule,
    m_down_shared: CudaModule,
    #[doc = "Device-side KV/GDN slot cursor with MTP rollback."] pub cursor: Qwen4SlotCursor,
    #[doc = "Graph execution & MTP speculation telemetry."] pub telemetry: Qwen4GraphTelemetry,
}

#[rustfmt::skip]
impl Qwen4DecodeGraphRunner {
    /// Pre-load all indirect-dispatch PTX modules before stream capture.
    pub fn new(ctx: &CudaContext, n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32, max_seq: u32) -> Result<Self, GpuError> {
        let k_gate_up = Qwen4MoeIndirectGateUpSwigluKernel::new(n_embd, n_ff, num_experts, top_k);
        let k_down_shared = Qwen4MoeIndirectDownSharedKernel::new(n_embd, n_ff, num_experts, top_k);
        let m_gate_up = CudaModule::from_ptx(ctx, &k_gate_up.emit_ptx())?;
        let m_down_shared = CudaModule::from_ptx(ctx, &k_down_shared.emit_ptx())?;
        Ok(Self {
            graph_exec: None, buffers: None, k_gate_up, k_down_shared, m_gate_up, m_down_shared,
            cursor: Qwen4SlotCursor::new(ctx, max_seq)?, telemetry: Qwen4GraphTelemetry::default(),
        })
    }
    /// Borrow owned graph buffers (shared reference — prevents dropping captured allocations).
    #[must_use] pub fn buffers(&self) -> Option<&Qwen4MoeGraphBuffers> { self.buffers.as_ref() }
    /// Update device-side indirect routing buffers in place without re-capturing or reallocating.
    pub fn update_routing(&mut self, top_ids: &[u32], top_weights: &[f32]) -> Result<(), GpuError> {
        Self::check_routing_ids(top_ids, self.k_gate_up.num_experts)?;
        let b = self.buffers.as_mut().ok_or_else(|| GpuError::InvalidLaunchConfig("graph not captured".into()))?;
        b.top_ids.copy_from_host(top_ids)?; b.top_weights.copy_from_host(top_weights)
    }
    pub(crate) fn check_routing_ids(top_ids: &[u32], num_experts: u32) -> Result<(), GpuError> {
        if top_ids.iter().any(|&id| id >= num_experts && id != u32::MAX) { return Err(GpuError::InvalidLaunchConfig("top_ids entry out of range".into())); }
        Ok(())
    }
    pub(crate) fn combine_launch_sync(launch: Result<(), GpuError>, sync: Result<(), GpuError>) -> Result<(), GpuError> {
        match (launch, sync) {
            (Err(e), Err(se)) => Err(GpuError::InvalidLaunchConfig(format!("{e}; stream sync also failed: {se}"))),
            (Err(e), Ok(())) => Err(e), (Ok(()), Err(se)) => Err(se), (Ok(()), Ok(())) => Ok(()),
        }
    }

    pub(crate) fn check_buffer_lens(ne: usize, nf: usize, nx: usize, tk: usize, lens: [usize; 11]) -> Result<(), GpuError> {
        if ne == 0 || nf == 0 || ne % 32 != 0 || nf % 32 != 0 {
            return Err(GpuError::InvalidLaunchConfig("MoE dims must be positive multiples of 32".into()));
        }
        let mul = |xs: &[usize]| xs.iter().try_fold(1usize, |a, &v| a.checked_mul(v));
        let (Some(gu_b), Some(dn_b), Some(sh_b), Some(mid_n)) = (mul(&[nx, nf, ne / 32, 34]), mul(&[nx, ne, nf / 32, 34]), mul(&[ne, nf / 32, 34]), mul(&[tk, nf])) else {
            return Err(GpuError::InvalidLaunchConfig("Qwen4MoeGraphBuffers size overflow".into()));
        };
        let req = [ne, ne, gu_b, gu_b, dn_b, tk, tk, mid_n, nf, sh_b, 1];
        if lens.iter().zip(req).any(|(&g, w)| g < w) { return Err(GpuError::InvalidLaunchConfig("Qwen4MoeGraphBuffers length too small".into())); }
        Ok(())
    }
    fn validate_buffers(&self, b: &Qwen4MoeGraphBuffers) -> Result<(), GpuError> {
        let tk = self.k_gate_up.top_k as usize;
        Self::check_buffer_lens(
            self.k_gate_up.n_embd as usize, self.k_gate_up.n_ff as usize, self.k_gate_up.num_experts as usize, tk,
            [b.x.len(), b.out.len(), b.gate_exps.len(), b.up_exps.len(), b.down_exps.len(), b.top_ids.len(), b.top_weights.len(), b.hidden_mid.len(), b.shexp_hidden.len(), b.down_shexp.len(), b.shexp_gate.len()],
        )?;
        let mut ids = vec![0u32; tk]; b.top_ids.copy_to_host(&mut ids)?;
        Self::check_routing_ids(&ids, self.k_gate_up.num_experts)
    }
    fn enqueue_kernels(&mut self, stream: &CudaStream, b: &Qwen4MoeGraphBuffers, ple_active: bool) -> Result<(), GpuError> {
        let (mut px, mut pg, mut pu, mut pids, mut pmid) = (b.x.as_ptr(), b.gate_exps.as_ptr(), b.up_exps.as_ptr(), b.top_ids.as_ptr(), b.hidden_mid.as_ptr());
        let mut a1: [*mut c_void; 5] = [(&mut px as *mut u64).cast(), (&mut pg as *mut u64).cast(), (&mut pu as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pmid as *mut u64).cast()];
        let (mut pd, mut pw, mut psh, mut psd, mut psg, mut pout) = (
            b.down_exps.as_ptr(), b.top_weights.as_ptr(), b.shexp_hidden.as_ptr(),
            b.down_shexp.as_ptr(), b.shexp_gate.as_ptr(), b.out.as_ptr(),
        );
        let mut a2: [*mut c_void; 8] = [
            (&mut pmid as *mut u64).cast(), (&mut pd as *mut u64).cast(), (&mut pids as *mut u64).cast(),
            (&mut pw as *mut u64).cast(), (&mut psh as *mut u64).cast(), (&mut psd as *mut u64).cast(),
            (&mut psg as *mut u64).cast(), (&mut pout as *mut u64).cast(),
        ];
        let c1 = LaunchConfig { grid: self.k_gate_up.grid(), block: self.k_gate_up.block(), shared_mem: 0 };
        let c2 = LaunchConfig { grid: self.k_down_shared.grid(), block: self.k_down_shared.block(), shared_mem: 0 };
        // SAFETY: Buffers are device-allocated with matching shapes; modules are pre-loaded.
        unsafe {
            stream.launch_kernel(&mut self.m_gate_up, self.k_gate_up.name(), &c1, &mut a1)?;
            stream.launch_kernel(&mut self.m_down_shared, self.k_down_shared.name(), &c2, &mut a2)?;
        }
        *self.telemetry.launches_by_kernel.entry(self.k_gate_up.name().into()).or_insert(0) += 1;
        *self.telemetry.launches_by_kernel.entry(self.k_down_shared.name().into()).or_insert(0) += 1;
        self.telemetry.ple_layer_ran |= ple_active;
        Ok(())
    }

    /// Launch the fixed-grid indirect-dispatch MoE kernels eagerly and synchronize unconditionally.
    pub fn launch_eager(&mut self, stream: &CudaStream, b: &Qwen4MoeGraphBuffers, ple_active: bool) -> Result<(), GpuError> {
        self.validate_buffers(b)?;
        let res = self.enqueue_kernels(stream, b, ple_active); Self::combine_launch_sync(res, stream.synchronize())
    }
    /// Take ownership of `b` and capture the fixed-grid sequence into a single `CudaGraphExec`.
    pub fn capture(&mut self, stream: &CudaStream, b: Qwen4MoeGraphBuffers, ple_active: bool) -> Result<(), GpuError> {
        self.validate_buffers(&b)?;
        stream.synchronize()?;
        self.graph_exec = None; self.buffers = None; self.telemetry.graph_captured = false;
        stream.begin_capture(CaptureMode::ThreadLocal)?;
        let res = self.enqueue_kernels(stream, &b, ple_active);
        let graph = stream.end_capture()?; res?;
        let exec = graph.instantiate()?;
        self.buffers = Some(b); self.graph_exec = Some(exec); self.telemetry.graph_captured = true; Ok(())
    }
    /// Replay the captured `CudaGraphExec` and synchronize (safe before subsequent `update_routing()`).
    pub fn replay(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        let exec = self.graph_exec.as_ref().ok_or_else(|| GpuError::InvalidLaunchConfig("graph not captured".into()))?;
        Self::combine_launch_sync(stream.launch_graph(exec), stream.synchronize())?;
        self.telemetry.replay_count += 1; Ok(())
    }
    /// Verify a 1-step MTP draft token against the greedy target token, advancing or rolling back `cursor`.
    pub fn verify_mtp_step(&mut self, draft_token: u32, target_token: u32) -> Result<bool, GpuError> {
        self.telemetry.mtp_drafts_proposed += 1;
        if draft_token == target_token {
            self.cursor.commit_mtp_accept(2)?; self.telemetry.mtp_drafts_accepted += 1; Ok(true)
        } else {
            self.cursor.rollback_mtp_reject()?; self.telemetry.mtp_rollbacks += 1; Ok(false)
        }
    }
}

#[cfg(test)]
#[path = "qwen4_decode_graph_tests.rs"]
mod tests;
