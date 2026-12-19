//! Q4-CUDA-09e (#8079): Single `cudaGraphExec_t` B=4 (`K=3` MTP) MoE + LM-head + 4x Argmax decode driver.
use crate::qwen4_b4_mtp_plan::{
    build_b4_graph_report, verify_k3_greedy_step, Qwen4B4GraphBenchReport, Qwen4K3MtpStepOutcome,
};
use crate::qwen4_decode_graph_plan::finish_capture;
use std::ffi::c_void;
use std::time::Instant;
use trueno_gpu::driver::{
    CaptureMode, CudaContext, CudaGraphExec, CudaModule, CudaStream, GpuBuffer, LaunchConfig,
};
use trueno_gpu::kernels::{
    Kernel, Qwen4Bf16GemvKernel, Qwen4DeviceArgmaxKernel, Qwen4MoeIndirectDownShared4Kernel,
    Qwen4MoeIndirectGateUpSwiglu4Kernel,
};
use trueno_gpu::GpuError;
#[rustfmt::skip]
fn bad(msg: impl Into<String>) -> GpuError { GpuError::InvalidLaunchConfig(msg.into()) }
/// Owned device buffers baked into the B=4 `cudaGraphExec_t` (dropped AFTER `graph_exec`).
#[rustfmt::skip]
pub struct Qwen4B4GraphBuffers {
    #[doc = "4-slot inputs."] pub xs: [GpuBuffer<f32>; 4],
    #[doc = "Gate exps Q8_0."] pub gate_exps: GpuBuffer<u8>, #[doc = "Up exps Q8_0."] pub up_exps: GpuBuffer<u8>,
    #[doc = "Down exps Q8_0."] pub down_exps: GpuBuffer<u8>, #[doc = "Down shared Q8_0."] pub down_shexp: GpuBuffer<u8>,
    #[doc = "Top-k IDs."] pub top_ids: GpuBuffer<u32>, #[doc = "Top-k weights."] pub top_weights: GpuBuffer<f32>,
    #[doc = "Shared gate scalar."] pub shexp_gate: GpuBuffer<f32>,
    #[doc = "4-slot MoE hids."] pub hids: [GpuBuffer<f32>; 4], #[doc = "4-slot shared hids."] pub sh_hids: [GpuBuffer<f32>; 4],
    #[doc = "4-slot MoE outs."] pub outs: [GpuBuffer<f32>; 4], #[doc = "BF16 LM-head."] pub w_lm: GpuBuffer<u16>,
    #[doc = "4-slot logits."] pub logits: [GpuBuffer<f32>; 4], #[doc = "4-slot argmax IDs."] pub out_ids: [GpuBuffer<u32>; 4],
}
/// Single-graph B=4 (`K=3` MTP) CUDA decode driver (`graph_exec` dropped first, before `buffers` & modules).
#[rustfmt::skip]
pub struct Qwen4B4GraphDriver {
    graph_exec: Option<CudaGraphExec>, buffers: Option<Qwen4B4GraphBuffers>,
    m_gu: CudaModule, m_dn: CudaModule, m_lm: CudaModule, m_arg: CudaModule,
    k_gu: Qwen4MoeIndirectGateUpSwiglu4Kernel, k_dn: Qwen4MoeIndirectDownShared4Kernel,
    k_lm: Qwen4Bf16GemvKernel, k_arg: Qwen4DeviceArgmaxKernel,
    n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32, vocab: u32,
    cur_pos: u32, max_seq: u32, replay_count: u64, drafted: u64, accepted: u64, rollbacks: u64, committed: u64, elapsed_ms: f64,
}
#[rustfmt::skip]
impl Qwen4B4GraphDriver {
    /// Compile all 4 PTX modules for a B=4 (`K=3` MTP) MoE + LM-head + 4x Argmax graph.
    pub fn new(ctx: &CudaContext, n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32, vocab: u32, max_seq: u32) -> Result<Self, GpuError> {
        if max_seq == 0 { return Err(bad("max_seq must be positive")); }
        let k_gu = Qwen4MoeIndirectGateUpSwiglu4Kernel::new(n_embd, n_ff, num_experts, top_k);
        let k_dn = Qwen4MoeIndirectDownShared4Kernel::new(n_embd, n_ff, num_experts, top_k);
        let k_lm = Qwen4Bf16GemvKernel::new(vocab, n_embd);
        let k_arg = Qwen4DeviceArgmaxKernel::new(vocab);
        Ok(Self {
            graph_exec: None, buffers: None,
            m_gu: CudaModule::from_ptx(ctx, &k_gu.emit_ptx())?, m_dn: CudaModule::from_ptx(ctx, &k_dn.emit_ptx())?,
            m_lm: CudaModule::from_ptx(ctx, &k_lm.emit_ptx())?, m_arg: CudaModule::from_ptx(ctx, &k_arg.emit_ptx())?,
            k_gu, k_dn, k_lm, k_arg, n_embd, n_ff, num_experts, top_k, vocab,
            cur_pos: 0, max_seq, replay_count: 0, drafted: 0, accepted: 0, rollbacks: 0, committed: 0, elapsed_ms: 0.0,
        })
    }
    fn validate_bufs(&self, b: &Qwen4B4GraphBuffers) -> Result<(), GpuError> {
        let (ne, nf, nx, tk, vc) = (self.n_embd as usize, self.n_ff as usize, self.num_experts as usize, self.top_k as usize, self.vocab as usize);
        let (gu_b, dn_b, sh_b) = (nx * nf * (ne / 32) * 34, nx * ne * (nf / 32) * 34, ne * (nf / 32) * 34);
        let ok = b.top_ids.len() == tk && b.top_weights.len() == tk && b.shexp_gate.len() == 1 && b.w_lm.len() == vc * ne
            && b.gate_exps.len() == gu_b && b.up_exps.len() == gu_b && b.down_exps.len() == dn_b && b.down_shexp.len() == sh_b
            && (0..4).all(|i| b.xs[i].len() == ne && b.hids[i].len() == tk * nf && b.sh_hids[i].len() == nf && b.outs[i].len() == ne && b.logits[i].len() == vc && b.out_ids[i].len() == 1);
        if ok { Ok(()) } else { Err(bad("B=4 graph buffer length mismatch")) }
    }
    fn enqueue_b4(&mut self, stream: &CudaStream, b: &Qwen4B4GraphBuffers) -> Result<(), GpuError> {
        let (mut x0, mut x1, mut x2, mut x3) = (b.xs[0].as_ptr(), b.xs[1].as_ptr(), b.xs[2].as_ptr(), b.xs[3].as_ptr());
        let (mut pg, mut pu, mut pd, mut pds, mut psg) = (b.gate_exps.as_ptr(), b.up_exps.as_ptr(), b.down_exps.as_ptr(), b.down_shexp.as_ptr(), b.shexp_gate.as_ptr());
        let (mut pi, mut pw) = (b.top_ids.as_ptr(), b.top_weights.as_ptr());
        let (mut h0, mut h1, mut h2, mut h3) = (b.hids[0].as_ptr(), b.hids[1].as_ptr(), b.hids[2].as_ptr(), b.hids[3].as_ptr());
        let (mut s0, mut s1, mut s2, mut s3) = (b.sh_hids[0].as_ptr(), b.sh_hids[1].as_ptr(), b.sh_hids[2].as_ptr(), b.sh_hids[3].as_ptr());
        let (mut o0, mut o1, mut o2, mut o3) = (b.outs[0].as_ptr(), b.outs[1].as_ptr(), b.outs[2].as_ptr(), b.outs[3].as_ptr());
        let mut agu: [*mut c_void; 11] = [(&raw mut x0).cast(), (&raw mut x1).cast(), (&raw mut x2).cast(), (&raw mut x3).cast(), (&raw mut pg).cast(), (&raw mut pu).cast(), (&raw mut pi).cast(), (&raw mut h0).cast(), (&raw mut h1).cast(), (&raw mut h2).cast(), (&raw mut h3).cast()];
        let mut adn: [*mut c_void; 17] = [(&raw mut h0).cast(), (&raw mut h1).cast(), (&raw mut h2).cast(), (&raw mut h3).cast(), (&raw mut pd).cast(), (&raw mut pi).cast(), (&raw mut pw).cast(), (&raw mut s0).cast(), (&raw mut s1).cast(), (&raw mut s2).cast(), (&raw mut s3).cast(), (&raw mut pds).cast(), (&raw mut psg).cast(), (&raw mut o0).cast(), (&raw mut o1).cast(), (&raw mut o2).cast(), (&raw mut o3).cast()];
        unsafe {
            stream.launch_kernel(&mut self.m_gu, self.k_gu.name(), &LaunchConfig { grid: self.k_gu.grid(), block: self.k_gu.block(), shared_mem: 0 }, &mut agu)?;
            stream.launch_kernel(&mut self.m_dn, self.k_dn.name(), &LaunchConfig { grid: self.k_dn.grid(), block: self.k_dn.block(), shared_mem: 0 }, &mut adn)?;
            for i in 0..4 {
                let (mut pw_lm, mut px, mut pl, mut pt) = (b.w_lm.as_ptr(), b.outs[i].as_ptr(), b.logits[i].as_ptr(), b.out_ids[i].as_ptr());
                let mut alm: [*mut c_void; 3] = [(&raw mut pw_lm).cast(), (&raw mut px).cast(), (&raw mut pl).cast()];
                let mut aar: [*mut c_void; 2] = [(&raw mut pl).cast(), (&raw mut pt).cast()];
                stream.launch_kernel(&mut self.m_lm, self.k_lm.name(), &LaunchConfig { grid: self.k_lm.grid(), block: self.k_lm.block(), shared_mem: 0 }, &mut alm)?;
                stream.launch_kernel(&mut self.m_arg, self.k_arg.name(), &LaunchConfig { grid: self.k_arg.grid(), block: self.k_arg.block(), shared_mem: self.k_arg.shared_mem_bytes() }, &mut aar)?;
            }
        }
        Ok(())
    }
    /// Capture the 10-node B=4 graph and take ownership of `buffers`.
    pub fn capture(&mut self, stream: &CudaStream, b: Qwen4B4GraphBuffers) -> Result<(), GpuError> {
        self.validate_bufs(&b)?; stream.synchronize()?; stream.begin_capture(CaptureMode::ThreadLocal)?;
        let cap_res = self.enqueue_b4(stream, &b).map_err(|e| e.to_string());
        let end_res = stream.end_capture().and_then(|g| g.instantiate()).map_err(|e| e.to_string());
        self.graph_exec = Some(finish_capture(cap_res, end_res).map_err(bad)?); self.buffers = Some(b);
        Ok(())
    }
    /// Replay the captured B=4 graph, time wall-clock latency via `Instant::now()`, and verify `K=3` drafts.
    pub fn step_b4_mtp_graph(&mut self, stream: &CudaStream, draft_toks: [u32; 3]) -> Result<Qwen4K3MtpStepOutcome, GpuError> {
        let exec = self.graph_exec.as_ref().ok_or_else(|| bad("B=4 graph not captured"))?;
        let bufs = self.buffers.as_ref().ok_or_else(|| bad("B=4 graph buffers missing"))?;
        let t0 = Instant::now(); stream.launch_graph(exec)?; stream.synchronize()?;
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut argmax = [0u32; 4];
        for i in 0..4 { let mut t = [0u32; 1]; bufs.out_ids[i].copy_to_host(&mut t)?; argmax[i] = t[0]; }
        let out = verify_k3_greedy_step(self.cur_pos, self.max_seq, self.vocab, draft_toks, argmax).map_err(bad)?;
        self.elapsed_ms += dt_ms; self.replay_count += 1; self.drafted += 3;
        self.accepted += u64::from(out.accepted_count); self.rollbacks += u64::from(out.rolled_back);
        self.committed += u64::from(out.committed_len); self.cur_pos = out.next_pos;
        Ok(out)
    }
    /// Return measured wall-clock `Qwen4B4GraphBenchReport`.
    #[must_use]
    pub fn report(&self) -> Qwen4B4GraphBenchReport {
        build_b4_graph_report(self.graph_exec.is_some(), self.replay_count, self.drafted, self.accepted, self.rollbacks, self.committed, self.elapsed_ms)
    }
}
#[cfg(test)]
#[path = "qwen4_b4_graph_tests.rs"]
mod tests;
