//! CCG-1.4 (#8079): Device-resident Qwen4 QSA sparse-attention KV cache & decode/prefill executor.
#[rustfmt::skip]
use {super::CudaExecutor, crate::{qwen4_exp_attn::ensure_finite, qwen4_qsa_cuda_plan::{build_qsa_rope_tables, select_causal_qsa_tokens, validate_qsa_cuda_layout, QsaCudaLayout}, qwen4_qsa_ref::QsaConfig}, std::ffi::c_void, trueno_gpu::{driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig}, kernels::{Kernel, Qwen4QsaGqaDecodeGateKernel, Qwen4QsaPrepKvAppendKernel}, GpuError}};

fn bad(msg: impl Into<String>) -> GpuError {
    GpuError::InvalidLaunchConfig(msg.into())
}

fn launch(
    stream: &CudaStream,
    m: &mut CudaModule,
    name: &str,
    cfg: LaunchConfig,
    args: &mut [u64],
) -> Result<(), GpuError> {
    let mut ptrs: Vec<*mut c_void> = args
        .iter_mut()
        .map(|a| std::ptr::from_mut(a).cast())
        .collect();
    // SAFETY: Caller validated all device buffer sizes and scalar arguments before launch.
    unsafe { stream.launch_kernel(m, name, &cfg, &mut ptrs) }
}

/// Device-resident QSA layer KV cache and fused QK-norm/RoPE/GQA-gate executor.
#[rustfmt::skip]
pub struct QsaLayerKvCache {
    lay: QsaCudaLayout, pos: u32,
    k_cache: GpuBuffer<f32>, v_cache: GpuBuffer<f32>,
    d_cos: GpuBuffer<f32>, d_sin: GpuBuffer<f32>, d_pos: GpuBuffer<u32>,
    m_prep: CudaModule, m_attn: CudaModule,
}

#[rustfmt::skip]
impl QsaLayerKvCache {
    /// Allocates device KV cache + precomputed RoPE tables and compiles QSA kernels.
    pub fn new(ctx: &CudaContext, cfg: &QsaConfig, max_seq: usize, eps: f32) -> Result<Self, GpuError> {
        let lay = validate_qsa_cuda_layout(cfg, max_seq, eps).map_err(bad)?;
        let kv_elems = lay.max_seq as usize * lay.n_kv as usize * lay.head_dim as usize;
        let (cos_t, sin_t) = build_qsa_rope_tables(max_seq, lay.rotary_dim as usize, cfg.rope_theta);
        let k_prep = Qwen4QsaPrepKvAppendKernel::new(lay.n_heads, lay.n_kv, lay.head_dim, lay.rotary_dim, lay.max_seq, eps);
        let k_attn = Qwen4QsaGqaDecodeGateKernel::new(lay.n_heads, lay.n_kv, lay.head_dim, lay.max_seq);
        Ok(Self {
            lay, pos: 0,
            k_cache: GpuBuffer::new_device(ctx, kv_elems)?,
            v_cache: GpuBuffer::new_device(ctx, kv_elems)?,
            d_cos: GpuBuffer::from_host_device(ctx, &cos_t)?,
            d_sin: GpuBuffer::from_host_device(ctx, &sin_t)?,
            d_pos: GpuBuffer::from_host_device(ctx, &[0u32])?,
            m_prep: CudaModule::from_ptx(ctx, &k_prep.emit_ptx())?,
            m_attn: CudaModule::from_ptx(ctx, &k_attn.emit_ptx())?,
        })
    }

    /// Current number of cached tokens in this layer.
    #[must_use]
    pub const fn pos(&self) -> u32 { self.pos }

    /// Resets KV cursor to 0 without reallocating device buffers.
    pub fn reset(&mut self) -> Result<(), GpuError> {
        self.pos = 0;
        self.d_pos.copy_from_host(&[0u32])
    }

    fn attend_step(&mut self, ctx: &CudaContext, st: &CudaStream, cur_pos: u32, q_rot: &GpuBuffer<f32>, gate: &GpuBuffer<f32>, out: &GpuBuffer<f32>, scores_row: Option<&[f32]>) -> Result<(), GpuError> {
        let (nh, nkv, hd) = (self.lay.n_heads, self.lay.n_kv, self.lay.head_dim);
        let attn_cfg = LaunchConfig { grid: (nh, 1, 1), block: (hd, 1, 1), shared_mem: hd * 4 };
        let complete = (cur_pos as usize + 1) / self.lay.block_size;
        let Some(sr) = scores_row.filter(|_| complete > self.lay.top_blocks) else {
            return launch(st, &mut self.m_attn, "qwen4_qsa_gqa_decode_gate", attn_cfg, &mut [q_rot.as_ptr(), self.k_cache.as_ptr(), self.v_cache.as_ptr(), gate.as_ptr(), self.d_pos.as_ptr(), out.as_ptr()]);
        };
        let toks = select_causal_qsa_tokens(sr, cur_pos as usize, self.lay.block_size, self.lay.top_blocks).map_err(bad)?;
        let tok_elems = (nkv * hd) as usize;
        let (mut dk, mut dv) = (GpuBuffer::<f32>::new_device(ctx, toks.len() * tok_elems)?, GpuBuffer::<f32>::new_device(ctx, toks.len() * tok_elems)?);
        st.synchronize()?;
        for (dst_i, &src_t) in toks.iter().enumerate() {
            dk.copy_from_buffer_at(&self.k_cache, dst_i * tok_elems, src_t * tok_elems, tok_elems)?;
            dv.copy_from_buffer_at(&self.v_cache, dst_i * tok_elems, src_t * tok_elems, tok_elems)?;
        }
        let d_eff = GpuBuffer::from_host_device(ctx, &[(toks.len() - 1) as u32])?;
        launch(st, &mut self.m_attn, "qwen4_qsa_gqa_decode_gate", attn_cfg, &mut [q_rot.as_ptr(), dk.as_ptr(), dv.as_ptr(), gate.as_ptr(), d_eff.as_ptr(), out.as_ptr()])?;
        st.synchronize()
    }

    /// Runs QSA decode (`seq=1`) or prefill (`seq>1`) on GPU with optional block-sparse eviction.
    #[allow(clippy::too_many_arguments)]
    pub fn step_tokens(&mut self, exec: &CudaExecutor, seq: usize, q_raw: &[f32], k_raw: &[f32], v_raw: &[f32], gate: &[f32], q_norm: &[f32], k_norm: &[f32], block_scores: Option<&[f32]>) -> Result<Vec<f32>, GpuError> {
        let (nh, nkv, hd) = (self.lay.n_heads, self.lay.n_kv, self.lay.head_dim);
        let (q_tok, kv_tok) = ((nh * hd) as usize, (nkv * hd) as usize);
        let ok = seq > 0 && (self.pos as usize).checked_add(seq).is_some_and(|e| e <= self.lay.max_seq as usize)
            && q_raw.len() == seq * q_tok && gate.len() == seq * q_tok
            && k_raw.len() == seq * kv_tok && v_raw.len() == seq * kv_tok
            && q_norm.len() == hd as usize && k_norm.len() == hd as usize;
        if !ok { return Err(bad("QSA CUDA step shape or capacity mismatch")); }
        for s in [q_raw, k_raw, v_raw, gate, q_norm, k_norm] { ensure_finite("qsa", s).map_err(bad)?; }
        let stride = block_scores.map(|bs| bs.len() / seq).unwrap_or(0);
        if let Some(bs) = block_scores {
            let need = (self.pos as usize + seq).div_ceil(self.lay.block_size);
            if bs.len() != seq * stride || stride < need { return Err(bad("QSA block_scores shape mismatch")); }
        }
        let (ctx, st) = (&exec.context, &exec.stream);
        let (dqn, dkn) = (GpuBuffer::from_host_device(ctx, q_norm)?, GpuBuffer::from_host_device(ctx, k_norm)?);
        let (d_qrot, d_out) = (GpuBuffer::<f32>::new_device(ctx, q_tok)?, GpuBuffer::<f32>::new_device(ctx, q_tok)?);
        let prep_cfg = LaunchConfig { grid: (nh + nkv, 1, 1), block: (hd, 1, 1), shared_mem: 2 * hd * 4 };
        let mut all_out = Vec::with_capacity(seq * q_tok);
        for t in 0..seq {
            let cur_pos = self.pos + t as u32;
            self.d_pos.copy_from_host(&[cur_pos])?;
            let (dq, dk, dv, dg) = (
                GpuBuffer::from_host_device(ctx, &q_raw[t * q_tok..(t + 1) * q_tok])?,
                GpuBuffer::from_host_device(ctx, &k_raw[t * kv_tok..(t + 1) * kv_tok])?,
                GpuBuffer::from_host_device(ctx, &v_raw[t * kv_tok..(t + 1) * kv_tok])?,
                GpuBuffer::from_host_device(ctx, &gate[t * q_tok..(t + 1) * q_tok])?,
            );
            launch(st, &mut self.m_prep, "qwen4_qsa_prep_kv_append", prep_cfg.clone(), &mut [dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dqn.as_ptr(), dkn.as_ptr(), self.d_cos.as_ptr(), self.d_sin.as_ptr(), self.d_pos.as_ptr(), d_qrot.as_ptr(), self.k_cache.as_ptr(), self.v_cache.as_ptr()])?;
            let srow = block_scores.map(|bs| &bs[t * stride..(t + 1) * stride]);
            self.attend_step(ctx, st, cur_pos, &d_qrot, &dg, &d_out, srow)?;
            st.synchronize()?;
            let mut row = vec![0.0f32; q_tok];
            d_out.copy_to_host(&mut row)?;
            all_out.extend_from_slice(&row);
        }
        ensure_finite("qsa_out", &all_out).map_err(bad)?;
        self.pos += seq as u32;
        Ok(all_out)
    }
}

#[cfg(test)]
#[path = "qwen4_qsa_cuda_tests.rs"]
mod tests;
