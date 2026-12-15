//! Qwen4 real Layer 3 QSA block with autograd backward (#8892, G9 S8c).

use crate::autograd::{add, matmul_nt};
use crate::transformer::qwen4_gated_residual::wrap_op;
use crate::transformer::qwen4_moe::Qwen4FrozenMoe;
use crate::transformer::qwen4_qsa_attn::qsa_selected_attn_tensor;
use crate::transformer::qwen4_qsa_ops::partial_rope_tensor;
use crate::{Error, Result, Tensor};

/// Layer 3 QSA block: RMSNorm -> Q/K/V -> partial RoPE -> QSA selected attn -> O -> residual -> MoE.
#[derive(Clone)]
pub struct Qwen4RealQsaBlock {
    /// Hidden dimension `H`.
    pub hidden: usize,
    /// Number of query heads.
    pub num_heads: usize,
    /// Number of key/value heads.
    pub num_kv_heads: usize,
    /// Per-head Q/K dimension.
    pub head_dim: usize,
    /// Per-head V dimension (may differ from `head_dim`).
    pub value_dim: usize,
    /// Number of rotary channels (must be even and `<= head_dim`).
    pub rotary_dim: usize,
    /// RoPE base frequency `theta`.
    pub rope_theta: f32,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Attention input RMSNorm weight `[H]`.
    pub attn_norm: Tensor,
    /// Query projection `[num_heads * head_dim, H]`.
    pub w_q: Tensor,
    /// Key projection `[num_kv_heads * head_dim, H]`.
    pub w_k: Tensor,
    /// Value projection `[num_kv_heads * value_dim, H]`.
    pub w_v: Tensor,
    /// Output projection `[H, num_heads * value_dim]`.
    pub w_o: Tensor,
    /// FFN input RMSNorm weight `[H]`.
    pub ffn_norm: Tensor,
    /// Frozen-expert + trainable shared-expert MoE layer.
    pub moe: Qwen4FrozenMoe,
}

fn rms_norm_tensor(x: &Tensor, w: &Tensor, seq: usize, h: usize, eps: f32) -> Tensor {
    let (xd, wd) = (x.data().to_vec(), w.data().to_vec());
    let mut out = vec![0.0_f32; seq * h];
    let mut inv_rms = vec![0.0_f32; seq];
    for t in 0..seq {
        let row = &xd[t * h..(t + 1) * h];
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / h as f32;
        let ir = (mean_sq + eps).sqrt().recip();
        inv_rms[t] = ir;
        for d in 0..h {
            out[t * h + d] = row[d] * ir * wd[d];
        }
    }
    wrap_op(out, [x, w], move |g| {
        let (mut gx, mut gw) = (vec![0.0_f32; seq * h], vec![0.0_f32; h]);
        for t in 0..seq {
            let ir = inv_rms[t];
            let mut dot = 0.0_f32;
            for d in 0..h {
                let gi = g[t * h + d];
                let xi = xd[t * h + d];
                gw[d] += gi * xi * ir;
                dot += gi * wd[d] * xi;
            }
            let scale = dot * ir * ir / h as f32;
            for d in 0..h {
                let i = t * h + d;
                gx[i] = (g[i] * wd[d] - xd[i] * scale) * ir;
            }
        }
        Some([gx, gw])
    })
}

fn build_causal_selection(seq_len: usize, top_k_indices: &[usize]) -> Result<Vec<Vec<usize>>> {
    if top_k_indices.iter().any(|&j| j >= seq_len) {
        return Err(Error::InvalidParameter(
            "qwen4_real_qsa_block: top_k_indices contains out-of-range index".into(),
        ));
    }
    Ok((0..seq_len)
        .map(|t| {
            let mut idxs: Vec<usize> = top_k_indices.iter().copied().filter(|&j| j <= t).collect();
            if idxs.is_empty() {
                idxs.push(t);
            }
            idxs
        })
        .collect())
}

fn apply_sigmoid_gate_tensor(attn: &Tensor, gate_logits: &Tensor) -> Tensor {
    let (ad, gd) = (attn.data().to_vec(), gate_logits.data().to_vec());
    let mut sig = vec![0.0_f32; ad.len()];
    let mut out = vec![0.0_f32; ad.len()];
    for i in 0..ad.len() {
        let s = 1.0_f32 / (1.0_f32 + (-gd[i]).exp());
        sig[i] = s;
        out[i] = ad[i] * s;
    }
    wrap_op(out, [attn, gate_logits], move |dout| {
        let (mut da, mut dg) = (vec![0.0_f32; ad.len()], vec![0.0_f32; ad.len()]);
        for i in 0..ad.len() {
            let s = sig[i];
            da[i] = dout[i] * s;
            dg[i] = dout[i] * ad[i] * s * (1.0_f32 - s);
        }
        Some([da, dg])
    })
}

impl Qwen4RealQsaBlock {
    /// Forward pass for training with autograd backward through QSA attention and shared MoE.
    pub fn forward_train(
        &self,
        x: &Tensor,
        seq_len: usize,
        top_k_indices: &[usize],
    ) -> Result<Tensor> {
        self.forward_train_with_gate(x, seq_len, top_k_indices, None)
    }

    /// Forward pass with optional packed Q-gate projection `[num_heads * value_dim, hidden]`,
    /// applying `attn * sigmoid(x_norm @ q_gate^T)` before `w_o` (matching `qwen4_qsa_qmat.rs`).
    pub fn forward_train_with_gate(
        &self,
        x: &Tensor,
        seq_len: usize,
        top_k_indices: &[usize],
        q_gate: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_train_full(x, seq_len, top_k_indices, q_gate, None, None)
    }

    /// Forward pass with optional packed Q-gate and per-head Q/K RMSNorm weights `[head_dim]`,
    /// matching `aprender-serve/src/qwen4_qsa_qmat.rs:86-93` (Q/K per-head RMSNorm -> RoPE -> attn -> sigmoid gate).
    pub fn forward_train_full(
        &self,
        x: &Tensor,
        seq_len: usize,
        top_k_indices: &[usize],
        q_gate: Option<&Tensor>,
        q_norm: Option<&Tensor>,
        k_norm: Option<&Tensor>,
    ) -> Result<Tensor> {
        let h = self.hidden;
        if seq_len == 0 || h == 0 || x.len() != seq_len * h {
            return Err(Error::InvalidParameter(format!(
                "qwen4_real_qsa_block: input len {} != seq_len({seq_len}) * hidden({h})",
                x.len()
            )));
        }
        if let Some(qn) = q_norm {
            if qn.len() != self.head_dim {
                return Err(Error::InvalidParameter(format!(
                    "qwen4_real_qsa_block: q_norm len {} != head_dim({})",
                    qn.len(),
                    self.head_dim
                )));
            }
        }
        if let Some(kn) = k_norm {
            if kn.len() != self.head_dim {
                return Err(Error::InvalidParameter(format!(
                    "qwen4_real_qsa_block: k_norm len {} != head_dim({})",
                    kn.len(),
                    self.head_dim
                )));
            }
        }
        let sel = build_causal_selection(seq_len, top_k_indices)?;
        let xn = rms_norm_tensor(x, &self.attn_norm, seq_len, h, self.rms_eps);
        let q = matmul_nt(&xn, &self.w_q, seq_len, h, self.num_heads * self.head_dim);
        let k = matmul_nt(&xn, &self.w_k, seq_len, h, self.num_kv_heads * self.head_dim);
        let v = matmul_nt(&xn, &self.w_v, seq_len, h, self.num_kv_heads * self.value_dim);
        let q = match q_norm {
            Some(qn) => {
                rms_norm_tensor(&q, qn, seq_len * self.num_heads, self.head_dim, self.rms_eps)
            }
            None => q,
        };
        let k = match k_norm {
            Some(kn) => {
                rms_norm_tensor(&k, kn, seq_len * self.num_kv_heads, self.head_dim, self.rms_eps)
            }
            None => k,
        };
        let q_rope = partial_rope_tensor(
            &q,
            seq_len,
            self.num_heads,
            self.head_dim,
            self.rotary_dim,
            self.rope_theta,
            0,
        )?;
        let k_rope = partial_rope_tensor(
            &k,
            seq_len,
            self.num_kv_heads,
            self.head_dim,
            self.rotary_dim,
            self.rope_theta,
            0,
        )?;
        let attn = qsa_selected_attn_tensor(
            &q_rope,
            &k_rope,
            &v,
            seq_len,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.value_dim,
            &sel,
        )?;
        let attn = if let Some(gw) = q_gate {
            let gate_logits = matmul_nt(&xn, gw, seq_len, h, self.num_heads * self.value_dim);
            apply_sigmoid_gate_tensor(&attn, &gate_logits)
        } else {
            attn
        };
        let o = matmul_nt(&attn, &self.w_o, seq_len, self.num_heads * self.value_dim, h);
        let h1 = add(x, &o);
        let fn_in = rms_norm_tensor(&h1, &self.ffn_norm, seq_len, h, self.rms_eps);
        let moe_out = self.moe.forward(&fn_in)?;
        Ok(add(&h1, &moe_out))
    }
}
