//! CCG-1.4 (#8079): Unconditional pure-CPU layout, RoPE table, and block-sparse selection for `QsaLayerKvCache`.

use crate::qwen4_qsa_ref::{select_top_blocks, QsaConfig};

/// Validated QSA CUDA KV-cache dimensions.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaCudaLayout {
    #[doc = "Query head count."] pub n_heads: u32,
    #[doc = "KV head count."] pub n_kv: u32,
    #[doc = "Per-head dimension (pow2 in 32..=512)."] pub head_dim: u32,
    #[doc = "Rotated dims per head (even, <= head_dim)."] pub rotary_dim: u32,
    #[doc = "Maximum sequence capacity in KV cache."] pub max_seq: u32,
    #[doc = "Tokens per sparse-attention block."] pub block_size: usize,
    #[doc = "Maximum complete causal blocks attended per query."] pub top_blocks: usize,
}

fn to_u32(v: usize, label: &str) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("QSA {label} exceeds u32"))
}

/// Validates QSA CUDA config, `max_seq`, and `eps`, returning [`QsaCudaLayout`].
#[rustfmt::skip]
pub fn validate_qsa_cuda_layout(cfg: &QsaConfig, max_seq: usize, eps: f32) -> Result<QsaCudaLayout, String> {
    cfg.validate().map_err(|e| e.to_string())?;
    (eps.is_finite() && eps > 0.0).then_some(()).ok_or("QSA eps must be finite and > 0")?;
    let hd = cfg.head_dim;
    ((32..=512).contains(&hd) && hd.is_power_of_two()).then_some(()).ok_or("QSA head_dim must be pow2 in 32..=512")?;
    (max_seq > 0).then_some(()).ok_or("QSA max_seq must be > 0")?;
    let (nh, nkv, rot, ms) = (to_u32(cfg.num_q_heads, "n_heads")?, to_u32(cfg.num_kv_heads, "n_kv")?, to_u32(cfg.rotary_dim(), "rotary_dim")?, to_u32(max_seq, "max_seq")?);
    ms.checked_mul(nkv).and_then(|v| v.checked_mul(hd as u32)).ok_or("QSA KV cache size overflows u32")?;
    Ok(QsaCudaLayout { n_heads: nh, n_kv: nkv, head_dim: hd as u32, rotary_dim: rot, max_seq: ms, block_size: cfg.block_size, top_blocks: cfg.top_blocks })
}

/// Validates step buffer lengths and optional `block_scores` stride, returning `block_scores` row stride.
#[rustfmt::skip]
pub fn validate_qsa_step_shapes(lay: &QsaCudaLayout, pos: u32, seq: usize, lens: [usize; 6], scores_len: Option<usize>) -> Result<usize, String> {
    let (q_tok, kv_tok, hd) = ((lay.n_heads * lay.head_dim) as usize, (lay.n_kv * lay.head_dim) as usize, lay.head_dim as usize);
    let checks = [
        seq > 0,
        (pos as usize).checked_add(seq).is_some_and(|e| e <= lay.max_seq as usize),
        lens[0] == seq * q_tok, lens[1] == seq * kv_tok, lens[2] == seq * kv_tok,
        lens[3] == seq * q_tok, lens[4] == hd, lens[5] == hd,
    ];
    checks.into_iter().all(|b| b).then_some(()).ok_or("QSA CUDA step shape or capacity mismatch")?;
    let Some(sl) = scores_len else { return Ok(0); };
    let (stride, need) = (sl / seq, (pos as usize + seq).div_ceil(lay.block_size));
    (sl == seq * stride && stride >= need).then_some(stride).ok_or_else(|| "QSA block_scores shape mismatch".into())
}

/// Precomputes `[max_seq, rotary_dim]` NeoX half-split RoPE `(cos, sin)` tables.
#[rustfmt::skip]
pub fn build_qsa_rope_tables(max_seq: usize, rotary_dim: usize, rope_theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = rotary_dim / 2;
    let inv_freq: Vec<f64> = (0..half).map(|i| rope_theta.powf(-(2.0 * i as f64) / rotary_dim as f64)).collect();
    let (mut cos_t, mut sin_t) = (vec![0.0f32; max_seq * rotary_dim], vec![0.0f32; max_seq * rotary_dim]);
    for pos in 0..max_seq {
        let base = pos * rotary_dim;
        for i in 0..half {
            let (s, c) = (pos as f64 * inv_freq[i]).sin_cos();
            cos_t[base + i] = c as f32; cos_t[base + half + i] = c as f32;
            sin_t[base + i] = s as f32; sin_t[base + half + i] = s as f32;
        }
    }
    (cos_t, sin_t)
}

/// Selects causal token indices for query at `pos` using `top_blocks` complete blocks + incomplete tail.
#[rustfmt::skip]
pub fn select_causal_qsa_tokens(scores: &[f32], pos: usize, block_size: usize, top_blocks: usize) -> Result<Vec<usize>, String> {
    let complete = (pos + 1) / block_size;
    (scores.len() >= complete).then_some(()).ok_or("QSA block_scores shorter than complete causal blocks")?;
    let chosen = select_top_blocks(&scores[..complete], top_blocks).map_err(|e| e.to_string())?;
    let mut toks: Vec<usize> = chosen.into_iter().flat_map(|b| (b * block_size)..((b + 1) * block_size)).collect();
    toks.extend((complete * block_size)..=pos);
    Ok(toks)
}

#[cfg(test)]
#[path = "qwen4_qsa_cuda_plan_tests.rs"]
mod tests;
