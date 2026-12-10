//! Qwen4 QSA attention: pure-Rust fp32 CPU reference (#8270, QWEN4-001 rev 4 §2, §3 P1, §7.1).
//!
//! This is the executable reference the QSA kernels are judged against. It is
//! deliberately simple: f64 accumulation, no SIMD, no caching, one sequence per call.
//!
//! # Layout (row-major, one sequence)
//! - `q`, `gate`: `[seq, num_q_heads, head_dim]`
//! - `k`, `v`: `[seq, num_kv_heads, head_dim]`
//! - output: `[seq, num_q_heads, head_dim]`
//! - `block_scores`: `[seq, n_blocks]` with `n_blocks = ceil(seq / block_size)`. Row `t`
//!   scores the blocks; only blocks `0..=t / block_size` are causal candidates for `t`.
//!
//! # Semantics
//! - **Partial RoPE** is `NeoX` half-split (as in Qwen3.5/Qwen4): on the first
//!   `rotary_dim` dims of each head, pairs `(i, i + rotary_dim / 2)` rotate with
//!   frequency `theta^(-2i / rotary_dim)` at angle `(pos_offset + t) * freq`. Dims
//!   `rotary_dim..head_dim` are never touched, not even by a float round-trip.
//! - **Attention** is GQA with `scale = 1 / sqrt(head_dim)`, softmax in f64 over the
//!   allowed keys, then the output is multiplied element-wise by `sigmoid(gate)`.
//! - **Block-sparse** keeps, per query, the `top_blocks` highest-scoring causal blocks
//!   (ties go to the lower block index). Tokens in evicted blocks are not keys at all,
//!   so they contribute exactly zero, not "approximately" zero.

use std::cmp::Ordering;

use thiserror::Error;

/// Errors from the QSA reference. Shape and value violations are reported, never panicked on.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum QsaError {
    /// A configuration value is outside its valid domain.
    #[error("invalid QSA config: {0}")]
    InvalidConfig(&'static str),
    /// A buffer length does not match the declared shape.
    #[error("length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Length implied by the shape.
        expected: usize,
        /// Length actually supplied.
        actual: usize,
    },
    /// An input contains NaN or infinity.
    #[error("non-finite input value")]
    NonFiniteInput,
}

/// Qwen4 QSA attention configuration (Qwen4: 16 q heads, 2 kv heads, `head_dim` 256,
/// partial rotary factor 0.25, theta 1e7, block size 4, top 512 blocks = 2048 tokens).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QsaConfig {
    /// Query heads.
    pub num_q_heads: usize,
    /// Key/value heads; must divide `num_q_heads`.
    pub num_kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Fraction of `head_dim` that is rotated; in `(0, 1]`, rotary dim must be even.
    pub partial_rotary_factor: f32,
    /// RoPE base frequency.
    pub rope_theta: f64,
    /// Tokens per indexer block.
    pub block_size: usize,
    /// Blocks kept per query in the block-sparse path.
    pub top_blocks: usize,
}

impl QsaConfig {
    /// Number of rotated dims per head: `floor(head_dim * partial_rotary_factor)`.
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f32 * self.partial_rotary_factor) as usize
    }

    /// Checks every configuration invariant; the forward functions call this first.
    pub fn validate(&self) -> Result<(), QsaError> {
        self.validate_heads()?;
        self.validate_rope()?;
        if self.block_size == 0 {
            return Err(QsaError::InvalidConfig("block_size must be > 0"));
        }
        if self.top_blocks == 0 {
            return Err(QsaError::InvalidConfig("top_blocks must be > 0"));
        }
        Ok(())
    }

    /// Head counts and head dim.
    fn validate_heads(&self) -> Result<(), QsaError> {
        if self.num_q_heads == 0 || self.num_kv_heads == 0 {
            return Err(QsaError::InvalidConfig("head counts must be > 0"));
        }
        if !self.num_q_heads.is_multiple_of(self.num_kv_heads) {
            return Err(QsaError::InvalidConfig(
                "num_kv_heads must divide num_q_heads",
            ));
        }
        if self.head_dim == 0 {
            return Err(QsaError::InvalidConfig("head_dim must be > 0"));
        }
        Ok(())
    }

    /// Partial rotary factor, rotary dim parity and RoPE base.
    fn validate_rope(&self) -> Result<(), QsaError> {
        if !(self.partial_rotary_factor > 0.0 && self.partial_rotary_factor <= 1.0) {
            return Err(QsaError::InvalidConfig(
                "partial_rotary_factor must be in (0, 1]",
            ));
        }
        let rot = self.rotary_dim();
        if rot == 0 || !rot.is_multiple_of(2) {
            return Err(QsaError::InvalidConfig("rotary_dim must be even and > 0"));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err(QsaError::InvalidConfig("rope_theta must be finite and > 0"));
        }
        Ok(())
    }
}

fn ensure_len(actual: usize, expected: usize) -> Result<(), QsaError> {
    if actual == expected {
        Ok(())
    } else {
        Err(QsaError::LengthMismatch { expected, actual })
    }
}

fn ensure_finite(xs: &[f32]) -> Result<(), QsaError> {
    if xs.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(QsaError::NonFiniteInput)
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum()
}

/// Rotates the first `rotary_dim` dims of one head row (`NeoX` half-split).
fn rotate_half(row: &mut [f32], rotary_dim: usize, inv_freq: &[f64], pos: f64) {
    let half = rotary_dim / 2;
    for (i, f) in inv_freq.iter().enumerate() {
        let (sin, cos) = (pos * *f).sin_cos();
        let a = f64::from(row[i]);
        let b = f64::from(row[i + half]);
        row[i] = (a * cos - b * sin) as f32;
        row[i + half] = (b * cos + a * sin) as f32;
    }
}

/// Applies `NeoX` half-split partial RoPE in place to `x` laid out as
/// `[seq_len, num_heads, head_dim]`. Only `0..rotary_dim` of each head is rotated;
/// `rotary_dim..head_dim` is left bit-identical. Token `t` sits at position `pos_offset + t`.
pub fn apply_partial_rope(
    x: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f64,
    pos_offset: usize,
) -> Result<(), QsaError> {
    if num_heads == 0 || head_dim == 0 {
        return Err(QsaError::InvalidConfig("heads and head_dim must be > 0"));
    }
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
        return Err(QsaError::InvalidConfig(
            "rotary_dim must be even, > 0 and <= head_dim",
        ));
    }
    if !(rope_theta.is_finite() && rope_theta > 0.0) {
        return Err(QsaError::InvalidConfig("rope_theta must be finite and > 0"));
    }
    let expected = seq_len
        .checked_mul(num_heads)
        .and_then(|n| n.checked_mul(head_dim))
        .ok_or(QsaError::InvalidConfig("tensor shape overflow"))?;
    ensure_len(x.len(), expected)?;
    ensure_finite(x)?;
    let inv_freq: Vec<f64> = (0..rotary_dim / 2)
        .map(|i| rope_theta.powf(-(2.0 * i as f64) / rotary_dim as f64))
        .collect();
    for t in 0..seq_len {
        let pos = (pos_offset + t) as f64;
        for h in 0..num_heads {
            let at = (t * num_heads + h) * head_dim;
            rotate_half(&mut x[at..at + head_dim], rotary_dim, &inv_freq, pos);
        }
    }
    Ok(())
}

/// Validates the config and every buffer shape/value of a forward call.
fn check_inputs(
    cfg: &QsaConfig,
    seq_len: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
) -> Result<(), QsaError> {
    cfg.validate()?;
    let q_len = seq_len
        .checked_mul(cfg.num_q_heads)
        .and_then(|n| n.checked_mul(cfg.head_dim))
        .ok_or(QsaError::InvalidConfig("query tensor shape overflow"))?;
    let kv_len = seq_len
        .checked_mul(cfg.num_kv_heads)
        .and_then(|n| n.checked_mul(cfg.head_dim))
        .ok_or(QsaError::InvalidConfig("kv tensor shape overflow"))?;
    ensure_len(q.len(), q_len)?;
    ensure_len(gate.len(), q_len)?;
    ensure_len(k.len(), kv_len)?;
    ensure_len(v.len(), kv_len)?;
    ensure_finite(q)?;
    ensure_finite(k)?;
    ensure_finite(v)?;
    ensure_finite(gate)
}

/// Returns post-RoPE copies of `q` and `k`.
fn rotated_qk(
    cfg: &QsaConfig,
    seq_len: usize,
    q: &[f32],
    k: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), QsaError> {
    let rot = cfg.rotary_dim();
    let mut qr = q.to_vec();
    let mut kr = k.to_vec();
    apply_partial_rope(
        &mut qr,
        seq_len,
        cfg.num_q_heads,
        cfg.head_dim,
        rot,
        cfg.rope_theta,
        0,
    )?;
    apply_partial_rope(
        &mut kr,
        seq_len,
        cfg.num_kv_heads,
        cfg.head_dim,
        rot,
        cfg.rope_theta,
        0,
    )?;
    Ok((qr, kr))
}

/// Head geometry shared by the attention kernels.
#[derive(Clone, Copy)]
struct Geom {
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

/// Borrowed attention tensors for one forward pass.
#[derive(Clone, Copy)]
struct QsaTensors<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    gate: &'a [f32],
}

/// Gated softmax attention of one query head over the token indices in `keys`.
/// An empty key set yields zeros.
fn attend_head(
    g: Geom,
    tensors: QsaTensors<'_>,
    q_at: usize,
    kv_head: usize,
    keys: &[usize],
    out: &mut [f32],
) {
    let d = g.head_dim;
    let q_row = &tensors.q[q_at..q_at + d];
    let gate_row = &tensors.gate[q_at..q_at + d];
    out.fill(0.0);
    if keys.is_empty() {
        return;
    }
    let scale = 1.0 / (d as f64).sqrt();
    let at = |j: usize| (j * g.kv_heads + kv_head) * d;
    let logits: Vec<f64> = keys
        .iter()
        .map(|&j| dot_f64(q_row, &tensors.k[at(j)..at(j) + d]) * scale)
        .collect();
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
    let denom: f64 = weights.iter().sum();
    let mut acc = vec![0f64; d];
    for (&j, w) in keys.iter().zip(&weights) {
        for (a, val) in acc.iter_mut().zip(&tensors.v[at(j)..at(j) + d]) {
            *a += w * f64::from(*val);
        }
    }
    for ((o, a), gt) in out.iter_mut().zip(&acc).zip(gate_row) {
        *o = ((a / denom) * sigmoid(f64::from(*gt))) as f32;
    }
}

/// Attends every query head of token `t` over `keys`, writing its output row.
fn attend_row(g: Geom, tensors: QsaTensors<'_>, t: usize, keys: &[usize], out: &mut [f32]) {
    let d = g.head_dim;
    let group = g.q_heads / g.kv_heads;
    for h in 0..g.q_heads {
        let at = t * g.q_heads * d + h * d;
        attend_head(g, tensors, at, h / group, keys, &mut out[at..at + d]);
    }
}

fn geom(cfg: &QsaConfig) -> Geom {
    Geom {
        q_heads: cfg.num_q_heads,
        kv_heads: cfg.num_kv_heads,
        head_dim: cfg.head_dim,
    }
}

/// Dense causal QSA attention: partial RoPE on Q and K, GQA softmax over `0..=t`,
/// then `* sigmoid(gate)`. Returns `[seq, num_q_heads, head_dim]`.
pub fn qsa_dense_forward(
    cfg: &QsaConfig,
    seq_len: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
) -> Result<Vec<f32>, QsaError> {
    check_inputs(cfg, seq_len, q, k, v, gate)?;
    let (qr, kr) = rotated_qk(cfg, seq_len, q, k)?;
    let g = geom(cfg);
    let tensors = QsaTensors {
        q: &qr,
        k: &kr,
        v,
        gate,
    };
    let mut out = vec![0f32; seq_len * g.q_heads * g.head_dim];
    for t in 0..seq_len {
        let keys: Vec<usize> = (0..=t).collect();
        attend_row(g, tensors, t, &keys, &mut out);
    }
    Ok(out)
}

/// Selects up to `max_blocks` highest-scoring blocks. Ties go to the lower block index,
/// so the result is deterministic. Returns the chosen indices sorted ascending.
pub fn select_top_blocks(block_scores: &[f32], max_blocks: usize) -> Result<Vec<usize>, QsaError> {
    if max_blocks == 0 {
        return Err(QsaError::InvalidConfig("max_blocks must be > 0"));
    }
    ensure_finite(block_scores)?;
    let mut idx: Vec<usize> = (0..block_scores.len()).collect();
    idx.sort_by(|&a, &b| {
        block_scores[b]
            .partial_cmp(&block_scores[a])
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(max_blocks);
    idx.sort_unstable();
    Ok(idx)
}

/// Tokens (clipped at `t`) covered by the chosen blocks, in ascending order.
fn tokens_of_blocks(chosen: &[usize], block_size: usize, t: usize) -> Vec<usize> {
    chosen
        .iter()
        .flat_map(|&b| (b * block_size)..((b + 1) * block_size).min(t + 1))
        .collect()
}

/// Block-sparse QSA attention. For each query `t`, only the `top_blocks` highest-scoring
/// complete causal blocks (`0..(t + 1) / block_size`, scored by row `t` of `block_scores`)
/// become keys. The incomplete block holding `t` is always kept on top of the budget, so up
/// to `block_size - 1` extra tokens are attended. Tokens in every other block contribute
/// exactly zero. When the budget covers every complete block this equals [`qsa_dense_forward`].
pub fn qsa_block_sparse_forward(
    cfg: &QsaConfig,
    seq_len: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    block_scores: &[f32],
) -> Result<Vec<f32>, QsaError> {
    check_inputs(cfg, seq_len, q, k, v, gate)?;
    let bs = cfg.block_size;
    let n_blocks = seq_len.div_ceil(bs);
    ensure_len(block_scores.len(), seq_len * n_blocks)?;
    ensure_finite(block_scores)?;
    let (qr, kr) = rotated_qk(cfg, seq_len, q, k)?;
    let g = geom(cfg);
    let tensors = QsaTensors {
        q: &qr,
        k: &kr,
        v,
        gate,
    };
    let mut out = vec![0f32; seq_len * g.q_heads * g.head_dim];
    for t in 0..seq_len {
        // Only complete blocks compete for the budget; the incomplete tail (the block
        // holding `t` when `t + 1` is not a multiple of `bs`) is always kept.
        let complete = (t + 1) / bs;
        let row = &block_scores[t * n_blocks..t * n_blocks + complete];
        let mut keys = if complete == 0 {
            Vec::new()
        } else {
            tokens_of_blocks(&select_top_blocks(row, cfg.top_blocks)?, bs, t)
        };
        keys.extend(complete * bs..=t);
        attend_row(g, tensors, t, &keys, &mut out);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in `[-1, 1)` (64-bit LCG).
    fn det_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect()
    }

    fn cfg(nq: usize, nkv: usize, d: usize, factor: f32, bs: usize, top: usize) -> QsaConfig {
        QsaConfig {
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: d,
            partial_rotary_factor: factor,
            rope_theta: 1e7,
            block_size: bs,
            top_blocks: top,
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    #[test]
    fn partial_rope_leaves_unrotated_tail_bit_identical() {
        // Qwen4-like ratio: head_dim 16, factor 0.25 -> rotary_dim 4.
        let (seq, heads, d, rot) = (3usize, 2usize, 16usize, 4usize);
        let orig = det_vec(seq * heads * d, 7);
        let mut x = orig.clone();
        apply_partial_rope(&mut x, seq, heads, d, rot, 1e7, 2048).expect("rope");
        for t in 0..seq {
            for h in 0..heads {
                let at = (t * heads + h) * d;
                for i in rot..d {
                    assert_eq!(
                        x[at + i].to_bits(),
                        orig[at + i].to_bits(),
                        "tail dim {i} changed at t={t} h={h}"
                    );
                }
                let before: f64 = orig[at..at + rot]
                    .iter()
                    .map(|v| f64::from(*v).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let after: f64 = x[at..at + rot]
                    .iter()
                    .map(|v| f64::from(*v).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    (before - after).abs() < 1e-5,
                    "norm drift {before} vs {after}"
                );
            }
        }
        // The rotary part must actually rotate (not an identity no-op).
        let moved = (0..seq * heads)
            .any(|r| (0..rot).any(|i| (x[r * d + i] - orig[r * d + i]).abs() > 1e-6));
        assert!(moved, "rotary dims were not rotated at pos_offset 2048");
    }

    #[test]
    fn sparse_matches_dense_when_budget_covers_seq() {
        // seq 14 <= block_size * top_blocks = 16, so every causal block is kept.
        let c = cfg(4, 2, 8, 0.5, 4, 4);
        let seq = 14;
        let q = det_vec(seq * 4 * 8, 1);
        let k = det_vec(seq * 2 * 8, 2);
        let v = det_vec(seq * 2 * 8, 3);
        let gate = det_vec(seq * 4 * 8, 4);
        let scores = det_vec(seq * seq.div_ceil(4), 5);
        let dense = qsa_dense_forward(&c, seq, &q, &k, &v, &gate).expect("dense");
        let sparse = qsa_block_sparse_forward(&c, seq, &q, &k, &v, &gate, &scores).expect("sparse");
        let diff = max_abs_diff(&dense, &sparse);
        assert!(diff < 1e-5, "sparse vs dense max diff {diff}");
    }

    #[test]
    fn current_partial_block_is_kept_and_never_competes() {
        // Upstream (llama.cpp dee778bd0b): only complete blocks compete for the budget;
        // the incomplete tail is always kept. Here t = 5 sits in the partial block 1
        // (tokens 4..=5). Its score is high, but it must not evict complete block 0,
        // so the row must equal dense attention over tokens 0..=5.
        let c = cfg(2, 1, 4, 0.5, 4, 1);
        let seq: usize = 6;
        let n_blocks = seq.div_ceil(4);
        let mut scores = vec![0f32; seq * n_blocks];
        scores[5 * n_blocks] = 0.1;
        scores[5 * n_blocks + 1] = 0.9;
        let q = det_vec(seq * 2 * 4, 21);
        let k = det_vec(seq * 4, 22);
        let v = det_vec(seq * 4, 23);
        let gate = det_vec(seq * 2 * 4, 24);
        let dense = qsa_dense_forward(&c, seq, &q, &k, &v, &gate).expect("dense");
        let sparse = qsa_block_sparse_forward(&c, seq, &q, &k, &v, &gate, &scores).expect("sparse");
        let row = 5 * 2 * 4;
        let diff = max_abs_diff(&dense[row..row + 8], &sparse[row..row + 8]);
        assert!(
            diff < 1e-5,
            "partial current block competed: row 5 diff {diff}"
        );
    }

    #[test]
    fn non_tautological_sparse_evicts_blocks_beyond_budget() {
        // QWEN4-001 §7.1. block 4 (tokens 16..20) is evicted for every query that can see it.
        // Scores favour low block indices, so the top-4 for t >= 16 are blocks 0..=3.
        let c = cfg(2, 1, 4, 0.5, 4, 4);
        let seq = 40;
        let n_blocks = seq / 4;
        let mut scores = vec![0f32; seq * n_blocks];
        for t in 0..seq {
            for b in 0..n_blocks {
                scores[t * n_blocks + b] = -(b as f32);
            }
        }
        let row39 = &scores[39 * n_blocks..40 * n_blocks];
        assert_eq!(select_top_blocks(row39, 4).expect("top"), vec![0, 1, 2, 3]);

        let q = det_vec(seq * 2 * 4, 11);
        let mut k = det_vec(seq * 4, 12);
        let mut v = det_vec(seq * 4, 13);
        let gate = det_vec(seq * 2 * 4, 14);
        let sparse_before =
            qsa_block_sparse_forward(&c, seq, &q, &k, &v, &gate, &scores).expect("sparse");
        let dense_before = qsa_dense_forward(&c, seq, &q, &k, &v, &gate).expect("dense");

        for x in k[16 * 4..20 * 4]
            .iter_mut()
            .chain(v[16 * 4..20 * 4].iter_mut())
        {
            *x = 1e4;
        }
        let sparse_after =
            qsa_block_sparse_forward(&c, seq, &q, &k, &v, &gate, &scores).expect("sparse");
        let dense_after = qsa_dense_forward(&c, seq, &q, &k, &v, &gate).expect("dense");

        // Rows t < 19 are exempt: their incomplete current block (tokens 16..) is always kept,
        // so the mutation is visible there by design. Block 4 (16..=19) is complete at t = 19
        // ((19 + 1) / 4 = 5) and is evicted from that row on.
        let row = 2 * 4;
        assert_eq!(
            sparse_before[19 * row..],
            sparse_after[19 * row..],
            "evicted-block mutation changed sparse output"
        );
        let dense_delta = max_abs_diff(&dense_before, &dense_after);
        assert!(
            dense_delta > 1.0,
            "dense path did not see the mutation: {dense_delta}"
        );
    }

    #[test]
    fn needle_in_haystack_ten_depths_exact_recall() {
        // QWEN4-001 §4/§7.1. head_dim 4, factor 0.5: dims 0..2 rotate, dims 2..4 do not.
        // Keys/queries are zero except in the unrotated tail, so RoPE cannot move the needle.
        let c = cfg(1, 1, 4, 0.5, 4, 4);
        let seq = 80;
        let n_blocks = seq / 4;
        let depths = [3usize, 9, 17, 26, 33, 41, 52, 60, 68, 77];
        let needle_v = |i: usize| -> [f32; 4] {
            let n = (i + 1) as f32;
            [n, 0.5 * n, -n, 1.0]
        };
        let gate = vec![40f32; seq * 4]; // sigmoid(40) == 1.0 in f32

        for (i, &depth) in depths.iter().enumerate() {
            let mut q = vec![0f32; seq * 4];
            let mut k = vec![0f32; seq * 4];
            let mut v = vec![0f32; seq * 4];
            for t in 0..seq {
                q[t * 4 + 2] = 1.0;
            }
            k[depth * 4 + 2] = 50.0;
            v[depth * 4..depth * 4 + 4].copy_from_slice(&needle_v(i));

            let needle_block = depth / 4;
            let mut scores = vec![0f32; seq * n_blocks];
            for t in 0..seq {
                scores[t * n_blocks + needle_block] = 100.0;
            }

            let out =
                qsa_block_sparse_forward(&c, seq, &q, &k, &v, &gate, &scores).expect("sparse");
            let last = &scores[(seq - 1) * n_blocks..seq * n_blocks];
            let kept = select_top_blocks(last, 4).expect("top");
            assert_eq!(kept.len(), 4, "budget must keep 4 of {n_blocks} blocks");
            assert!(
                kept.contains(&needle_block),
                "needle block not kept at depth {depth}"
            );

            let got = &out[(seq - 1) * 4..seq * 4];
            let (best, dist) = (0..10)
                .map(|j| {
                    let w = needle_v(j);
                    let d: f32 = got.iter().zip(&w).map(|(a, b)| (a - b).powi(2)).sum();
                    (j, d)
                })
                .fold((usize::MAX, f32::INFINITY), |acc, (j, d)| {
                    if d < acc.1 {
                        (j, d)
                    } else {
                        acc
                    }
                });
            assert_eq!(best, i, "needle recall failed at depth {depth}");
            assert!(dist < 1e-3, "recall distance {dist} at depth {depth}");
        }
    }

    #[test]
    fn sigmoid_gate_zero_zeros_output_and_scales_linearly() {
        // sigmoid(0) is 0.5, not 0, so "zero" here means the gate is driven far negative
        // (sigmoid ~ 0). Linearity is checked against the sigmoid(0) = 0.5 baseline.
        let c = cfg(2, 1, 4, 0.5, 4, 8);
        let seq = 8;
        let q = det_vec(seq * 2 * 4, 21);
        let k = det_vec(seq * 4, 22);
        let v = det_vec(seq * 4, 23);
        let n = seq * 2 * 4;
        let scores = vec![0f32; seq * seq.div_ceil(4)];
        let base =
            qsa_block_sparse_forward(&c, seq, &q, &k, &v, &vec![0.0; n], &scores).expect("gate 0");
        let three_q = qsa_block_sparse_forward(&c, seq, &q, &k, &v, &vec![3f32.ln(); n], &scores)
            .expect("gate ln3");
        let closed = qsa_block_sparse_forward(&c, seq, &q, &k, &v, &vec![-100.0; n], &scores)
            .expect("gate -100");
        assert!(
            base.iter().any(|x| x.abs() > 1e-3),
            "baseline output is trivially zero"
        );
        for (a, b) in three_q.iter().zip(&base) {
            assert!((a - 1.5 * b).abs() < 1e-5, "not linear: {a} vs 1.5*{b}");
        }
        assert!(
            closed.iter().all(|x| x.abs() < 1e-30),
            "sigmoid(-100) did not close the gate"
        );
    }

    #[test]
    fn select_top_blocks_ties_resolve_to_lowest_index() {
        assert_eq!(
            select_top_blocks(&[1.0, 1.0, 1.0, 0.0], 2).expect("top"),
            vec![0, 1]
        );
        assert_eq!(
            select_top_blocks(&[0.0, 5.0, -1.0], 9).expect("top"),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn refuses_invalid_config() {
        assert!(matches!(
            cfg(6, 4, 8, 0.5, 4, 4).validate(),
            Err(QsaError::InvalidConfig(_))
        ));
        assert!(matches!(
            cfg(4, 2, 8, 0.0, 4, 4).validate(),
            Err(QsaError::InvalidConfig(_))
        ));
        assert!(matches!(
            cfg(4, 2, 8, 1.5, 4, 4).validate(),
            Err(QsaError::InvalidConfig(_))
        ));
        assert!(matches!(
            cfg(4, 2, 6, 0.25, 4, 4).validate(),
            Err(QsaError::InvalidConfig(_))
        ));
        assert!(matches!(
            cfg(4, 2, 8, 0.5, 0, 4).validate(),
            Err(QsaError::InvalidConfig(_))
        ));
        assert!(matches!(
            cfg(4, 2, 8, 0.5, 4, 0).validate(),
            Err(QsaError::InvalidConfig(_))
        ));
        assert!(matches!(
            apply_partial_rope(&mut [0.0; 6], 1, 1, 6, 1, 1e7, 0),
            Err(QsaError::InvalidConfig(_))
        ));
    }

    #[test]
    fn refuses_length_mismatch_and_non_finite_inputs() {
        let c = cfg(2, 1, 4, 0.5, 4, 4);
        let seq = 4;
        let q = det_vec(seq * 2 * 4, 31);
        let k = det_vec(seq * 4, 32);
        let v = det_vec(seq * 4, 33);
        let gate = det_vec(seq * 2 * 4, 34);
        let short = vec![0f32; 3];
        assert!(matches!(
            qsa_dense_forward(&c, seq, &short, &k, &v, &gate),
            Err(QsaError::LengthMismatch { .. })
        ));
        assert!(matches!(
            qsa_dense_forward(&c, seq, &q, &short, &v, &gate),
            Err(QsaError::LengthMismatch { .. })
        ));
        assert!(matches!(
            qsa_block_sparse_forward(&c, seq, &q, &k, &v, &gate, &[0.0; 3]),
            Err(QsaError::LengthMismatch { .. })
        ));
        let mut nan_q = q.clone();
        nan_q[0] = f32::NAN;
        assert_eq!(
            qsa_dense_forward(&c, seq, &nan_q, &k, &v, &gate),
            Err(QsaError::NonFiniteInput)
        );
        let mut inf_v = v.clone();
        inf_v[1] = f32::INFINITY;
        assert_eq!(
            qsa_dense_forward(&c, seq, &q, &k, &inf_v, &gate),
            Err(QsaError::NonFiniteInput)
        );
        assert_eq!(
            select_top_blocks(&[0.0, f32::NAN], 1),
            Err(QsaError::NonFiniteInput)
        );
        assert!(matches!(
            select_top_blocks(&[0.0], 0),
            Err(QsaError::InvalidConfig(_))
        ));
        assert!(matches!(
            apply_partial_rope(&mut [0.0; 7], 1, 1, 8, 4, 1e7, 0),
            Err(QsaError::LengthMismatch { .. })
        ));
    }
}
