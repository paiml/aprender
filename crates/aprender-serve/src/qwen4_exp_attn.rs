//! `qwen4_exp` attention-side ops (#7175, master #7169): the sparse-attention
//! lightning indexer, the indexed attention module with its sigmoid output
//! gate, and the hc multi-stream residual.
//!
//! Reference: transformers @ 36e937ae761dea806a5b9fbb382e880378ad5435,
//! `modeling_qwen4_exp.py` (`Qwen4ExpTextQSAIndexer`, `Qwen4ExpTextAttention`,
//! `Qwen4ExpTextGatedResidual`). Pure fp32 CPU functions on row-major slices
//! with explicit shapes; one sequence per call (batches are looped by the caller).
//! Decode (#7332): [`AttnCache`] + [`indexed_attention_step`] carry the KV and
//! indexer-key cache one token at a time. Not covered: bf16 islands.

use crate::gguf::forward_qwen35::apply_sigmoid_gate;
use crate::gguf::ops::{rms_norm_unit_offset, rms_norm_unit_offset_into, softmax};

/// Result of an op: shape violations are reported, never panicked on.
pub type OpResult<T> = Result<T, String>;

pub(crate) fn positive(name: &str, v: usize) -> OpResult<()> {
    if v > 0 {
        Ok(())
    } else {
        Err(format!("{name}: must be > 0"))
    }
}

pub(crate) fn ensure(name: &str, got: usize, want: usize) -> OpResult<()> {
    if got == want {
        Ok(())
    } else {
        Err(format!("{name}: length {got}, expected {want}"))
    }
}

/// Refuses NaN or infinity: a non-finite value would otherwise sort first in `top_k`.
pub(crate) fn ensure_finite(name: &str, xs: &[f32]) -> OpResult<()> {
    match xs.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(i) => Err(format!("{name}: non-finite value at index {i}")),
    }
}

/// `y[r] = sum_c w[r*cols + c] * x[c]` (torch Linear, weight `[out, in]`, no bias).
pub(crate) fn linear(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    w.chunks_exact(cols)
        .take(rows)
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

pub(crate) fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}

/// Grouped `(1 + w)` RMSNorm: `x` is split in groups of `weight.len() / n_groups`
/// ... here simply: each `group`-sized chunk of `x` is normalised with the
/// matching slice of `weight` (`weight.len() == x.len()`).
fn grouped_rms_norm(x: &[f32], weight: &[f32], group: usize, eps: f32) -> Vec<f32> {
    if group == 0 {
        return Vec::new();
    }
    let n = x.len().min(weight.len());
    let mut out = vec![0.0; n - (n % group)];
    for ((xg, wg), dst) in x
        .chunks_exact(group)
        .zip(weight.chunks_exact(group))
        .zip(out.chunks_exact_mut(group))
    {
        contract_pre_rmsnorm!(xg);
        rms_norm_unit_offset_into(xg, wg, eps, dst);
    }
    out
}

/// Partial rotate-half RoPE on every head of one token with given cos/sin
/// (`rotary_dim = cos.len()`; dims past it pass through).
pub(crate) fn rope_token(x: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = cos.len() / 2;
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * cos[i] - b * sin[i];
            head[i + half] = b * cos[i + half] + a * sin[i + half];
        }
    }
}

/// Checks every cheap shape precondition of the indexer and returns the sequence length.
fn validate_indexer(
    p: &IndexerParams,
    s: &IndexerShape,
    hidden: &[f32],
    cos: &[f32],
    sin: &[f32],
    visible: &[bool],
) -> OpResult<usize> {
    for (n, v) in [
        ("hidden", s.hidden),
        ("n_heads", s.n_heads),
        ("head_dim", s.head_dim),
        ("ratio", s.ratio),
    ] {
        positive(n, v)?;
    }
    ensure("hidden", hidden.len() % s.hidden, 0)?;
    ensure_finite("hidden", hidden)?;
    let seq = hidden.len() / s.hidden;
    positive("seq", seq)?;
    ensure("visible", visible.len(), seq * seq)?;
    ensure("cos", cos.len() % seq, 0)?;
    ensure("sin", sin.len(), cos.len())?;
    // cos/sin are never scored: with ratio >= 2 a NaN here would be cached or attended over
    // unchecked. Every public entry (indexer_select, indexed_attention, indexed_attention_step)
    // goes through this function, so this is the single choke point.
    ensure_finite("cos", cos)?;
    ensure_finite("sin", sin)?;
    let rot = cos.len() / seq;
    positive("rotary_dim", rot)?;
    ensure("rotary_dim parity", rot % 2, 0)?;
    ensure("rotary_dim <= head_dim", usize::from(rot <= s.head_dim), 1)?;
    let qk = (s.n_heads + 1) * s.head_dim * s.hidden;
    ensure("qk_proj", p.qk_proj.len(), qk)?;
    ensure("q_layernorm", p.q_norm.len(), s.head_dim)?;
    ensure("k_layernorm", p.k_norm.len(), s.head_dim)?;
    Ok(seq)
}

/// Indexer weights (`Qwen4ExpTextQSAIndexer`).
pub struct IndexerParams<'a> {
    /// `index_qk_proj.weight` `[(n_heads + 1) * head_dim, hidden]`.
    pub qk_proj: &'a [f32],
    /// `q_layernorm.weight` `[head_dim]` (offset from 1).
    pub q_norm: &'a [f32],
    /// `k_layernorm.weight` `[head_dim]` (offset from 1).
    pub k_norm: &'a [f32],
}

/// Indexer hyperparameters.
#[derive(Clone, Copy)]
pub struct IndexerShape {
    /// Model hidden size.
    pub hidden: usize,
    /// Indexer query heads (`indexer_n_heads`); there is exactly one key head.
    pub n_heads: usize,
    /// `indexer_head_dim`.
    pub head_dim: usize,
    /// `indexer_budget` (tokens).
    pub budget: usize,
    /// `indexer_compress_ratio` (tokens per block).
    pub ratio: usize,
    /// RMSNorm epsilon.
    pub eps: f32,
}

/// Rotated, normed indexer queries `[seq, n_heads * head_dim]` and raw keys `[seq, head_dim]`.
fn indexer_qk(
    p: &IndexerParams,
    s: &IndexerShape,
    hidden: &[f32],
    cos: &[f32],
    sin: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let (dh, rot) = (s.head_dim, cos.len() / (hidden.len() / s.hidden));
    let qd = s.n_heads * dh;
    let (mut qs, mut ks) = (Vec::new(), Vec::new());
    for (t, h) in hidden.chunks_exact(s.hidden).enumerate() {
        let qk = linear(p.qk_proj, qd + dh, s.hidden, h);
        let mut q: Vec<f32> = qk[..qd]
            .chunks_exact(dh)
            .flat_map(|hd| rms_norm_unit_offset(hd, p.q_norm, s.eps))
            .collect();
        rope_token(
            &mut q,
            dh,
            &cos[t * rot..(t + 1) * rot],
            &sin[t * rot..(t + 1) * rot],
        );
        qs.extend(q);
        ks.extend_from_slice(&qk[qd..]);
    }
    (qs, ks)
}

/// Block scores of one query against the pooled blocks of its visible tokens.
fn block_scores(
    p: &IndexerParams,
    s: &IndexerShape,
    q: &[f32],
    keys: &[f32],
    blocks: &[usize],
    cs: (&[f32], &[f32]),
) -> Vec<f32> {
    let (dh, rot) = (s.head_dim, cs.0.len() / (keys.len() / s.head_dim));
    let nb = blocks.len() / s.ratio;
    if nb == 0 {
        return Vec::new();
    }
    let (ratio_f, sqrt_dh) = (s.ratio as f32, (dh as f32).sqrt());
    let (mut pooled, mut normed) = (vec![0f32; dh], vec![0f32; dh]);
    let mut scores = Vec::with_capacity(nb);
    for blk in blocks.chunks_exact(s.ratio) {
        pooled.fill(0.0);
        for &tok in blk {
            for (a, b) in pooled.iter_mut().zip(&keys[tok * dh..(tok + 1) * dh]) {
                *a += *b;
            }
        }
        for v in &mut pooled {
            *v /= ratio_f;
        }
        rms_norm_unit_offset_into(&pooled, p.k_norm, s.eps, &mut normed);
        let g = blk[0];
        rope_token(
            &mut normed,
            dh,
            &cs.0[g * rot..(g + 1) * rot],
            &cs.1[g * rot..(g + 1) * rot],
        );
        let dot: f32 = q
            .chunks_exact(dh)
            .map(|qh| {
                let d = crate::qwen4_hc_attn_wasm::dot_f32_fast(qh, &normed);
                if d > 0.0 || d.is_nan() {
                    d
                } else {
                    0.0
                }
            })
            .sum();
        scores.push(dot / sqrt_dh);
    }
    scores
}

/// Indices of the `k` largest scores. Ties resolve to the lower block index
/// (stable); torch.topk documents no tie order, so a tie is ambiguous vs the reference.
fn top_k(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// Selected-token row for one query.
pub(crate) fn select_row(
    p: &IndexerParams,
    s: &IndexerShape,
    q: &[f32],
    keys: &[f32],
    visible: &[bool],
    cs: (&[f32], &[f32]),
) -> OpResult<Vec<bool>> {
    let vis: Vec<usize> = (0..visible.len()).filter(|&i| visible[i]).collect();
    let nb = vis.len() / s.ratio;
    let (full, tail) = vis.split_at(nb * s.ratio);
    let scores = block_scores(p, s, q, keys, full, cs);
    ensure_finite("pooled block scores", &scores)?;
    let mut row = vec![false; visible.len()];
    for b in top_k(&scores, (s.budget / s.ratio).min(nb)) {
        full[b * s.ratio..(b + 1) * s.ratio]
            .iter()
            .for_each(|&t| row[t] = true);
    }
    for &t in tail {
        row[t] = true;
    }
    Ok(row)
}

/// Lightning indexer for one sequence of `seq` tokens (queries == keys).
///
/// `hidden` `[seq, hidden]`, `cos`/`sin` `[seq, rotary_dim]`, `visible` `[seq, seq]`
/// (row = query). Returns the selected-token mask `[seq, seq]`.
pub fn indexer_select(
    p: &IndexerParams,
    s: &IndexerShape,
    hidden: &[f32],
    cos: &[f32],
    sin: &[f32],
    visible: &[bool],
) -> OpResult<Vec<bool>> {
    let seq = validate_indexer(p, s, hidden, cos, sin, visible)?;
    let (q, k) = indexer_qk(p, s, hidden, cos, sin);
    let qd = s.n_heads * s.head_dim;
    let mut mask = Vec::with_capacity(seq * seq);
    for t in 0..seq {
        mask.extend(select_row(
            p,
            s,
            &q[t * qd..(t + 1) * qd],
            &k,
            &visible[t * seq..(t + 1) * seq],
            (cos, sin),
        )?);
    }
    Ok(mask)
}

/// Weights of `Qwen4ExpTextAttention`.
pub struct AttentionParams<'a> {
    /// `q_proj.weight` `[n_heads * head_dim * 2, hidden]` (per head: query then gate).
    pub q_proj: &'a [f32],
    /// `k_proj.weight` `[n_kv * head_dim, hidden]`.
    pub k_proj: &'a [f32],
    /// `v_proj.weight` `[n_kv * head_dim, hidden]`.
    pub v_proj: &'a [f32],
    /// `o_proj.weight` `[hidden, n_heads * head_dim]`.
    pub o_proj: &'a [f32],
    /// `q_norm.weight` `[head_dim]`.
    pub q_norm: &'a [f32],
    /// `k_norm.weight` `[head_dim]`.
    pub k_norm: &'a [f32],
    /// The layer's indexer.
    pub indexer: IndexerParams<'a>,
}

/// Attention hyperparameters.
#[derive(Clone, Copy)]
pub struct AttentionShape {
    /// Attention query heads.
    pub n_heads: usize,
    /// KV heads (GQA).
    pub n_kv: usize,
    /// Per-head dim.
    pub head_dim: usize,
    /// Indexer settings (also carries `hidden` and `eps`).
    pub indexer: IndexerShape,
}

/// Checks the attention weights against the shape (the indexer is checked separately).
fn validate_attention(p: &AttentionParams, a: &AttentionShape) -> OpResult<()> {
    positive("n_heads", a.n_heads)?;
    positive("n_kv", a.n_kv)?;
    positive("head_dim", a.head_dim)?;
    ensure("gqa", a.n_heads % a.n_kv, 0)?;
    let (h, d) = (a.indexer.hidden, a.head_dim);
    ensure("q_proj", p.q_proj.len(), a.n_heads * d * 2 * h)?;
    ensure("k_proj", p.k_proj.len(), a.n_kv * d * h)?;
    ensure("v_proj", p.v_proj.len(), a.n_kv * d * h)?;
    ensure("o_proj", p.o_proj.len(), h * a.n_heads * d)?;
    ensure("q_norm", p.q_norm.len(), d)?;
    ensure("k_norm", p.k_norm.len(), d)
}

/// Per-token projections: queries, sigmoid-gate pre-activations, keys, values.
struct Projected {
    q: Vec<f32>,
    gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn project_qkv(
    p: &AttentionParams,
    a: &AttentionShape,
    hidden: &[f32],
    cos: &[f32],
    sin: &[f32],
) -> Projected {
    let (d, h) = (a.head_dim, a.indexer.hidden);
    let seq = hidden.len() / h;
    let rot = cos.len() / seq;
    let mut out = Projected {
        q: vec![],
        gate: vec![],
        k: vec![],
        v: vec![],
    };
    for (t, x) in hidden.chunks_exact(h).enumerate() {
        let qg = linear(p.q_proj, a.n_heads * d * 2, h, x);
        let mut q = Vec::new();
        for head in qg.chunks_exact(2 * d) {
            q.extend(rms_norm_unit_offset(&head[..d], p.q_norm, a.indexer.eps));
            out.gate.extend_from_slice(&head[d..]);
        }
        let kp = linear(p.k_proj, a.n_kv * d, h, x);
        let mut k: Vec<f32> = kp
            .chunks_exact(d)
            .flat_map(|c| rms_norm_unit_offset(c, p.k_norm, a.indexer.eps))
            .collect();
        let (c, s) = (&cos[t * rot..(t + 1) * rot], &sin[t * rot..(t + 1) * rot]);
        rope_token(&mut q, d, c, s);
        rope_token(&mut k, d, c, s);
        out.q.extend(q);
        out.k.extend(k);
        out.v.extend(linear(p.v_proj, a.n_kv * d, h, x));
    }
    out
}

/// Softmax attention (GQA) of all query heads for one token over the allowed keys,
/// reusing the allowed-key index list and softmax scratch across all heads.
/// `q_tok` is `[n_heads * head_dim]`; `k`/`v` are `[tokens, n_kv * head_dim]`.
pub(crate) fn attend_heads(
    a: &AttentionShape,
    q_tok: &[f32],
    kv_rows: (&[f32], &[f32]),
    allowed: &[bool],
) -> Vec<f32> {
    let (d, nk, group) = (a.head_dim, a.n_kv * a.head_dim, a.n_heads / a.n_kv);
    let mut out = vec![0f32; a.n_heads * d];
    let keys: Vec<usize> = (0..allowed.len()).filter(|&i| allowed[i]).collect();
    if keys.is_empty() {
        // A query that sees no key (e.g. a left-pad row): zeros, like torch>=2.5 sdpa safe softmax.
        // Eager attention would instead average V over all keys (uniform softmax of equal minima).
        return out;
    }
    let (k, v) = kv_rows;
    let scale = (d as f32).powf(-0.5);
    let mut w = vec![0f32; keys.len()];
    for head in 0..a.n_heads {
        let kv = head / group;
        let q = &q_tok[head * d..(head + 1) * d];
        for (slot, &j) in w.iter_mut().zip(&keys) {
            *slot = crate::qwen4_hc_attn_wasm::dot_f32_fast(
                q,
                &k[j * nk + kv * d..j * nk + (kv + 1) * d],
            ) * scale;
        }
        softmax(&mut w);
        let dst = &mut out[head * d..(head + 1) * d];
        for (&j, &wj) in keys.iter().zip(&w) {
            crate::qwen4_hc_attn_wasm::axpy_f32_fast(
                dst,
                &v[j * nk + kv * d..j * nk + (kv + 1) * d],
                wj,
            );
        }
    }
    out
}

/// `Qwen4ExpTextAttention.forward` for one sequence: indexer mask AND `visible`,
/// gated q_proj, per-head q/k norm, partial RoPE, GQA softmax, `* sigmoid(gate)`, `o_proj`.
///
/// `hidden` `[seq, hidden]`, `cos`/`sin` `[seq, rotary_dim]`, `visible` `[seq, seq]`.
/// Returns `[seq, hidden]`.
pub fn indexed_attention(
    p: &AttentionParams,
    a: &AttentionShape,
    hidden: &[f32],
    cos: &[f32],
    sin: &[f32],
    visible: &[bool],
) -> OpResult<Vec<f32>> {
    let h = a.indexer.hidden;
    validate_attention(p, a)?;
    let seq = validate_indexer(&p.indexer, &a.indexer, hidden, cos, sin, visible)?;
    ensure("rotary_dim", usize::from(cos.len() / seq <= a.head_dim), 1)?;
    let sel = indexer_select(&p.indexer, &a.indexer, hidden, cos, sin, visible)?;
    let pr = project_qkv(p, a, hidden, cos, sin);
    let nq = a.n_heads * a.head_dim;
    let mut out = Vec::with_capacity(seq * h);
    for t in 0..seq {
        let allowed: Vec<bool> = (0..seq)
            .map(|j| sel[t * seq + j] && visible[t * seq + j])
            .collect();
        let mut o = attend_heads(a, &pr.q[t * nq..(t + 1) * nq], (&pr.k, &pr.v), &allowed);
        apply_sigmoid_gate(&mut o, &pr.gate[t * nq..(t + 1) * nq]);
        out.extend(linear(p.o_proj, h, nq, &o));
    }
    Ok(out)
}

/// Decode-time cache of one `indexed_attention` layer for one sequence (#7332):
/// post-RoPE keys and values, raw indexer keys, and the cos/sin of every cached
/// position (the indexer re-pools blocks from the whole history each step and
/// ropes a block at its first token's position).
#[derive(Debug, Clone, Default)]
pub struct AttnCache {
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) index_k: Vec<f32>,
    pub(crate) cos: Vec<f32>,
    pub(crate) sin: Vec<f32>,
}

impl AttnCache {
    /// Empty cache (position 0).
    pub fn new() -> Self {
        Self::default()
    }

    /// Cached tokens for a layer whose indexer head dim is `index_head_dim`.
    pub fn len(&self, index_head_dim: usize) -> usize {
        self.index_k.len() / index_head_dim.max(1)
    }

    pub(crate) fn slices(&self) -> [&[f32]; 5] {
        [&self.k, &self.v, &self.index_k, &self.cos, &self.sin]
    }

    pub(crate) fn push_kv(&mut self, k: &[f32], v: &[f32]) {
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
    }

    /// Cuts the buffers, in the order of [`Self::slices`], back to `lens` floats.
    pub(crate) fn truncate(&mut self, lens: &[usize; 5]) {
        self.k.truncate(lens[0]);
        self.v.truncate(lens[1]);
        self.index_k.truncate(lens[2]);
        self.cos.truncate(lens[3]);
        self.sin.truncate(lens[4]);
    }

    /// Zeroes and clears all cached KV, indexer-key, and rotary buffers.
    pub fn reset(&mut self) {
        for b in [
            &mut self.k,
            &mut self.v,
            &mut self.index_k,
            &mut self.cos,
            &mut self.sin,
        ] {
            b.fill(0.0);
            b.clear();
        }
    }
}

/// One decode step of `Qwen4ExpTextAttention`: appends the token to `cache` and
/// attends over the cached history.
///
/// `hidden` `[hidden]`, `cos`/`sin` `[rotary_dim]` at this position, `visible`
/// `[pos + 1]` (this query's mask row over the cached tokens plus itself).
/// Returns `[hidden]`; equal to row `pos` of [`indexed_attention`] on the prefix.
pub fn indexed_attention_step(
    p: &AttentionParams,
    a: &AttentionShape,
    cache: &mut AttnCache,
    hidden: &[f32],
    cos: &[f32],
    sin: &[f32],
    visible: &[bool],
) -> OpResult<Vec<f32>> {
    validate_attention(p, a)?;
    validate_indexer(&p.indexer, &a.indexer, hidden, cos, sin, &[true])?;
    ensure("rotary_dim", usize::from(cos.len() <= a.head_dim), 1)?;
    let pos = cache.len(a.indexer.head_dim);
    ensure("visible", visible.len(), pos + 1)?;
    // A cache built under another shape must be refused here, never indexed out of
    // bounds in `attend_head` (module doc: shape violations are reported; PR #7356
    // lane-1 finding 6).
    ensure(
        "cache index_k",
        cache.index_k.len(),
        pos * a.indexer.head_dim,
    )?;
    ensure("cache sin", cache.sin.len(), cache.cos.len())?;
    ensure(
        "cache cos (cached rotary_dim)",
        cache.cos.len(),
        cos.len() * pos,
    )?;
    let kv = pos * a.n_kv * a.head_dim;
    ensure("cache k", cache.k.len(), kv)?;
    ensure("cache v", cache.v.len(), kv)?;
    let (q_idx, k_idx) = indexer_qk(&p.indexer, &a.indexer, hidden, cos, sin);
    let pr = project_qkv(p, a, hidden, cos, sin);
    let (n_idx, n_rot, n_kv) = (cache.index_k.len(), cache.cos.len(), cache.k.len());
    cache.index_k.extend(k_idx);
    cache.cos.extend_from_slice(cos);
    cache.sin.extend_from_slice(sin);
    cache.k.extend_from_slice(&pr.k);
    cache.v.extend_from_slice(&pr.v);
    let sel = match select_row(
        &p.indexer,
        &a.indexer,
        &q_idx,
        &cache.index_k,
        visible,
        (&cache.cos, &cache.sin),
    ) {
        Ok(sel) => sel,
        Err(e) => {
            // Refused (non-finite pooled score): leave the cache as it was before this call.
            cache.index_k.truncate(n_idx);
            cache.cos.truncate(n_rot);
            cache.sin.truncate(n_rot);
            cache.k.truncate(n_kv);
            cache.v.truncate(n_kv);
            return Err(e);
        },
    };
    let allowed: Vec<bool> = sel.iter().zip(visible).map(|(s, v)| *s && *v).collect();
    let mut o = attend_heads(a, &pr.q, (&cache.k, &cache.v), &allowed);
    apply_sigmoid_gate(&mut o, &pr.gate);
    Ok(linear(
        p.o_proj,
        a.indexer.hidden,
        a.n_heads * a.head_dim,
        &o,
    ))
}

/// `Qwen4ExpTextGatedResidual` weights.
pub struct HcParams<'a> {
    /// `hc_norm.weight` `[count * hidden]`.
    pub norm: &'a [f32],
    /// `input_mix_weight_down.weight` `[lowrank, count * hidden]`.
    pub down: &'a [f32],
    /// `input_mix_weight_up.weight` `[count * hidden, lowrank]`.
    pub up: &'a [f32],
    /// `block_inject_weight.weight` `[count, count * hidden]`; `None` for the final mixer.
    pub inject: Option<&'a [f32]>,
}

/// hc hyperparameters.
#[derive(Clone, Copy)]
pub struct HcShape {
    /// Model hidden size.
    pub hidden: usize,
    /// `hc_count` (streams).
    pub count: usize,
    /// `hc_lowrank`.
    pub lowrank: usize,
    /// RMSNorm epsilon.
    pub eps: f32,
}

/// Output of the gated residual.
pub struct HcOut {
    /// `[tokens, hidden]`: stream mix that feeds the sublayer.
    pub mixed: Vec<f32>,
    /// `[tokens, count]` injection weights (empty for the final mixer).
    pub inject: Vec<f32>,
}

/// Gated residual over `tokens` rows of `[count * hidden]` streams. The raw
/// streams (the reference's second return value) are `x` itself.
pub fn hc_gated_residual(p: &HcParams, s: &HcShape, x: &[f32]) -> OpResult<HcOut> {
    let ch = s.count * s.hidden;
    ensure("x", x.len() % ch, 0)?;
    ensure("norm", p.norm.len(), ch)?;
    ensure("down", p.down.len(), s.lowrank * ch)?;
    ensure("up", p.up.len(), ch * s.lowrank)?;
    let mut out = HcOut {
        mixed: vec![],
        inject: vec![],
    };
    for row in x.chunks_exact(ch) {
        let xn = grouped_rms_norm(row, p.norm, s.hidden, s.eps);
        let low: Vec<f32> = linear(p.down, s.lowrank, ch, &xn)
            .iter()
            .map(|v| silu(v / s.count as f32))
            .collect();
        let mix: Vec<f32> = linear(p.up, ch, s.lowrank, &low)
            .into_iter()
            .map(sigmoid)
            .collect();
        let mut m = vec![0f32; s.hidden];
        for (mg, xg) in mix.chunks_exact(s.hidden).zip(xn.chunks_exact(s.hidden)) {
            for (o, (a, b)) in m.iter_mut().zip(mg.iter().zip(xg)) {
                *o += a * b / s.count as f32;
            }
        }
        out.mixed.extend(m);
        if let Some(w) = p.inject {
            ensure("inject", w.len(), s.count * ch)?;
            out.inject.extend(
                linear(w, s.count, ch, &xn)
                    .iter()
                    .map(|v| 2.0 * sigmoid(v / s.count as f32)),
            );
        }
    }
    Ok(out)
}

/// Decoder-layer residual update: `x_raw + flatten(block_out[..., None, :] * inject[..., :, None])`.
/// `x` `[tokens, count*hidden]`, `block_out` `[tokens, hidden]`, `inject` `[tokens, count]`.
pub fn hc_combine(s: &HcShape, x: &[f32], block_out: &[f32], inject: &[f32]) -> OpResult<Vec<f32>> {
    let h = s.hidden;
    let tokens = block_out.len() / h;
    ensure("x", x.len(), tokens * s.count * h)?;
    ensure("inject", inject.len(), tokens * s.count)?;
    let mut out = x.to_vec();
    for t in 0..tokens {
        let br = &block_out[t * h..(t + 1) * h];
        for c in 0..s.count {
            let base = (t * s.count + c) * h;
            crate::qwen4_hc_attn_wasm::axpy_f32_fast(
                &mut out[base..base + h],
                br,
                inject[t * s.count + c],
            );
        }
    }
    Ok(out)
}

/// Final mixer (`use_combine=False`): collapses streams to `[tokens, hidden]`.
pub fn hc_final_mixer(p: &HcParams, s: &HcShape, x: &[f32]) -> OpResult<Vec<f32>> {
    hc_gated_residual(p, s, x).map(|o| o.mixed)
}

/// Stream init: `hidden.repeat(1, 1, count)` over `[tokens, hidden]` rows.
pub fn hc_stream_init(s: &HcShape, embeds: &[f32]) -> Vec<f32> {
    if s.hidden == 0 || s.count == 0 {
        return Vec::new();
    }
    let tokens = embeds.len() / s.hidden;
    let mut out = Vec::with_capacity(tokens * s.hidden * s.count);
    for r in embeds.chunks_exact(s.hidden) {
        for _ in 0..s.count {
            out.extend_from_slice(r);
        }
    }
    out
}

#[cfg(test)]
mod step_cache_tests {
    use super::*;

    /// Owned weights for one attention shape (values are irrelevant to the shape checks).
    struct W(Vec<Vec<f32>>);

    fn weights(a: &AttentionShape) -> W {
        let (h, d, i) = (a.indexer.hidden, a.head_dim, &a.indexer);
        W(vec![
            vec![0.01; a.n_heads * d * 2 * h],
            vec![0.01; a.n_kv * d * h],
            vec![0.01; a.n_kv * d * h],
            vec![0.01; h * a.n_heads * d],
            vec![1.0; d],
            vec![1.0; d],
            vec![0.01; (i.n_heads + 1) * i.head_dim * i.hidden],
            vec![1.0; i.head_dim],
            vec![1.0; i.head_dim],
        ])
    }

    fn params(w: &W) -> AttentionParams<'_> {
        let v = &w.0;
        AttentionParams {
            q_proj: &v[0],
            k_proj: &v[1],
            v_proj: &v[2],
            o_proj: &v[3],
            q_norm: &v[4],
            k_norm: &v[5],
            indexer: IndexerParams {
                qk_proj: &v[6],
                q_norm: &v[7],
                k_norm: &v[8],
            },
        }
    }

    fn shape(n_kv: usize, head_dim: usize) -> AttentionShape {
        AttentionShape {
            n_heads: 2,
            n_kv,
            head_dim,
            indexer: IndexerShape {
                hidden: 8,
                n_heads: 1,
                head_dim: 4,
                budget: 4,
                ratio: 1,
                eps: 1e-6,
            },
        }
    }

    #[test]
    fn qwen4_exp_attn_step_refuses_a_cache_built_under_another_shape() {
        // The lane-1 repro: one step at (n_kv 1, head_dim 4), then (n_kv 2, head_dim 8) with
        // the same rotary_dim and indexer head_dim. It used to panic in attend_head.
        let (hidden, cos, sin) = (vec![0.1_f32; 8], vec![1.0_f32; 2], vec![0.0_f32; 2]);
        let mut cache = AttnCache::new();
        let (a1, a2) = (shape(1, 4), shape(2, 8));
        let (w1, w2) = (weights(&a1), weights(&a2));
        indexed_attention_step(&params(&w1), &a1, &mut cache, &hidden, &cos, &sin, &[true])
            .expect("first step");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            indexed_attention_step(
                &params(&w2),
                &a2,
                &mut cache,
                &hidden,
                &cos,
                &sin,
                &[true; 2],
            )
        }));
        let err = r
            .expect("must not panic")
            .expect_err("mismatched cache must be refused");
        assert!(err.contains("cache k"), "{err}");
    }

    #[test]
    fn qwen4_exp_attn_step_refuses_a_cache_with_unequal_sin_and_cos() {
        let (hidden, cos, sin) = (vec![0.1_f32; 8], vec![1.0_f32; 2], vec![0.0_f32; 2]);
        let a = shape(1, 4);
        let w = weights(&a);
        let mut cache = AttnCache::new();
        indexed_attention_step(&params(&w), &a, &mut cache, &hidden, &cos, &sin, &[true])
            .expect("first step");
        cache.sin.pop();
        let err =
            indexed_attention_step(&params(&w), &a, &mut cache, &hidden, &cos, &sin, &[true; 2])
                .expect_err("sin/cos mismatch must be refused");
        assert!(err.contains("cache sin"), "{err}");
    }

    #[test]
    fn qwen4_exp_attn_step_refuses_non_finite_hidden() {
        let (hidden, cos, sin) = (vec![f32::NAN; 8], vec![1.0_f32; 2], vec![0.0_f32; 2]);
        let a = shape(1, 4);
        let w = weights(&a);
        let mut cache = AttnCache::new();
        let before = format!("{cache:?}");
        let err = indexed_attention_step(&params(&w), &a, &mut cache, &hidden, &cos, &sin, &[true])
            .expect_err("NaN input must be refused, not attended over");
        assert!(err.contains("non-finite"), "{err}");
        assert_eq!(format!("{cache:?}"), before, "cache mutated on refusal");
    }

    #[test]
    fn qwen4_exp_attn_step_refuses_non_finite_rotary_before_caching_at_ratio_two() {
        // With ratio 2 the current token sits in the never-scored tail, so a NaN rotary
        // value used to be cached and attended over. Each case must refuse with the cache
        // byte-identical to before the call.
        let hidden = vec![0.1_f32; 8];
        let mut a = shape(1, 4);
        a.indexer.ratio = 2;
        let w = weights(&a);
        let cases = [
            ("cos", vec![f32::NAN; 2], vec![0.0_f32; 2]),
            ("sin", vec![1.0_f32; 2], vec![f32::NAN; 2]),
        ];
        for (name, cos, sin) in cases {
            let mut cache = AttnCache::new();
            let before = format!("{cache:?}");
            let err =
                indexed_attention_step(&params(&w), &a, &mut cache, &hidden, &cos, &sin, &[true])
                    .expect_err("non-finite rotary input must be refused");
            assert!(err.contains("non-finite"), "{name}: {err}");
            assert_eq!(
                format!("{cache:?}"),
                before,
                "{name}: cache mutated on refusal"
            );
        }
    }

    #[test]
    fn qwen4_exp_attn_step_refuses_non_finite_hidden_at_ratio_two_leaving_cache_unchanged() {
        let (hidden, cos, sin) = (vec![f32::NAN; 8], vec![1.0_f32; 2], vec![0.0_f32; 2]);
        let mut a = shape(1, 4);
        a.indexer.ratio = 2;
        let w = weights(&a);
        let mut cache = AttnCache::new();
        let before = format!("{cache:?}");
        let err = indexed_attention_step(&params(&w), &a, &mut cache, &hidden, &cos, &sin, &[true])
            .expect_err("NaN hidden must be refused at ratio 2");
        assert!(err.contains("non-finite"), "{err}");
        assert_eq!(format!("{cache:?}"), before, "cache mutated on refusal");
    }

    #[test]
    fn qwen4_exp_attn_indexed_attention_refuses_non_finite_cos_at_ratio_two() {
        // Public batch entry: validate_indexer must finite-check cos, not only the step path.
        let (hidden, cos, sin) = (vec![0.1_f32; 8], vec![f32::NAN; 2], vec![0.0_f32; 2]);
        let mut a = shape(1, 4);
        a.indexer.ratio = 2;
        let w = weights(&a);
        let err = indexed_attention(&params(&w), &a, &hidden, &cos, &sin, &[true])
            .expect_err("NaN cos must be refused by indexed_attention at ratio 2");
        assert!(err.contains("cos"), "{err}");
        assert!(err.contains("non-finite"), "{err}");
        let p = params(&w);
        let err = indexer_select(&p.indexer, &a.indexer, &hidden, &cos, &sin, &[true])
            .expect_err("NaN cos must be refused by indexer_select at ratio 2");
        assert!(err.contains("non-finite"), "{err}");
    }

    #[test]
    fn block_scores_reuses_scratch_exact_literals_empty_and_refuses_nan() {
        let s = IndexerShape {
            hidden: 4,
            n_heads: 2,
            head_dim: 4,
            budget: 4,
            ratio: 2,
            eps: 1e-6,
        };
        let k_norm = [0.0f32, 1.0, 0.0, 0.0];
        let p = IndexerParams {
            qk_proj: &[],
            q_norm: &[],
            k_norm: &k_norm,
        };
        let q = [1.0f32, 2.0, 1.0, 0.0, 0.0, -1.0, 3.0, 0.0];
        let mut keys = vec![
            2.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0,
            0.0, -2.0, 0.0, 0.0, 0.0, -2.0, 0.0,
        ];
        let cos = [
            0.0f32, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        ];
        let sin = [
            1.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        assert!(block_scores(&p, &s, &q, &keys, &[], (&cos, &sin)).is_empty());
        let got = block_scores(&p, &s, &q, &keys, &[0, 1, 2, 3, 4, 5], (&cos, &sin));
        assert_eq!(got.len(), 3);
        assert!((got[0] - 1.999_999_8).abs() < 1e-6, "b0={}", got[0]);
        assert!((got[1] - 3.999_998).abs() < 1e-6, "b1={}", got[1]);
        assert_eq!(got[2], 0.0, "b2={}", got[2]);
        keys[8] = f32::NAN;
        let err = select_row(&p, &s, &q, &keys, &[true; 6], (&cos, &sin))
            .expect_err("NaN key in block 1 must fail select_row");
        assert!(
            err.contains("pooled block scores") && err.contains("non-finite"),
            "{err}"
        );
    }

    #[test]
    fn attend_heads_reuses_keys_and_scratch_gqa_and_empty_mask() {
        let mut a = shape(2, 4);
        (a.n_heads, a.n_kv, a.head_dim) = (4, 2, 4);
        let mut k = [0.0f32; 24];
        let mut v = [0.0f32; 24];
        (k[8], k[12], k[16], k[21]) = (99.0, 99.0, 1.0, 1.0);
        v[8..16].fill(999.0);
        (v[0], v[5], v[17], v[22]) = (10.0, 20.0, 10.0, -10.0);
        let mut q = [0.0f32; 16];
        (q[4], q[13]) = (2.0, 2.0);
        let got = attend_heads(&a, &q, (&k, &v), &[true, false, true]);
        assert_eq!(got.len(), 16);
        assert!((got[0] - 5.0).abs() < 1e-6 && (got[1] - 5.0).abs() < 1e-6);
        assert!((got[4] - 2.689_414_3).abs() < 1e-5 && (got[5] - 7.310_586).abs() < 1e-5);
        assert!((got[9] - 10.0).abs() < 1e-6 && (got[10] + 5.0).abs() < 1e-6);
        assert!((got[13] - 5.378_828_5).abs() < 1e-5 && (got[14] + 7.310_586).abs() < 1e-5);
        assert_eq!(attend_heads(&a, &q, (&k, &v), &[false; 3]), vec![0.0; 16]);
    }

    #[test]
    fn hc_combine_axpy_and_stream_init_match_exact_values_and_refuse_bad_shapes() {
        let s = HcShape {
            hidden: 5,
            count: 2,
            lowrank: 2,
            eps: 1e-6,
        };
        let x: Vec<f32> = (0..20).map(|i| i as f32 - 5.0).collect();
        let bo = [
            2.0, -4.0, 6.0, 0.0, -2.0, // t=0
            -1.0, 3.0, 0.0, 2.0, 4.0, // t=1
        ];
        let inj = [0.5f32, -2.0, 1.5, 0.0];
        let got = hc_combine(&s, &x, &bo, &inj).unwrap();
        let want = [
            -4.0, -6.0, 0.0, -2.0, -2.0, // t=0, c=0: x[0..5] + 0.5 * bo[0..5]
            -4.0, 9.0, -10.0, 3.0, 8.0, // t=0, c=1: x[5..10] - 2.0 * bo[0..5]
            3.5, 10.5, 7.0, 11.0, 15.0, // t=1, c=0: x[10..15] + 1.5 * bo[5..10]
            10.0, 11.0, 12.0, 13.0, 14.0, // t=1, c=1: x[15..20] + 0.0 * bo[5..10]
        ];
        assert_eq!(got, want);
        assert!(hc_combine(&s, &x[..19], &bo, &inj).is_err());
        assert!(hc_combine(&s, &x, &bo, &inj[..3]).is_err());

        let si = HcShape {
            hidden: 2,
            count: 3,
            ..s
        };
        assert_eq!(
            hc_stream_init(&si, &[1.0, -2.0, 3.0, 4.0, 99.0]),
            vec![1.0, -2.0, 1.0, -2.0, 1.0, -2.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0]
        );
        assert!(hc_stream_init(&HcShape { hidden: 0, ..si }, &[1.0, 2.0]).is_empty());
        assert!(hc_stream_init(&HcShape { count: 0, ..si }, &[1.0, 2.0]).is_empty());
    }

    #[test]
    fn grouped_rms_norm_into_reference_values_and_boundaries() {
        let (x, w, eps) = ([3.0f32, -4.0, 0.0, 2.0], [1.0f32, -0.5, 0.5, 2.0], 1e-6f32);
        let got = grouped_rms_norm(&x, &w, 2, eps);
        let (inv0, inv1) = (1.0 / (12.5 + eps).sqrt(), 1.0 / (2.0 + eps).sqrt());
        let want = [6.0 * inv0, -2.0 * inv0, 0.0, 6.0 * inv1];
        for (&g, &e) in got.iter().zip(&want) {
            assert!((g - e).abs() < 1e-6, "got={g} want={e}");
        }
        assert!(grouped_rms_norm(&x, &w, 0, eps).is_empty());
        assert_eq!(grouped_rms_norm(&[-3.0], &[1.0], 1, 0.0), vec![-2.0]);
        assert_eq!(
            grouped_rms_norm(
                &[3.0, -4.0, 0.0, 2.0, 9.0],
                &[1.0, -0.5, 0.5, 2.0, 9.0],
                2,
                eps
            ),
            got
        );
        assert_eq!(grouped_rms_norm(&x, &w[..2], 2, eps), got[..2]);
        assert_eq!(grouped_rms_norm(&x[..2], &w, 2, eps), got[..2]);
        assert_eq!(
            grouped_rms_norm(&[0.0, 0.0], &[1.0, 1.0], 2, eps),
            vec![0.0, 0.0]
        );
        let small = grouped_rms_norm(&[1e-3, 0.0], &[0.0, 0.0], 2, eps);
        assert!((small[0] - 1e-3 / (5e-7 + eps).sqrt()).abs() < 1e-6);
        for (group, count) in [(1usize, 3usize), (2, 2), (5, 3), (8, 2)] {
            let n = group * count;
            let xs: Vec<f32> = (0..n).map(|i| (i as f32 - 3.5) * 0.75).collect();
            let ws: Vec<f32> = (0..n).map(|i| (i as f32 % 5.0 - 2.0) * 0.25).collect();
            let reference: Vec<f32> = xs
                .chunks_exact(group)
                .zip(ws.chunks_exact(group))
                .flat_map(|(xg, wg)| rms_norm_unit_offset(xg, wg, eps))
                .collect();
            let actual = grouped_rms_norm(&xs, &ws, group, eps);
            let got_bits: Vec<u32> = actual.iter().map(|v| v.to_bits()).collect();
            let ref_bits: Vec<u32> = reference.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_bits, ref_bits, "group={group} count={count}");
        }
        let neg0 = grouped_rms_norm(&[-0.0, 1.0], &[1.0, 1.0], 2, eps);
        let neg0_ref = rms_norm_unit_offset(&[-0.0, 1.0], &[1.0, 1.0], eps);
        assert_eq!(neg0[0].to_bits(), neg0_ref[0].to_bits());
        assert_eq!(neg0[1].to_bits(), neg0_ref[1].to_bits());
        assert_eq!(
            grouped_rms_norm(&[1.0, 2.0, f32::NAN], &[0.0, 0.0, 0.0], 2, eps),
            grouped_rms_norm(&[1.0, 2.0], &[0.0, 0.0], 2, eps)
        );
    }

    #[test]
    #[should_panic(expected = "Contract rmsnorm: precondition violated")]
    fn grouped_rms_norm_enforces_contract_pre_rmsnorm_on_nan() {
        let _ = grouped_rms_norm(&[f32::NAN, 1.0], &[0.0, 0.0], 2, 1e-6);
    }

    #[test]
    #[should_panic(expected = "Contract rmsnorm: precondition violated")]
    fn grouped_rms_norm_enforces_contract_pre_rmsnorm_on_second_group_nan() {
        let _ = grouped_rms_norm(&[1.0, 2.0, f32::NAN, 3.0], &[0.0; 4], 2, 1e-6);
    }
}
