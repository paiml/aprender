//! QWEN4-001 P1 (#8079): one `qwen4exp` decoder layer, one token, pure fp32 CPU.
//!
//! Assembles the merged reference ops in the order of llama.cpp `qwen4exp.cpp`
//! @ 0a59041a37: hc mix, GDN or QSA, hc inject, hc mix, MoE, hc inject. There is
//! no other layer norm. Weights are row-major `f32` in **GGUF** form, which differs
//! from the HF form the ops were written for: norm weights already hold `1 + w`,
//! `hc_*_down_inject` stacks the down rows over the inject rows, and the indexer
//! q/k projections are separate. The GDN step is
//! [`delta_rule_recurrence_gqa`] (key head `v % num_k_heads`, as ggml), not
//! `qwen4_gdn_cpu`, whose grouped key-head order is the HF one.

use crate::gguf::forward_qwen35::{
    causal_conv1d, delta_rule_recurrence_gqa, l2_norm_per_head, silu, softplus,
};
use crate::qwen4_exp_attn::{
    ensure, ensure_finite, hc_combine, hc_gated_residual, indexed_attention_step, linear, positive,
    sigmoid, AttentionParams, AttentionShape, AttnCache, HcOut, HcParams, HcShape, IndexerParams,
    OpResult,
};
use crate::qwen4_exp_embed::{gated_rms_norm, GateAct};
use crate::qwen4_parity::{route_top_k, TieBreakOrder};

/// Gated DeltaNet dimensions.
#[derive(Clone, Copy)]
pub struct GdnDims {
    /// Key/query heads.
    pub num_k_heads: usize,
    /// Value heads, a multiple of `num_k_heads`.
    pub num_v_heads: usize,
    /// Key/query width per head.
    pub head_k_dim: usize,
    /// Value width per head.
    pub head_v_dim: usize,
    /// Causal conv taps, at least 2.
    pub conv_kernel: usize,
}

impl GdnDims {
    fn v_rows(&self) -> usize {
        self.num_v_heads * self.head_v_dim
    }
    fn qkv_rows(&self) -> usize {
        2 * self.num_k_heads * self.head_k_dim + self.v_rows()
    }
}

/// Shape of one layer. Hidden size and RMSNorm epsilon live in `attn.indexer`.
#[derive(Clone, Copy)]
pub struct LayerConfig {
    /// QSA and indexer shape.
    pub attn: AttentionShape,
    /// GDN shape.
    pub gdn: GdnDims,
    /// Hyper-connection streams.
    pub hc_count: usize,
    /// Hyper-connection low rank.
    pub hc_lowrank: usize,
    /// Rotated dims per head (partial RoPE).
    pub rope_dim: usize,
    /// RoPE base.
    pub rope_theta: f64,
    /// Experts.
    pub num_experts: usize,
    /// Experts routed per token.
    pub top_k: usize,
    /// Expert and shared-expert FFN width.
    pub expert_ffn: usize,
}

/// `hc_{attn,ffn}_*` tensors.
pub struct HcWeights<'a> {
    /// `norm` `[count * hidden]`.
    pub norm: &'a [f32],
    /// `down_inject` `[lowrank + count, count * hidden]`.
    pub down_inject: &'a [f32],
    /// `up` `[count * hidden, lowrank]`.
    pub up: &'a [f32],
}

/// GDN layer tensors (`attn_qkv_gate`, `ssm_*`).
pub struct GdnWeights<'a> {
    /// `attn_qkv_gate` `[q + k + v + gate rows, hidden]`.
    pub qkv_gate: &'a [f32],
    /// `ssm_beta_alpha` `[2 * num_v_heads, hidden]`.
    pub beta_alpha: &'a [f32],
    /// `ssm_dt.bias` `[num_v_heads]`.
    pub dt_bias: &'a [f32],
    /// `ssm_a` `[num_v_heads]`, already `-exp(A_log)`.
    pub a: &'a [f32],
    /// `ssm_conv1d` `[q + k + v rows, conv_kernel]`.
    pub conv: &'a [f32],
    /// `ssm_norm` `[head_v_dim]`.
    pub norm: &'a [f32],
    /// `ssm_out` `[hidden, num_v_heads * head_v_dim]`.
    pub out: &'a [f32],
}

/// Sequence mixer of a layer.
pub enum Mixer<'a> {
    /// Gated DeltaNet.
    Gdn(GdnWeights<'a>),
    /// Gated attention; `indexer.qk_proj` is the GGUF k rows appended to the q rows.
    Qsa(AttentionParams<'a>),
}

/// `ffn_*` tensors. Expert tensors are `[num_experts, rows, cols]`.
pub struct MoeWeights<'a> {
    /// `ffn_gate_inp` `[num_experts, hidden]`.
    pub router: &'a [f32],
    /// `ffn_{gate,up,down}_exps`.
    pub experts: [&'a [f32]; 3],
    /// `ffn_{gate,up,down}_shexp`.
    pub shared: [&'a [f32]; 3],
    /// `ffn_gate_inp_shexp` `[hidden]`.
    pub shared_gate: &'a [f32],
}

/// Everything one layer reads.
pub struct LayerWeights<'a> {
    /// `hc_attn_*`.
    pub hc_attn: HcWeights<'a>,
    /// GDN or QSA.
    pub mixer: Mixer<'a>,
    /// `hc_ffn_*`.
    pub hc_ffn: HcWeights<'a>,
    /// MoE.
    pub moe: MoeWeights<'a>,
    /// The layer also has `ple_*` tensors; refused until PLE is wired.
    pub has_ple: bool,
}

/// What one layer carries between tokens of one sequence.
#[derive(Debug, Clone)]
pub enum LayerState {
    /// Conv history (per channel, oldest first) and recurrent state.
    Gdn {
        /// `[qkv rows, conv_kernel - 1]`.
        conv: Vec<f32>,
        /// `[num_v_heads, head_v_dim, head_k_dim]`.
        recurrent: Vec<f32>,
    },
    /// KV and indexer-key cache.
    Qsa(AttnCache),
}

impl LayerState {
    /// Empty state for a layer using `mixer`.
    pub fn cold(cfg: &LayerConfig, mixer: &Mixer<'_>) -> Self {
        let d = &cfg.gdn;
        match mixer {
            Mixer::Gdn(_) => Self::Gdn {
                conv: vec![0.0; d.qkv_rows() * d.conv_kernel.saturating_sub(1)],
                recurrent: vec![0.0; d.v_rows() * d.head_k_dim],
            },
            Mixer::Qsa(_) => Self::Qsa(AttnCache::new()),
        }
    }
}

/// Runs one token through one layer: `streams` `[hc_count * hidden]` in and out.
///
/// # Errors
/// PLE layers without a PLE transform, a state of the other kind and every shape violation are
/// refused by name before `state` changes.
pub fn layer_step(
    cfg: &LayerConfig,
    w: &LayerWeights<'_>,
    state: &mut LayerState,
    streams: &[f32],
) -> OpResult<Vec<f32>> {
    layer_step_with_ple(
        cfg,
        w,
        state,
        streams,
        None::<fn(&[f32]) -> OpResult<Vec<f32>>>,
    )
}

/// Runs one token through one layer with an optional `ple_*` transform (`FUJ-03`, `#9099`).
///
/// When `w.has_ple` is true, `ple` MUST be `Some(f)` and runs on `streams` before `hc_attn`,
/// verifying output length `[hc_count * hidden]` and finiteness before mutating `state`.
///
/// # Errors
/// Refuses missing PLE transforms on PLE layers, unexpected PLE transforms on non-PLE layers,
/// non-finite or misshapen PLE outputs, and any downstream shape/state violation (with rollback).
pub fn layer_step_with_ple<F>(
    cfg: &LayerConfig,
    w: &LayerWeights<'_>,
    state: &mut LayerState,
    streams: &[f32],
    ple: Option<F>,
) -> OpResult<Vec<f32>>
where
    F: FnOnce(&[f32]) -> OpResult<Vec<f32>>,
{
    let hc = HcShape {
        hidden: cfg.attn.indexer.hidden,
        count: cfg.hc_count,
        lowrank: cfg.hc_lowrank,
        eps: cfg.attn.indexer.eps,
    };
    let ple_fn = match (w.has_ple, ple) {
        (true, Some(f)) => Some(f),
        (true, None) => {
            return Err("PLE layer: missing ple_* transform in layer_step".into());
        },
        (false, Some(_)) => {
            return Err("non-PLE layer: unexpected ple_* transform in layer_step".into());
        },
        (false, None) => None,
    };
    validate(cfg, w, &hc, streams)?;
    let ple_buf;
    let input = if let Some(f) = ple_fn {
        ple_buf = f(streams)?;
        ensure("ple_out", ple_buf.len(), hc.count * hc.hidden)?;
        ensure_finite("ple_out", &ple_buf)?;
        ple_buf.as_slice()
    } else {
        streams
    };
    let before = state.checkpoint();
    match layer_body(cfg, w, &hc, state, input) {
        Ok(out) => Ok(out),
        Err(e) => {
            state.rollback(before);
            Err(e)
        },
    }
}

/// The part of [`layer_step`] that may change `state` before it can refuse.
fn layer_body(
    cfg: &LayerConfig,
    w: &LayerWeights<'_>,
    hc: &HcShape,
    state: &mut LayerState,
    streams: &[f32],
) -> OpResult<Vec<f32>> {
    let m = hc_mix(&w.hc_attn, hc, streams)?;
    let cur = match (&w.mixer, state) {
        (Mixer::Gdn(g), LayerState::Gdn { conv, recurrent }) => {
            gdn_step(cfg, g, conv, recurrent, &m.mixed)?
        },
        (Mixer::Qsa(q), LayerState::Qsa(cache)) => qsa_step(cfg, q, cache, &m.mixed)?,
        _ => return Err("layer state kind differs from the layer's mixer".into()),
    };
    let x = hc_combine(hc, streams, &cur, &m.inject)?;
    let m = hc_mix(&w.hc_ffn, hc, &x)?;
    let cur = moe(cfg, &w.moe, &m.mixed)?;
    hc_combine(hc, &x, &cur, &m.inject)
}

/// The values [`LayerState::rollback`] needs to undo one step.
enum Checkpoint {
    /// Copies of the conv history and the recurrent state.
    Gdn { conv: Vec<f32>, recurrent: Vec<f32> },
    /// Lengths of the append-only KV and indexer buffers. A step only appends to them.
    Qsa {
        k: usize,
        v: usize,
        index_k: usize,
        cos: usize,
        sin: usize,
    },
}

impl LayerState {
    fn checkpoint(&self) -> Checkpoint {
        match self {
            Self::Gdn { conv, recurrent } => Checkpoint::Gdn {
                conv: conv.clone(),
                recurrent: recurrent.clone(),
            },
            Self::Qsa(c) => Checkpoint::Qsa {
                k: c.k.len(),
                v: c.v.len(),
                index_k: c.index_k.len(),
                cos: c.cos.len(),
                sin: c.sin.len(),
            },
        }
    }

    /// Restores what `checkpoint` recorded. The kind of a state never changes, so the
    /// two variants always pair up.
    fn rollback(&mut self, cp: Checkpoint) {
        match (self, cp) {
            (
                Self::Gdn { conv, recurrent },
                Checkpoint::Gdn {
                    conv: c,
                    recurrent: r,
                },
            ) => {
                *conv = c;
                *recurrent = r;
            },
            (
                Self::Qsa(cache),
                Checkpoint::Qsa {
                    k,
                    v,
                    index_k,
                    cos,
                    sin,
                },
            ) => {
                cache.k.truncate(k);
                cache.v.truncate(v);
                cache.index_k.truncate(index_k);
                cache.cos.truncate(cos);
                cache.sin.truncate(sin);
            },
            _ => {},
        }
    }
}

fn validate(cfg: &LayerConfig, w: &LayerWeights<'_>, hc: &HcShape, x: &[f32]) -> OpResult<()> {
    let (h, ch, f, n) = (
        hc.hidden,
        hc.hidden * hc.count,
        cfg.expert_ffn,
        cfg.num_experts,
    );
    // An odd rope_dim would rotate rope_dim - 1 dims with frequencies over rope_dim:
    // the indexer's parity check sees the even trig length and cannot refuse it.
    if matches!(w.mixer, Mixer::Qsa(_)) && cfg.rope_dim % 2 != 0 {
        return Err(format!(
            "rope_dim: must be even for QSA, got {}",
            cfg.rope_dim
        ));
    }
    positive("hidden * hc_count", ch)?;
    positive("hc_lowrank", hc.lowrank)?;
    positive("expert_ffn", f)?;
    ensure("streams", x.len(), ch)?;
    ensure_finite("streams", x)?;
    for s in [&w.hc_attn, &w.hc_ffn] {
        ensure("hc_norm", s.norm.len(), ch)?;
        ensure(
            "hc_down_inject",
            s.down_inject.len(),
            (hc.lowrank + hc.count) * ch,
        )?;
        ensure("hc_up", s.up.len(), ch * hc.lowrank)?;
    }
    ensure(
        "1 <= top_k <= num_experts",
        usize::from((1..=n).contains(&cfg.top_k)),
        1,
    )?;
    ensure("ffn_gate_inp", w.moe.router.len(), n * h)?;
    ensure("ffn_gate_inp_shexp", w.moe.shared_gate.len(), h)?;
    for (e, s) in w.moe.experts.iter().zip(&w.moe.shared) {
        ensure("ffn_exps", e.len(), n * f * h)?;
        ensure("ffn_shexp", s.len(), f * h)?;
    }
    Ok(())
}

/// GGUF norm weight (`1 + w`) to the offset form the ops take.
fn offset(w: &[f32]) -> Vec<f32> {
    w.iter().map(|v| v - 1.0).collect()
}

pub(crate) fn hc_mix(w: &HcWeights<'_>, s: &HcShape, x: &[f32]) -> OpResult<HcOut> {
    let (down, inject) = w.down_inject.split_at(s.lowrank * s.count * s.hidden);
    let p = HcParams {
        norm: &offset(w.norm),
        down,
        up: w.up,
        inject: Some(inject),
    };
    hc_gated_residual(&p, s, x)
}

fn validate_gdn(d: &GdnDims, w: &GdnWeights<'_>, h: usize, conv: &[f32]) -> OpResult<()> {
    positive("num_k_heads * head_k_dim", d.num_k_heads * d.head_k_dim)?;
    positive("num_v_heads * head_v_dim", d.v_rows())?;
    ensure(
        "num_v_heads % num_k_heads",
        d.num_v_heads % d.num_k_heads,
        0,
    )?;
    ensure("conv_kernel >= 2", usize::from(d.conv_kernel >= 2), 1)?;
    let (rows, nv) = (d.qkv_rows(), d.num_v_heads);
    ensure("attn_qkv_gate", w.qkv_gate.len(), (rows + d.v_rows()) * h)?;
    ensure("ssm_beta_alpha", w.beta_alpha.len(), 2 * nv * h)?;
    ensure("ssm_dt.bias", w.dt_bias.len(), nv)?;
    ensure("ssm_a", w.a.len(), nv)?;
    ensure("ssm_conv1d", w.conv.len(), rows * d.conv_kernel)?;
    ensure("ssm_norm", w.norm.len(), d.head_v_dim)?;
    ensure("ssm_out", w.out.len(), h * d.v_rows())?;
    ensure("conv state", conv.len(), rows * (d.conv_kernel - 1))
}

pub(crate) fn gdn_step(
    cfg: &LayerConfig,
    w: &GdnWeights<'_>,
    conv: &mut [f32],
    recurrent: &mut [f32],
    x: &[f32],
) -> OpResult<Vec<f32>> {
    let (d, h, eps) = (&cfg.gdn, cfg.attn.indexer.hidden, cfg.attn.indexer.eps);
    validate_gdn(d, w, h, conv)?;
    ensure(
        "recurrent state",
        recurrent.len(),
        d.v_rows() * d.head_k_dim,
    )?;
    let (rows, nv, n) = (d.qkv_rows(), d.num_v_heads, d.num_k_heads * d.head_k_dim);
    let qkvz = linear(w.qkv_gate, rows + d.v_rows(), h, x);
    let (qkv, z) = qkvz.split_at(rows);
    let mut y = vec![0.0; rows];
    causal_conv1d(qkv, conv, w.conv, d.conv_kernel, rows, &mut y);
    for v in y.iter_mut() {
        *v = silu(*v);
    }
    l2_norm_per_head(&mut y[..2 * n], d.head_k_dim, eps);
    let (q, kv) = y.split_at(n);
    let (k, v) = kv.split_at(n);
    let ba = linear(w.beta_alpha, 2 * nv, h, x);
    let beta: Vec<f32> = ba[..nv].iter().map(|b| sigmoid(*b)).collect();
    let decay: Vec<f32> = ba[nv..]
        .iter()
        .zip(w.dt_bias.iter().zip(w.a))
        .map(|(al, (dt, a))| softplus(al + dt) * a)
        .collect();
    let mut o = vec![0.0; d.v_rows()];
    delta_rule_recurrence_gqa(
        q,
        k,
        v,
        &beta,
        &decay,
        recurrent,
        &mut o,
        d.num_k_heads,
        d.head_k_dim,
        nv,
        d.head_v_dim,
    );
    let o = gated_rms_norm(&o, z, w.norm, eps, GateAct::Sigmoid);
    Ok(linear(w.out, h, d.v_rows(), &o))
}

pub(crate) fn qsa_step(
    cfg: &LayerConfig,
    p: &AttentionParams<'_>,
    cache: &mut AttnCache,
    x: &[f32],
) -> OpResult<Vec<f32>> {
    let pos = cache.len(cfg.attn.indexer.head_dim);
    let half = cfg.rope_dim / 2;
    let trig = |f: fn(f64) -> f64| -> Vec<f32> {
        let one = (0..half).map(|j| {
            let e = -2.0 * j as f64 / cfg.rope_dim as f64;
            f(pos as f64 * cfg.rope_theta.powf(e)) as f32
        });
        one.clone().chain(one).collect()
    };
    let g = AttentionParams {
        q_norm: &offset(p.q_norm),
        k_norm: &offset(p.k_norm),
        indexer: IndexerParams {
            q_norm: &offset(p.indexer.q_norm),
            k_norm: &offset(p.indexer.k_norm),
            ..p.indexer
        },
        ..*p
    };
    let visible = vec![true; pos + 1];
    indexed_attention_step(
        &g,
        &cfg.attn,
        cache,
        x,
        &trig(f64::cos),
        &trig(f64::sin),
        &visible,
    )
}

/// `down(silu(gate x) * up x)`, scaled and added into `out`.
fn add_swiglu(w: [&[f32]; 3], f: usize, x: &[f32], scale: f32, out: &mut [f32]) {
    let up = linear(w[1], f, x.len(), x);
    let mid: Vec<f32> = linear(w[0], f, x.len(), x)
        .into_iter()
        .zip(up)
        .map(|(g, u)| silu(g) * u)
        .collect();
    for (o, d) in out.iter_mut().zip(linear(w[2], x.len(), f, &mid)) {
        *o += scale * d;
    }
}

pub(crate) fn moe(cfg: &LayerConfig, w: &MoeWeights<'_>, x: &[f32]) -> OpResult<Vec<f32>> {
    let logits = linear(w.router, cfg.num_experts, x.len(), x);
    let routed = route_top_k(&logits, cfg.top_k, true, TieBreakOrder::LowestIndex)
        .map_err(|e| format!("moe router: {e}"))?;
    let (mut out, n) = (vec![0.0; x.len()], cfg.expert_ffn * x.len());
    for (id, weight) in routed {
        let e = w.experts.map(|t| &t[id * n..(id + 1) * n]);
        add_swiglu(e, cfg.expert_ffn, x, weight, &mut out);
    }
    let gate = sigmoid(linear(w.shared_gate, 1, x.len(), x)[0]);
    add_swiglu(w.shared, cfg.expert_ffn, x, gate, &mut out);
    Ok(out)
}

#[cfg(test)]
#[path = "qwen4_layer_cpu_tests.rs"]
pub(crate) mod tests;
