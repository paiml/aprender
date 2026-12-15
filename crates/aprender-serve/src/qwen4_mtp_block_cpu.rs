//! QWEN4-001 (#8306): one Qwen4 MTP head block (`graph_mtp` in llama.cpp `qwen4exp.cpp`).
//!
//! `enorm(emb)` + `hnorm(streams)` -> `[enorm || hnorm_s]` -> `eh_proj` -> `layer_step` ->
//! head HC mixer (`hc_head_*`) -> `lm_head`.

use crate::gguf::ops::rms_norm;
use crate::qwen4_exp_attn::{hc_gated_residual, linear, HcParams, HcShape};
use crate::qwen4_layer_cpu::{layer_step, LayerConfig, LayerState, LayerWeights};
use crate::qwen4_mtp_cpu::{eps_as_f32, MtpConfig, MtpError};

/// Weights for one Qwen4 MTP head block.
pub struct MtpBlockWeights<'a> {
    /// `[hidden_dim]` RMSNorm weight for the next-token embedding.
    pub enorm: &'a [f32],
    /// `[hc_count * hidden_dim]` RMSNorm weight for the trunk residual streams.
    pub hnorm: &'a [f32],
    /// `[hidden_dim, 2 * hidden_dim]` projection of `[enorm(e) || hnorm(h)_s]`.
    pub eh_proj: &'a [f32],
    /// One QSA + MoE decoder layer.
    pub layer: LayerWeights<'a>,
    /// `[hc_count * hidden_dim]` head HC mixer norm weight (GGUF `1 + w` form).
    pub hc_head_norm: &'a [f32],
    /// `[hc_lowrank, hc_count * hidden_dim]` head HC mixer down projection.
    pub hc_head_down: &'a [f32],
    /// `[hc_count * hidden_dim, hc_lowrank]` head HC mixer up projection.
    pub hc_head_up: &'a [f32],
    /// `[vocab_size, hidden_dim]` trunk unembedding matrix.
    pub lm_head: &'a [f32],
}

fn check_len(actual: usize, expected: usize, what: &'static str) -> Result<(), MtpError> {
    (actual == expected)
        .then_some(())
        .ok_or(MtpError::ShapeMismatch(what))
}

fn check_finite(xs: &[f32], what: &'static str) -> Result<(), MtpError> {
    xs.iter()
        .all(|v| v.is_finite())
        .then_some(())
        .ok_or(MtpError::NonFinite(what))
}

fn validate_inputs(
    mtp_cfg: &MtpConfig,
    layer_cfg: &LayerConfig,
    w: &MtpBlockWeights<'_>,
    token_emb: &[f32],
    streams: &[f32],
) -> Result<(usize, usize, usize), MtpError> {
    mtp_cfg.validate()?;
    let d = mtp_cfg.hidden_dim;
    let hc = layer_cfg.hc_count;
    let lr = layer_cfg.hc_lowrank;
    if hc == 0 || lr == 0 || layer_cfg.attn.indexer.hidden != d {
        return Err(MtpError::InvalidConfig(
            "layer_cfg hc_count/hc_lowrank/hidden mismatch",
        ));
    }
    if !layer_cfg.attn.indexer.eps.is_finite() || layer_cfg.attn.indexer.eps <= 0.0 {
        return Err(MtpError::InvalidConfig("layer_cfg eps must be finite > 0"));
    }
    let ch = hc
        .checked_mul(d)
        .ok_or(MtpError::InvalidConfig("hc_count * hidden_dim overflows"))?;
    let eh_len = d
        .checked_mul(2)
        .and_then(|v| v.checked_mul(d))
        .ok_or(MtpError::InvalidConfig("eh_proj shape overflows"))?;
    let hc_proj_len = lr
        .checked_mul(ch)
        .ok_or(MtpError::InvalidConfig("hc_head shape overflows"))?;
    let lm_len = mtp_cfg
        .vocab_size
        .checked_mul(d)
        .ok_or(MtpError::InvalidConfig("lm_head shape overflows"))?;

    check_len(token_emb.len(), d, "token_emb")?;
    check_len(streams.len(), ch, "streams")?;
    check_len(w.enorm.len(), d, "enorm")?;
    check_len(w.hnorm.len(), ch, "hnorm")?;
    check_len(w.eh_proj.len(), eh_len, "eh_proj")?;
    check_len(w.hc_head_norm.len(), ch, "hc_head_norm")?;
    check_len(w.hc_head_down.len(), hc_proj_len, "hc_head_down")?;
    check_len(w.hc_head_up.len(), hc_proj_len, "hc_head_up")?;
    check_len(w.lm_head.len(), lm_len, "lm_head")?;

    check_finite(token_emb, "token_emb")?;
    check_finite(streams, "streams")?;
    check_finite(w.enorm, "enorm")?;
    check_finite(w.hnorm, "hnorm")?;
    check_finite(w.eh_proj, "eh_proj")?;
    check_finite(w.hc_head_norm, "hc_head_norm")?;
    check_finite(w.hc_head_down, "hc_head_down")?;
    check_finite(w.hc_head_up, "hc_head_up")?;
    check_finite(w.lm_head, "lm_head")?;

    Ok((d, hc, lr))
}

/// Runs one Qwen4 MTP head step and returns `(logits, output_streams)`.
///
/// Leaves `state` unchanged on any error.
pub fn mtp_block_step(
    mtp_cfg: &MtpConfig,
    layer_cfg: &LayerConfig,
    w: &MtpBlockWeights<'_>,
    state: &mut LayerState,
    token_emb: &[f32],
    streams: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), MtpError> {
    let (d, hc, lr) = validate_inputs(mtp_cfg, layer_cfg, w, token_emb, streams)?;
    let eps = eps_as_f32(mtp_cfg.rms_norm_eps)?;

    let e_norm = rms_norm(token_emb, w.enorm, eps);
    let h_norm = rms_norm(streams, w.hnorm, eps);

    let mut proj_streams = Vec::with_capacity(hc * d);
    let mut cat = vec![0.0_f32; 2 * d];
    cat[..d].copy_from_slice(&e_norm);
    for s in 0..hc {
        cat[d..].copy_from_slice(&h_norm[s * d..(s + 1) * d]);
        proj_streams.extend_from_slice(&linear(w.eh_proj, d, 2 * d, &cat));
    }

    let mut staged = state.clone();
    let output_streams = layer_step(layer_cfg, &w.layer, &mut staged, &proj_streams)
        .map_err(|_| MtpError::InvalidConfig("mtp layer_step failed"))?;

    let hc_shape = HcShape {
        hidden: d,
        count: hc,
        lowrank: lr,
        eps: layer_cfg.attn.indexer.eps,
    };
    let norm_offset: Vec<f32> = w.hc_head_norm.iter().map(|v| v - 1.0).collect();
    let hc_params = HcParams {
        norm: &norm_offset,
        down: w.hc_head_down,
        up: w.hc_head_up,
        inject: None,
    };
    let hc_out = hc_gated_residual(&hc_params, &hc_shape, &output_streams)
        .map_err(|_| MtpError::InvalidConfig("mtp hc_head failed"))?;

    let logits = linear(w.lm_head, mtp_cfg.vocab_size, d, &hc_out.mixed);
    check_finite(&output_streams, "output_streams")?;
    check_finite(&logits, "logits")?;
    *state = staged;
    Ok((logits, output_streams))
}
