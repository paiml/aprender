//! Qwen4 QSA layer 3 autograd ops: partial RoPE (25%) and selected-key attention (#8892, G9 S8).

use crate::transformer::qwen4_gated_residual::wrap_op;
use crate::{Error, Result, Tensor};

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidParameter(msg.into())
}

fn check_finite(name: &str, data: &[f32]) -> Result<()> {
    if data.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(err(format!("qwen4_qsa_ops: non-finite values in {name}")))
    }
}

fn rope_rotate(
    buf: &mut [f32],
    src: &[f32],
    dims: (usize, usize, usize, usize),
    inv_freq: &[f64],
    sign: f32,
) {
    let (seq, n_heads, head_dim, pos_offset) = dims;
    let half = inv_freq.len();
    for t in 0..seq {
        let pos = (pos_offset + t) as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for (i, &freq) in inv_freq.iter().enumerate() {
                let angle = pos * freq;
                let (sin_a, cos_a) = (angle.sin() as f32 * sign, angle.cos() as f32);
                let (x0, x1) = (src[base + i], src[base + half + i]);
                buf[base + i] = x0 * cos_a - x1 * sin_a;
                buf[base + half + i] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

/// Apply partial rotary position embedding to the first `rotary_dim` channels of `x`.
pub fn partial_rope_tensor(
    x: &Tensor,
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    pos_offset: usize,
) -> Result<Tensor> {
    if seq == 0
        || n_heads == 0
        || head_dim == 0
        || rotary_dim > head_dim
        || !rotary_dim.is_multiple_of(2)
        || !theta.is_finite()
        || theta <= 0.0
    {
        return Err(err("partial_rope_tensor: invalid dimensions or theta"));
    }
    if x.len() != seq * n_heads * head_dim {
        return Err(err(format!(
            "partial_rope_tensor: len {} != expected {}",
            x.len(),
            seq * n_heads * head_dim
        )));
    }
    let xd = x.data().to_vec();
    check_finite("x", &xd)?;
    let inv_freq: Vec<f64> = (0..rotary_dim / 2)
        .map(|i| (theta as f64).powf(-(2.0 * i as f64) / (rotary_dim as f64)))
        .collect();
    let mut out = xd.clone();
    rope_rotate(&mut out, &xd, (seq, n_heads, head_dim, pos_offset), &inv_freq, 1.0);
    Ok(wrap_op(out, [x], move |g| {
        let mut gx = g.to_vec();
        rope_rotate(&mut gx, g, (seq, n_heads, head_dim, pos_offset), &inv_freq, -1.0);
        Some([gx])
    }))
}

fn validate_qsa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    dims: (usize, usize, usize, usize, usize),
    sel: &[Vec<usize>],
) -> Result<()> {
    let (seq, n_heads, n_kv_heads, qk_dim, v_dim) = dims;
    if seq == 0
        || n_heads == 0
        || n_kv_heads == 0
        || qk_dim == 0
        || v_dim == 0
        || !n_heads.is_multiple_of(n_kv_heads)
    {
        return Err(err("qsa_selected_attn_tensor: invalid dimensions"));
    }
    if sel.len() != seq
        || sel
            .iter()
            .enumerate()
            .any(|(t, idxs)| idxs.is_empty() || idxs.iter().any(|&j| j > t || j >= seq))
    {
        return Err(err("qsa_selected_attn_tensor: invalid or non-causal selection"));
    }
    if q.len() != seq * n_heads * qk_dim
        || k.len() != seq * n_kv_heads * qk_dim
        || v.len() != seq * n_kv_heads * v_dim
    {
        return Err(err("qsa_selected_attn_tensor: tensor length mismatch"));
    }
    Ok(())
}

fn qsa_head_fwd(
    qd: &[f32],
    kd: &[f32],
    vd: &[f32],
    idxs: &[usize],
    kvh: usize,
    n_kv: usize,
    qk_d: usize,
    v_d: usize,
    scale: f32,
    out: &mut [f32],
) -> Vec<f32> {
    let mut logits: Vec<f32> = idxs
        .iter()
        .map(|&j| {
            qd.iter().zip(&kd[(j * n_kv + kvh) * qk_d..]).map(|(&a, &b)| a * b).sum::<f32>() * scale
        })
        .collect();
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_e = 0.0_f32;
    for l in &mut logits {
        *l = (*l - max_l).exp();
        sum_e += *l;
    }
    let inv_sum = sum_e.recip();
    for l in &mut logits {
        *l *= inv_sum;
    }
    for (&j, &p) in idxs.iter().zip(&logits) {
        let v_off = (j * n_kv + kvh) * v_d;
        for d in 0..v_d {
            out[d] += p * vd[v_off + d];
        }
    }
    logits
}

fn qsa_head_bwd(
    qd: &[f32],
    kd: &[f32],
    vd: &[f32],
    go: &[f32],
    idxs: &[usize],
    probs: &[f32],
    kvh: usize,
    n_kv: usize,
    qk_d: usize,
    v_d: usize,
    scale: f32,
    gq: &mut [f32],
    gk: &mut [f32],
    gv: &mut [f32],
) {
    let mut dp = Vec::with_capacity(idxs.len());
    let mut dot_p_dp = 0.0_f32;
    for (&j, &p) in idxs.iter().zip(probs) {
        let v_off = (j * n_kv + kvh) * v_d;
        let mut dpi = 0.0_f32;
        for d in 0..v_d {
            gv[v_off + d] += p * go[d];
            dpi += go[d] * vd[v_off + d];
        }
        dot_p_dp += p * dpi;
        dp.push(dpi);
    }
    for (&j, (&p, &dpi)) in idxs.iter().zip(probs.iter().zip(&dp)) {
        let ds = p * (dpi - dot_p_dp) * scale;
        let k_off = (j * n_kv + kvh) * qk_d;
        for d in 0..qk_d {
            gq[d] += ds * kd[k_off + d];
            gk[k_off + d] += ds * qd[d];
        }
    }
}

/// Causal QSA selected-key attention with `v_dim != qk_dim` supported.
#[allow(clippy::too_many_arguments)]
pub fn qsa_selected_attn_tensor(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    seq: usize,
    n_heads: usize,
    n_kv_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    sel: &[Vec<usize>],
) -> Result<Tensor> {
    validate_qsa(q, k, v, (seq, n_heads, n_kv_heads, qk_dim, v_dim), sel)?;
    let (qd, kd, vd) = (q.data().to_vec(), k.data().to_vec(), v.data().to_vec());
    check_finite("q", &qd)?;
    check_finite("k", &kd)?;
    check_finite("v", &vd)?;

    let (group, scale) = (n_heads / n_kv_heads, (qk_dim as f32).sqrt().recip());
    let mut out = vec![0.0_f32; seq * n_heads * v_dim];
    let mut probs_all = Vec::with_capacity(seq * n_heads);
    for (t, idxs) in sel.iter().enumerate() {
        for h in 0..n_heads {
            let (q_off, o_off) = ((t * n_heads + h) * qk_dim, (t * n_heads + h) * v_dim);
            probs_all.push(qsa_head_fwd(
                &qd[q_off..q_off + qk_dim],
                &kd,
                &vd,
                idxs,
                h / group,
                n_kv_heads,
                qk_dim,
                v_dim,
                scale,
                &mut out[o_off..o_off + v_dim],
            ));
        }
    }

    let sel_owned = sel.to_vec();
    Ok(wrap_op(out, [q, k, v], move |g| {
        let (mut gq, mut gk, mut gv) =
            (vec![0.0_f32; qd.len()], vec![0.0_f32; kd.len()], vec![0.0_f32; vd.len()]);
        for (t, idxs) in sel_owned.iter().enumerate() {
            for h in 0..n_heads {
                let (q_off, o_off) = ((t * n_heads + h) * qk_dim, (t * n_heads + h) * v_dim);
                qsa_head_bwd(
                    &qd[q_off..q_off + qk_dim],
                    &kd,
                    &vd,
                    &g[o_off..o_off + v_dim],
                    idxs,
                    &probs_all[t * n_heads + h],
                    h / group,
                    n_kv_heads,
                    qk_dim,
                    v_dim,
                    scale,
                    &mut gq[q_off..q_off + qk_dim],
                    &mut gk,
                    &mut gv,
                );
            }
        }
        Some([gq, gk, gv])
    }))
}
