//! Qwen Sparse Attention (QSA) forward and analytical backward (#8638 G1b).
use crate::{Error, Result};

/// Configuration for a causal sparse gated-output attention (QSA) layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaConfig {
    pub seq_len: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub local_window: usize,
}

/// Saved forward intermediates needed by [`qsa_backward`].
#[derive(Debug, Clone)]
pub struct QsaForwardCache {
    pub config: QsaConfig,
    pub active: Vec<Vec<usize>>,
    pub probs: Vec<Vec<f32>>,
    pub attn_out: Vec<f32>,
    pub sig: Vec<f32>,
}

/// Analytical gradients produced by [`qsa_backward`].
#[derive(Debug, Clone)]
pub struct QsaGrads {
    pub d_q: Vec<f32>,
    pub d_k: Vec<f32>,
    pub d_v: Vec<f32>,
    pub d_gate: Vec<f32>,
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>() as f32
}
fn axpy(dst: &mut [f32], src: &[f32], a: f32) {
    dst.iter_mut().zip(src).for_each(|(y, x)| *y += a * x);
}
fn check_dims(c: QsaConfig, q: &[&[f32]], kv: &[&[f32]]) -> Result<(usize, usize)> {
    let (t, h, nkv, d) = (c.seq_len, c.num_heads, c.num_kv_heads, c.head_dim);
    if t * h * nkv * d == 0 || !h.is_multiple_of(nkv) {
        return Err(Error::InvalidParameter("invalid QSA dims or GQA ratio".into()));
    }
    let (qn, kvn) = (t * h * d, t * nkv * d);
    let bad = |x: &[f32], w| x.len() != w || !x.iter().all(|v| v.is_finite());
    if q.iter().any(|x| bad(x, qn)) || kv.iter().any(|x| bad(x, kvn)) {
        return Err(Error::InvalidParameter("QSA shape mismatch or non-finite".into()));
    }
    Ok((qn, kvn))
}
fn build_active(c: QsaConfig, sel: &[Vec<usize>]) -> Result<Vec<Vec<usize>>> {
    if sel.len() != c.seq_len {
        return Err(Error::InvalidParameter("selected length != seq_len".into()));
    }
    sel.iter()
        .enumerate()
        .map(|(t, extra)| {
            if extra.iter().any(|&j| j > t) {
                return Err(Error::InvalidParameter("non-causal sparse index".into()));
            }
            let lo = if c.local_window > 0 { t.saturating_sub(c.local_window - 1) } else { t + 1 };
            let mut idx: Vec<usize> = (lo..=t).chain(extra.iter().copied()).collect();
            idx.sort_unstable();
            idx.dedup();
            (!idx.is_empty())
                .then_some(idx)
                .ok_or_else(|| Error::InvalidParameter("empty sparse mask".into()))
        })
        .collect()
}

/// Causal sparse attention with per-head sigmoid output gating (`sigmoid(gate) * attn_out`).
pub fn qsa_forward(
    cfg: QsaConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    selected: &[Vec<usize>],
) -> Result<(Vec<f32>, QsaForwardCache)> {
    let (qn, _) = check_dims(cfg, &[q, gate], &[k, v])?;
    let active = build_active(cfg, selected)?;
    let (hl, kvl, d) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let (group, scale) = (hl / kvl, (d as f32).sqrt().recip());
    let (mut out, mut attn_out, mut sig) = (vec![0.0; qn], vec![0.0; qn], vec![0.0; qn]);
    let mut probs = Vec::with_capacity(cfg.seq_len * hl);
    for (t, act) in active.iter().enumerate() {
        for h in 0..hl {
            let (qo, kvh) = ((t * hl + h) * d, h / group);
            let qh = &q[qo..qo + d];
            let sc: Vec<f32> =
                act.iter().map(|&j| dot(qh, &k[(j * kvl + kvh) * d..][..d]) * scale).collect();
            let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut p: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
            let sum: f32 = p.iter().sum();
            for x in &mut p {
                *x /= sum;
            }
            for (&j, &w) in act.iter().zip(&p) {
                axpy(&mut attn_out[qo..qo + d], &v[(j * kvl + kvh) * d..][..d], w);
            }
            for i in 0..d {
                sig[qo + i] = 1.0 / (1.0 + (-gate[qo + i]).exp());
                out[qo + i] = sig[qo + i] * attn_out[qo + i];
            }
            probs.push(p);
        }
    }
    Ok((out, QsaForwardCache { config: cfg, active, probs, attn_out, sig }))
}

/// Analytical backward pass for [`qsa_forward`].
pub fn qsa_backward(
    d_out: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cache: &QsaForwardCache,
) -> Result<QsaGrads> {
    let cfg = cache.config;
    let (qn, kvn) = check_dims(cfg, &[d_out, q], &[k, v])?;
    let (hl, kvl, d) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
    let (group, scale) = (hl / kvl, (d as f32).sqrt().recip());
    let (mut dq, mut dk, mut dv, mut dg) =
        (vec![0.0; qn], vec![0.0; kvn], vec![0.0; kvn], vec![0.0; qn]);
    for (t, act) in cache.active.iter().enumerate() {
        for h in 0..hl {
            let (qo, kvh, p) = ((t * hl + h) * d, h / group, &cache.probs[t * hl + h]);
            let mut d_attn = vec![0.0; d];
            for i in 0..d {
                let s = cache.sig[qo + i];
                d_attn[i] = d_out[qo + i] * s;
                dg[qo + i] = d_attn[i] * cache.attn_out[qo + i] * (1.0 - s);
            }
            let mut d_p = Vec::with_capacity(act.len());
            for (&j, &w) in act.iter().zip(p) {
                let vo = (j * kvl + kvh) * d;
                axpy(&mut dv[vo..vo + d], &d_attn, w);
                d_p.push(dot(&d_attn, &v[vo..vo + d]));
            }
            let dot_p = dot(&d_p, p);
            for (&j, (&w, &dp)) in act.iter().zip(p.iter().zip(&d_p)) {
                let (ds, ko) = (w * (dp - dot_p) * scale, (j * kvl + kvh) * d);
                axpy(&mut dq[qo..qo + d], &k[ko..ko + d], ds);
                axpy(&mut dk[ko..ko + d], &q[qo..qo + d], ds);
            }
        }
    }
    Ok(QsaGrads { d_q: dq, d_k: dk, d_v: dv, d_gate: dg })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pseudo(n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32) * 0.43 + s).sin() * 0.7).collect()
    }
    #[test]
    fn qsa_fd_gradient_check_gqa_and_sparse_mask() {
        let c =
            QsaConfig { seq_len: 4, num_heads: 4, num_kv_heads: 2, head_dim: 4, local_window: 2 };
        let mut xs = [pseudo(64, 0.1), pseudo(32, 1.3), pseudo(32, 2.5), pseudo(64, 3.7)];
        let (sel, w) = (vec![vec![], vec![], vec![0], vec![0]], pseudo(64, 4.9));
        let (_, cache) = qsa_forward(c, &xs[0], &xs[1], &xs[2], &xs[3], &sel).expect("fwd");
        let gr = qsa_backward(&w, &xs[0], &xs[1], &xs[2], &cache).expect("bwd");
        let step = |p: &mut [Vec<f32>; 4], idx: usize, i: usize, d: f32| {
            p[idx][i] += d;
            let y = dot(&qsa_forward(c, &p[0], &p[1], &p[2], &p[3], &sel).expect("f").0, &w);
            p[idx][i] -= d;
            y
        };
        for (idx, grad) in [&gr.d_q, &gr.d_k, &gr.d_v, &gr.d_gate].iter().enumerate() {
            let scale = grad.iter().fold(0.0_f32, |m, x| m.max(x.abs())).max(1e-5);
            let worst = (0..xs[idx].len()).fold(0.0_f32, |acc, i| {
                let num = (step(&mut xs, idx, i, 5e-3) - step(&mut xs, idx, i, -5e-3)) / 1e-2;
                acc.max((grad[i] - num).abs() / scale)
            });
            assert!(worst < 2e-3, "param {idx} FD mismatch: {worst:.3e}");
        }
    }
    #[test]
    fn qsa_masking_and_validation_fail_closed() {
        let c =
            QsaConfig { seq_len: 3, num_heads: 2, num_kv_heads: 1, head_dim: 2, local_window: 1 };
        let (q, k, v, g) = (pseudo(12, 0.2), pseudo(6, 1.1), pseudo(6, 2.2), pseudo(12, 0.5));
        let (sel, empty) = ([vec![], vec![], vec![0]], vec![vec![]; 3]);
        let (_, cache) = qsa_forward(c, &q, &k, &v, &g, &sel).expect("fwd");
        assert_eq!(cache.active[2], vec![0, 2]);
        assert!((cache.probs[4].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let d_out: Vec<f32> = (0..12).map(|i| if i < 8 { 0.0 } else { 1.0 }).collect();
        let gr = qsa_backward(&d_out, &q, &k, &v, &cache).expect("bwd");
        assert!(gr.d_k[2..4].iter().chain(&gr.d_v[2..4]).all(|&x| x == 0.0));
        assert!(qsa_forward(QsaConfig { num_kv_heads: 3, ..c }, &q, &k, &v, &g, &sel).is_err());
        assert!(qsa_forward(QsaConfig { local_window: 0, ..c }, &q, &k, &v, &g, &empty).is_err());
        assert!(qsa_forward(c, &q[..6], &k, &v, &g, &sel).is_err());
        assert!(qsa_forward(c, &q, &k, &v, &g, &[vec![1], vec![], vec![]]).is_err());
        assert!(qsa_forward(c, &[f32::NAN; 12], &k, &v, &g, &sel).is_err());
        assert!(qsa_backward(&d_out[..6], &q, &k, &v, &cache).is_err());
    }
}
