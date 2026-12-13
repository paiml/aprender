//! Qwen Sparse Attention (QSA) causal forward and fail-closed validation (#8638 G1b-a).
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

/// Saved forward intermediates needed for analytical backward in follow-up G1b-b.
#[derive(Debug, Clone)]
pub struct QsaForwardCache {
    pub config: QsaConfig,
    pub active: Vec<Vec<usize>>,
    pub probs: Vec<Vec<f32>>,
    pub attn_out: Vec<f32>,
    pub sig: Vec<f32>,
}
fn err(m: &str) -> Error {
    Error::InvalidParameter(m.into())
}
fn fin(x: &[f32]) -> bool {
    x.iter().all(|v| v.is_finite())
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>() as f32
}
fn check_dims(c: QsaConfig, q: &[&[f32]], kv: &[&[f32]]) -> Result<(usize, usize)> {
    let (t, h, nkv, d) = (c.seq_len, c.num_heads, c.num_kv_heads, c.head_dim);
    let qn = t.checked_mul(h).and_then(|x| x.checked_mul(d));
    let kvn = t.checked_mul(nkv).and_then(|x| x.checked_mul(d));
    let (Some(qn), Some(kvn)) = (qn, kvn) else { return Err(err("QSA dims overflow")) };
    if qn == 0 || kvn == 0 || !h.is_multiple_of(nkv) {
        return Err(err("invalid QSA dims or GQA ratio"));
    }
    if q.iter().any(|x| x.len() != qn || !fin(x)) || kv.iter().any(|x| x.len() != kvn || !fin(x)) {
        return Err(err("QSA shape mismatch or non-finite"));
    }
    Ok((qn, kvn))
}
fn build_active(c: QsaConfig, sel: &[Vec<usize>]) -> Result<Vec<Vec<usize>>> {
    if sel.len() != c.seq_len || (c.local_window == 0 && sel.iter().any(Vec::is_empty)) {
        return Err(err("invalid QSA sparse selection"));
    }
    sel.iter()
        .enumerate()
        .map(|(t, extra)| {
            if extra.iter().any(|&j| j > t) {
                return Err(err("non-causal sparse index"));
            }
            let lo = if c.local_window > 0 { t.saturating_sub(c.local_window - 1) } else { t + 1 };
            let mut idx: Vec<usize> = (lo..=t).chain(extra.iter().copied()).collect();
            idx.sort_unstable();
            idx.dedup();
            Ok(idx)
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
            if !fin(&sc) {
                return Err(err("non-finite QSA score"));
            }
            let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e64: Vec<f64> = sc.iter().map(|s| f64::from(s - m).exp()).collect();
            let sum: f64 = e64.iter().sum();
            let p: Vec<f32> = e64.iter().map(|w| (w / sum) as f32).collect();
            for i in 0..d {
                let num: f64 = act
                    .iter()
                    .zip(&e64)
                    .map(|(&j, &w)| w * f64::from(v[(j * kvl + kvh) * d + i]))
                    .sum();
                let a = (num / sum).clamp(f64::from(f32::MIN), f64::from(f32::MAX));
                attn_out[qo + i] = a as f32;
                let s = 1.0_f64 / (1.0 + f64::from(-gate[qo + i]).exp());
                sig[qo + i] = s as f32;
                out[qo + i] = (s * a) as f32;
            }
            probs.push(p);
        }
    }
    Ok((out, QsaForwardCache { config: cfg, active, probs, attn_out, sig }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pseudo(n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32) * 0.43 + s).sin() * 0.7).collect()
    }
    #[test]
    fn qsa_forward_gqa_sparse_mask_and_invariance() {
        let c =
            QsaConfig { seq_len: 4, num_heads: 4, num_kv_heads: 2, head_dim: 4, local_window: 2 };
        let (q, mut k, mut v, g) =
            (pseudo(64, 0.1), pseudo(32, 1.3), pseudo(32, 2.5), pseudo(64, 3.7));
        let sel = [vec![], vec![], vec![0], vec![0]];
        let (out, cache) = qsa_forward(c, &q, &k, &v, &g, &sel).expect("fwd");
        assert_eq!(cache.config, c);
        assert_eq!(cache.active, vec![vec![0], vec![0, 1], vec![0, 1, 2], vec![0, 2, 3]]);
        assert_eq!(cache.probs.len(), 16);
        assert!(cache.probs.iter().all(|p| (p.iter().sum::<f32>() - 1.0).abs() < 1e-6));
        assert!(out
            .iter()
            .zip(cache.sig.iter().zip(&cache.attn_out))
            .all(|(&o, (&s, &a))| (o - s * a).abs() < 1e-6));
        k[8..16].fill(9.0);
        v[8..16].fill(-3.0);
        let (out2, _) = qsa_forward(c, &q, &k, &v, &g, &sel).expect("fwd2");
        assert_eq!(out[48..64], out2[48..64]);
    }
    #[test]
    fn qsa_forward_validation_fail_closed() {
        let c =
            QsaConfig { seq_len: 3, num_heads: 2, num_kv_heads: 1, head_dim: 2, local_window: 1 };
        let (q, k, v, g) = (pseudo(12, 0.2), pseudo(6, 1.1), pseudo(6, 2.2), pseudo(12, 0.5));
        let (sel, empty, z) = ([vec![], vec![], vec![0]], vec![vec![]; 3], &[]);
        let f = |cfg, q_: &[f32], s: &[Vec<usize>]| qsa_forward(cfg, q_, &k, &v, &g, s).is_err();
        assert!(f(QsaConfig { num_kv_heads: 3, ..c }, &q, &sel));
        assert!(f(QsaConfig { local_window: 0, ..c }, &q, &empty));
        assert!(f(c, &q[..6], &sel) && f(c, &q, &[vec![1], vec![], vec![]]));
        assert!(f(c, &[f32::NAN; 12], &sel));
        let c1 = QsaConfig { seq_len: 1, num_heads: 1, ..c };
        assert!(qsa_forward(c1, &[1e20; 2], &[1e20; 2], &[1.0; 2], &[0.0; 2], &[vec![]]).is_err());
        let ov = QsaConfig { seq_len: 1 << 32, num_heads: 1 << 32, ..c1 };
        assert!(qsa_forward(ov, z, z, z, z, &[]).is_err());
        let cm = QsaConfig { seq_len: 12, local_window: 12, head_dim: 1, ..c1 };
        let (zm, e12) = ([0.0; 12], vec![vec![]; 12]);
        let (om, cmc) = qsa_forward(cm, &zm, &zm, &[f32::MAX; 12], &zm, &e12).expect("max");
        assert!(cmc.attn_out.iter().chain(&om).all(|x| x.is_finite()));
        assert!(om.iter().all(|&x| (x - 0.5 * f32::MAX).abs() / f32::MAX < 1e-6));
        let c0 = QsaConfig { seq_len: 2, head_dim: 1, local_window: 0, ..c1 };
        let c0c = qsa_forward(c0, &q[..2], &k[..2], &v[..2], &g[..2], &[vec![0], vec![0]])
            .expect("lw0")
            .1;
        assert_eq!(c0c.active, vec![vec![0], vec![0]]);
    }
    #[test]
    fn qsa_forward_matches_f64_reference() {
        let c =
            QsaConfig { seq_len: 2, num_heads: 1, num_kv_heads: 1, head_dim: 2, local_window: 2 };
        let (q, k, v, g) = (
            [0.4_f32, -0.3, 0.7, 0.2],
            [-0.5, 0.6, 0.3, -0.8],
            [1.2, -0.4, -0.9, 1.5],
            [0.5, -0.7, 1.1, -0.2],
        );
        let (got, _) = qsa_forward(c, &q, &k, &v, &g, &[vec![], vec![]]).expect("fwd");
        let sc = 2.0_f64.sqrt().recip();
        let mut exp_out = [0.0_f32; 4];
        for t in 0..2 {
            let e: Vec<f64> = (0..=t)
                .map(|j| {
                    ((0..2).map(|i| f64::from(q[t * 2 + i]) * f64::from(k[j * 2 + i])).sum::<f64>()
                        * sc)
                        .exp()
                })
                .collect();
            let s: f64 = e.iter().sum();
            for i in 0..2 {
                let a: f64 = (0..=t).map(|j| e[j] * f64::from(v[j * 2 + i])).sum::<f64>() / s;
                exp_out[t * 2 + i] = (a / (1.0 + f64::from(-g[t * 2 + i]).exp())) as f32;
            }
        }
        assert!(got.iter().zip(exp_out).all(|(&a, b)| (a - b).abs() < 1e-5));
    }
}
