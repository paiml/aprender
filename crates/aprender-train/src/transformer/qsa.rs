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

/// Analytical gradients for causal sparse gated-output attention (`dq`, `dk`, `dv`, `dgate`).
#[derive(Debug, Clone, PartialEq)]
pub struct QsaGrads {
    pub dq: Vec<f32>,
    pub dk: Vec<f32>,
    pub dv: Vec<f32>,
    pub dgate: Vec<f32>,
}

struct GradAcc {
    dq: Vec<f64>,
    dk: Vec<f64>,
    dv: Vec<f64>,
    dgate: Vec<f32>,
}

fn check_cache(c: &QsaForwardCache, qn: usize) -> Result<()> {
    let cfg = c.config;
    let bad_hdr = c.active.len() != cfg.seq_len
        || c.probs.len() != cfg.seq_len * cfg.num_heads
        || [c.attn_out.as_slice(), c.sig.as_slice()].iter().any(|x| x.len() != qn || !fin(x));
    let bad_act =
        c.active.iter().enumerate().any(|(t, a)| a.is_empty() || a.iter().any(|&j| j > t));
    if bad_hdr || bad_act {
        return Err(err("invalid QSA cache"));
    }
    let bad_pr = c.active.iter().enumerate().any(|(t, act)| {
        (0..cfg.num_heads).any(|h| {
            let p = &c.probs[t * cfg.num_heads + h];
            p.len() != act.len() || !fin(p)
        })
    });
    if bad_pr {
        return Err(err("invalid QSA cache probs"));
    }
    Ok(())
}

fn bwd_head(
    c: &QsaForwardCache,
    [q, k, v, d_out]: [&[f32]; 4],
    (t, h): (usize, usize),
    acc: &mut GradAcc,
) {
    let (hl, kvl, d) = (c.config.num_heads, c.config.num_kv_heads, c.config.head_dim);
    let (qo, kvh) = ((t * hl + h) * d, h / (hl / kvl));
    let scale = f64::from((d as f32).sqrt().recip());
    let (act, p) = (&c.active[t], &c.probs[t * hl + h]);
    let mut da = vec![0.0_f64; d];
    for i in 0..d {
        let (go, s) = (f64::from(d_out[qo + i]), f64::from(c.sig[qo + i]));
        acc.dgate[qo + i] = (go * f64::from(c.attn_out[qo + i]) * s * (1.0 - s)) as f32;
        da[i] = go * s;
    }
    let mut dp = vec![0.0_f64; act.len()];
    for (idx, &j) in act.iter().enumerate() {
        let (pv, kvo) = (f64::from(p[idx]), (j * kvl + kvh) * d);
        for i in 0..d {
            acc.dv[kvo + i] += pv * da[i];
            dp[idx] += da[i] * f64::from(v[kvo + i]);
        }
    }
    let p_dot_dp: f64 = p.iter().zip(&dp).map(|(&pi, &dpi)| f64::from(pi) * dpi).sum();
    for (idx, &j) in act.iter().enumerate() {
        let (ds, kvo) = (f64::from(p[idx]) * (dp[idx] - p_dot_dp) * scale, (j * kvl + kvh) * d);
        for i in 0..d {
            acc.dq[qo + i] += ds * f64::from(k[kvo + i]);
            acc.dk[kvo + i] += ds * f64::from(q[qo + i]);
        }
    }
}

/// Analytical backward pass for causal sparse gated-output attention (`qsa_forward`).
pub fn qsa_backward(
    cache: &QsaForwardCache,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d_out: &[f32],
) -> Result<QsaGrads> {
    let cfg = cache.config;
    let (qn, kvn) = check_dims(cfg, &[q, d_out], &[k, v])?;
    check_cache(cache, qn)?;
    let mut acc = GradAcc {
        dq: vec![0.0_f64; qn],
        dk: vec![0.0_f64; kvn],
        dv: vec![0.0_f64; kvn],
        dgate: vec![0.0_f32; qn],
    };
    for t in 0..cfg.seq_len {
        for h in 0..cfg.num_heads {
            bwd_head(cache, [q, k, v, d_out], (t, h), &mut acc);
        }
    }
    let to_f32 = |xs: Vec<f64>| xs.into_iter().map(|x| x as f32).collect::<Vec<f32>>();
    let (dq, dk, dv, dgate) = (to_f32(acc.dq), to_f32(acc.dk), to_f32(acc.dv), acc.dgate);
    if [&dq, &dk, &dv, &dgate].iter().any(|g| !fin(g)) {
        return Err(err("non-finite QSA backward gradient"));
    }
    Ok(QsaGrads { dq, dk, dv, dgate })
}

/// Differentiable tensor op for [`qsa_forward`] / [`qsa_backward`].
pub fn qsa_tensor(c: QsaConfig, x: [&crate::Tensor; 4], s: &[Vec<usize>]) -> Result<crate::Tensor> {
    let [q, k, v, g] = x.map(|t| t.data().to_vec());
    let (out, cache) = qsa_forward(c, &q, &k, &v, &g, s)?;
    Ok(super::qwen4_gated_residual::wrap_op(out, x, move |go| {
        let gr = qsa_backward(&cache, &q, &k, &v, go).ok()?;
        Some([gr.dq, gr.dk, gr.dv, gr.dgate])
    }))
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
    #[test]
    fn qsa_backward_finite_diff_gqa_sparse() {
        let c =
            QsaConfig { seq_len: 4, num_heads: 4, num_kv_heads: 2, head_dim: 4, local_window: 2 };
        let (mut q, mut k, mut v, mut g) =
            (pseudo(64, 0.1), pseudo(32, 1.3), pseudo(32, 2.5), pseudo(64, 3.7));
        let (sel, d_out) = ([vec![], vec![], vec![0], vec![0]], pseudo(64, 0.9));
        let (_, cache) = qsa_forward(c, &q, &k, &v, &g, &sel).expect("fwd");
        let grads = qsa_backward(&cache, &q, &k, &v, &d_out).expect("bwd");
        let loss = |q_: &[f32], k_: &[f32], v_: &[f32], g_: &[f32]| -> f64 {
            let (out, _) = qsa_forward(c, q_, k_, v_, g_, &sel).expect("fd fwd");
            out.iter().zip(&d_out).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum()
        };
        let eps = 1e-3_f32;
        for (tag, analytic, buf) in [
            ("dq", &grads.dq, 0_usize),
            ("dk", &grads.dk, 1),
            ("dv", &grads.dv, 2),
            ("dgate", &grads.dgate, 3),
        ] {
            for (idx, &ga) in analytic.iter().enumerate() {
                let mut eval = |delta: f32| -> f64 {
                    let s = match buf {
                        0 => &mut q,
                        1 => &mut k,
                        2 => &mut v,
                        _ => &mut g,
                    };
                    let orig = s[idx];
                    s[idx] = orig + delta;
                    let l = loss(&q, &k, &v, &g);
                    let s2 = match buf {
                        0 => &mut q,
                        1 => &mut k,
                        2 => &mut v,
                        _ => &mut g,
                    };
                    s2[idx] = orig;
                    l
                };
                let fd = ((eval(eps) - eval(-eps)) / f64::from(2.0 * eps)) as f32;
                assert!((ga - fd).abs() < 1e-3, "{tag}[{idx}] analytic={ga} fd={fd}");
            }
        }
    }
    #[test]
    fn qsa_backward_validation_and_zero_grad_mutation() {
        let c =
            QsaConfig { seq_len: 4, num_heads: 4, num_kv_heads: 2, head_dim: 4, local_window: 2 };
        let (q, mut k, mut v, g) =
            (pseudo(64, 0.1), pseudo(32, 1.3), pseudo(32, 2.5), pseudo(64, 3.7));
        let sel = [vec![], vec![], vec![0], vec![0]];
        let (_, cache) = qsa_forward(c, &q, &k, &v, &g, &sel).expect("fwd");
        assert!(qsa_backward(&cache, &q, &k, &v, &pseudo(63, 0.1)).is_err());
        assert!(qsa_backward(&cache, &q[..60], &k, &v, &pseudo(64, 0.1)).is_err());
        assert!(qsa_backward(&cache, &q, &k[..30], &v, &pseudo(64, 0.1)).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_d = pseudo(64, 0.2);
            bad_d[5] = bad;
            assert!(qsa_backward(&cache, &q, &k, &v, &bad_d).is_err());
        }
        let mut bad_q = q.clone();
        bad_q[0] = f32::NAN;
        assert!(qsa_backward(&cache, &bad_q, &k, &v, &pseudo(64, 0.2)).is_err());
        let mut bad_cache = cache.clone();
        bad_cache.probs.pop();
        assert!(qsa_backward(&bad_cache, &q, &k, &v, &pseudo(64, 0.2)).is_err());
        let zg = qsa_backward(&cache, &q, &k, &v, &[0.0; 64]).expect("zero d_out");
        assert!(zg.dq.iter().chain(&zg.dk).chain(&zg.dv).chain(&zg.dgate).all(|&x| x == 0.0));
        let mut d_t3 = vec![0.0; 64];
        d_t3[48..64].copy_from_slice(&pseudo(16, 0.7));
        let g1 = qsa_backward(&cache, &q, &k, &v, &d_t3).expect("t3 bwd");
        assert!(g1.dk[8..16].iter().chain(&g1.dv[8..16]).all(|&x| x == 0.0));
        k[8..16].fill(9.0);
        v[8..16].fill(-3.0);
        let (_, cache2) = qsa_forward(c, &q, &k, &v, &g, &sel).expect("fwd2");
        let g2 = qsa_backward(&cache2, &q, &k, &v, &d_t3).expect("t3 bwd2");
        assert_eq!(g1, g2);
    }
}
