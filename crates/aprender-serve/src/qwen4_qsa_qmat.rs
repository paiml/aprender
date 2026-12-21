//! Quantized QSA dense/indexed decode step over [`QMat`] (QWEN4-001, #8079 S3a-3).

use crate::gguf::{forward_qwen35::apply_sigmoid_gate, ops::rms_norm_into};
use crate::qwen4_exp_attn::{
    attend_head, ensure, ensure_finite, rope_token, select_row, AttnCache, IndexerParams, OpResult,
};
use crate::qwen4_layer_cpu::LayerConfig;
use crate::qwen4_qmat::QMat;

/// Quantized QSA weights in GGUF layout (folded `1+w` norms, separate `BF16` indexer projs).
pub struct QsaQWeights<'a> {
    /// `[attn_q ([2*n_heads*d, h]), attn_k ([n_kv*d, h]), attn_v ([n_kv*d, h]), attn_output ([h, n_heads*d])]`.
    pub qkvo: [QMat<'a>; 4],
    /// Separate `BF16` indexer projections `[indexer.q_proj ([idx_h*id, h]), indexer.k_proj ([id, h])]`.
    pub idx_qk: [QMat<'a>; 2],
    /// Folded `1+w` GGUF norms `[attn_q_norm, attn_k_norm, indexer.q_norm, indexer.k_norm]`.
    pub norms: [&'a [f32]; 4],
}

fn mul(a: usize, b: usize) -> OpResult<usize> {
    a.checked_mul(b).ok_or_else(|| "qsa shape overflow".into())
}
fn ok(k: &str, c: bool) -> OpResult<()> {
    ensure(k, usize::from(c), 1)
}
fn sl(k: &str, xs: &[f32], n: usize) -> OpResult<()> {
    ensure(k, xs.len(), n).and_then(|()| ensure_finite(k, xs))
}
fn mv(k: &str, m: QMat<'_>, x: &[f32]) -> OpResult<Vec<f32>> {
    let y = m.matvec(x)?;
    ensure_finite(k, &y).map(|()| y)
}
fn nh(x: &[f32], w: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (src, dst) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        rms_norm_into(src, w, eps, dst);
    }
    out
}

fn check(
    c: &LayerConfig,
    w: &QsaQWeights<'_>,
    ca: &AttnCache,
    x: &[f32],
    max: usize,
) -> OpResult<usize> {
    let (a, idx, rot) = (&c.attn, &c.attn.indexer, c.rope_dim);
    let (h, d, idh) = (idx.hidden, a.head_dim, idx.head_dim);
    let p = a.n_heads > 0 && a.n_kv > 0 && d > 0 && h > 0 && idx.n_heads > 0;
    let p = p && idh > 0 && idx.ratio > 0 && max > 0 && rot > 0 && a.n_heads % a.n_kv == 0;
    let f = c.rope_theta.is_finite() && c.rope_theta > 0.0 && idx.eps.is_finite() && idx.eps > 0.0;
    ok("qsa config", p && rot % 2 == 0 && rot <= d.min(idh) && f)?;
    let (nq, nkv, iqd) = (mul(a.n_heads, d)?, mul(a.n_kv, d)?, mul(idx.n_heads, idh)?);
    let nq2 = mul(nq, 2)?;
    let ds = [(nq2, h), (nkv, h), (nkv, h), (h, nq), (iqd, h), (idh, h)];
    for (m, s) in w.qkvo.into_iter().chain(w.idx_qk).zip(ds) {
        ok("qsa shape", (m.rows(), m.cols()) == s)?;
    }
    sl("x", x, h)?;
    for (xs, n) in w.norms.into_iter().zip([d, d, idh, idh]) {
        sl("qsa norm", xs, n)?;
    }
    let pos = ca.len(idh);
    ok("cache overflow", pos < max)?;
    let (p_i, p_r, p_k) = (mul(pos, idh)?, mul(pos, rot)?, mul(pos, nkv)?);
    let ok_c = (ca.index_k.len(), ca.cos.len(), ca.sin.len()) == (p_i, p_r, p_r);
    ok("qsa cache", ok_c && (ca.k.len(), ca.v.len()) == (p_k, p_k)).map(|()| pos)
}

/// Quantized one-token QSA step over [`QMat`], updating `cache` atomically up to `max_ctx`.
pub fn qmat_qsa_step(
    cfg: &LayerConfig,
    w: &QsaQWeights<'_>,
    cache: &mut AttnCache,
    x: &[f32],
    max_ctx: usize,
) -> OpResult<Vec<f32>> {
    let pos = check(cfg, w, cache, x, max_ctx)?;
    let (a, idx, rot) = (&cfg.attn, &cfg.attn.indexer, cfg.rope_dim);
    let (d, idh, half, eps) = (a.head_dim, idx.head_dim, rot / 2, idx.eps);
    let (mut cos, mut sin) = (vec![0.0f32; rot], vec![0.0f32; rot]);
    for j in 0..half {
        let (s, c) = (pos as f64 * cfg.rope_theta.powf(-2.0 * j as f64 / rot as f64)).sin_cos();
        (cos[j], cos[j + half], sin[j], sin[j + half]) = (c as f32, c as f32, s as f32, s as f32);
    }
    let nq = a.n_heads * d;
    let (mut q, mut gate) = (vec![0.0; nq], Vec::with_capacity(nq));
    for (hd, dst) in mv("attn_q", w.qkvo[0], x)?
        .chunks_exact(2 * d)
        .zip(q.chunks_exact_mut(d))
    {
        rms_norm_into(&hd[..d], w.norms[0], eps, dst);
        gate.extend_from_slice(&hd[d..]);
    }
    let mut k = nh(&mv("attn_k", w.qkvo[1], x)?, w.norms[1], d, eps);
    let v = mv("attn_v", w.qkvo[2], x)?;
    rope_token(&mut q, d, &cos, &sin);
    rope_token(&mut k, d, &cos, &sin);
    let mut iq = nh(&mv("indexer.q_proj", w.idx_qk[0], x)?, w.norms[2], idh, eps);
    rope_token(&mut iq, idh, &cos, &sin);
    let ik = mv("indexer.k_proj", w.idx_qk[1], x)?;
    let (ni, nr, nk) = (cache.index_k.len(), cache.cos.len(), cache.k.len());
    cache.index_k.extend(ik);
    cache.cos.extend_from_slice(&cos);
    cache.sin.extend_from_slice(&sin);
    cache.k.extend_from_slice(&k);
    cache.v.extend_from_slice(&v);
    let ikn: Vec<f32> = w.norms[3].iter().map(|v| v - 1.0).collect();
    let ip = IndexerParams {
        qk_proj: &[],
        q_norm: &[],
        k_norm: &ikn,
    };
    let vis = vec![true; pos + 1];
    let cs = (&cache.cos[..], &cache.sin[..]);
    let res = select_row(&ip, idx, &iq, &cache.index_k, &vis, cs).and_then(|sel| {
        let mut o = Vec::with_capacity(nq);
        (0..a.n_heads).for_each(|hd| o.extend(attend_head(a, &q, (&cache.k, &cache.v), hd, &sel)));
        apply_sigmoid_gate(&mut o, &gate);
        mv("attn_output", w.qkvo[3], &o)
    });
    if res.is_err() {
        cache.index_k.truncate(ni);
        cache.cos.truncate(nr);
        cache.sin.truncate(nr);
        cache.k.truncate(nk);
        cache.v.truncate(nk);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_layer_cpu::{qsa_step, tests::*, Mixer};

    fn enc(bf: bool, v: &mut [f32]) -> Vec<u8> {
        let mut b = vec![];
        for (i, x) in v.iter_mut().enumerate() {
            if bf {
                let le = x.to_le_bytes();
                *x = f32::from_le_bytes([0, 0, le[2], le[3]]);
                b.extend([le[2], le[3]]);
            } else {
                (i % 32 == 0).then(|| b.extend([0, 0x28]));
                let q = (*x * 32.0).round() as i8;
                (*x, _) = (f32::from(q) / 32.0, b.push(q as u8));
            }
        }
        b
    }

    #[test]
    fn qmat_qsa_matches_f32_q8_bf16_and_refuses_hostile() {
        let mut c = config(32, [2, 4, 8, 8, 3], [2, 1, 16, 8]);
        let idx = &mut c.attn.indexer;
        (idx.n_heads, idx.budget, idx.ratio, c.rope_dim) = (2, 4, 2, 8);
        let mut fx = Fx::new(c, 0.15);
        let [qb, kb, vb, ob] = ["q", "k", "v", "o"].map(|k| enc(false, fx.t.get_mut(k).unwrap()));
        let (iq_s, ik_s) = fx.t.get_mut("iqk").unwrap().split_at_mut(512);
        let (iqb, ikb) = (enc(true, iq_s), enc(true, ik_s));
        let lw = fx.weights(true);
        let Mixer::Qsa(ap) = &lw.mixer else {
            panic!("qsa");
        };
        let m = |qt, r, b| QMat::new("w", qt, &[r, 32], b).unwrap();
        let mut w = QsaQWeights {
            qkvo: [m(8, 64, &qb), m(8, 16, &kb), m(8, 16, &vb), m(8, 32, &ob)],
            idx_qk: [m(30, 16, &iqb), m(30, 8, &ikb)],
            norms: [ap.q_norm, ap.k_norm, ap.indexer.q_norm, ap.indexer.k_norm],
        };
        let (mut cq, mut cr) = (AttnCache::new(), AttnCache::new());
        for t in 0..4usize {
            let x: Vec<_> = (0..32).map(|i| ((i + t * 5) % 11) as f32 * 0.04).collect();
            let got = qmat_qsa_step(&c, &w, &mut cq, &x, 4).unwrap();
            let want = qsa_step(&c, ap, &mut cr, &x).unwrap();
            let diff: f32 = got.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum();
            let norm: f32 = want.iter().map(|v| v * v).sum();
            assert!(norm > 1e-8 && (diff / norm).sqrt() <= 1e-5, "t={t}");
        }
        let (ik1, ik2) = (&cq.index_k, &cr.index_k);
        assert!(ik1.iter().zip(ik2).all(|(a, b)| (a - b).abs() <= 1e-5));
        let (snap, x0) = (format!("{cq:?}"), vec![0.1f32; 32]);
        assert!(qmat_qsa_step(&c, &w, &mut cq, &x0, 4).is_err());
        assert!(qmat_qsa_step(&c, &w, &mut cq, &[f32::NAN; 32], 8).is_err());
        w.idx_qk.swap(0, 1);
        assert!(qmat_qsa_step(&c, &w, &mut cq, &x0, 8).is_err());
        assert_eq!(format!("{cq:?}"), snap);
    }

    #[test]
    fn qmat_qsa_inplace_norm_exact_literals_and_nan_rollback() {
        let fb = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mut c = config(2, [1, 1, 2, 2, 2], [2, 1, 2, 2]);
        (
            c.attn.indexer.n_heads,
            c.attn.indexer.budget,
            c.attn.indexer.ratio,
            c.rope_dim,
        ) = (2, 2, 1, 2);
        let (qb, kb, vb, ob, iqb, ikb) = (
            fb(&[
                3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ]),
            fb(&[2.0, 0.0, 0.0, 2.0]),
            fb(&[6.0, 0.0, -4.0, 0.0]),
            fb(&[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]),
            fb(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            fb(&[1.0, 0.0, 0.0, 1.0]),
        );
        fn m(r: u64, cl: u64, b: &[u8]) -> QMat<'_> {
            QMat::new("w", 0, &[r, cl], b).unwrap()
        }
        let w = QsaQWeights {
            qkvo: [m(8, 2, &qb), m(2, 2, &kb), m(2, 2, &vb), m(2, 4, &ob)],
            idx_qk: [m(4, 2, &iqb), m(2, 2, &ikb)],
            norms: [&[1.0, 2.0], &[2.0, 1.0], &[1.0, 1.0], &[1.0, 1.0]],
        };
        let mut ca = AttnCache::new();
        let y0 = qmat_qsa_step(&c, &w, &mut ca, &[1.0, 0.0], 4).unwrap();
        assert!((y0[0] - 6.0).abs() < 1e-5 && (y0[1] + 4.0).abs() < 1e-5);
        assert!((ca.k[0] - 2.828_426_4).abs() < 1e-5 && ca.k[1] == 0.0);
        let snap = format!("{ca:?}");
        assert!(qmat_qsa_step(&c, &w, &mut ca, &[f32::NAN, 0.0], 4).is_err());
        assert_eq!(format!("{ca:?}"), snap);
    }
}
