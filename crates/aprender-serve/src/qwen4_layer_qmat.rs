//! Quantized HC, GDN, and MoE ops over [`QMat`] / [`QExperts`] (QWEN4-001, #8079 S3a-2).

use crate::gguf::{
    forward_qwen35::{causal_conv1d, delta_rule_recurrence_gqa, l2_norm_per_head, silu, softplus},
    ops::rms_norm_into,
};
use crate::qwen4_exp_attn::{ensure, ensure_finite, sigmoid, HcOut, HcShape, OpResult};
use crate::qwen4_exp_embed::{gated_rms_norm, GateAct};
use crate::qwen4_layer_cpu::LayerConfig;
use crate::qwen4_parity::{route_top_k, TieBreakOrder};
use crate::qwen4_qmat::{QExperts, QMat};

/// Quantized `hc_{attn,ffn}_*` weights in GGUF layout (`norm` already holds `1 + w`).
pub struct HcQWeights<'a> {
    /// `norm` `[count * hidden]`, GGUF folded `1 + w`.
    pub norm: &'a [f32],
    /// `down_inject` `[lowrank + count, count * hidden]`.
    pub down_inject: QMat<'a>,
    /// `up` `[count * hidden, lowrank]`.
    pub up: QMat<'a>,
}

/// Quantized `ffn_*` MoE weights (`[num_experts, rows, cols]` for merged experts).
pub struct MoeQWeights<'a> {
    /// `ffn_gate_inp` `[num_experts, hidden]`.
    pub router: QMat<'a>,
    /// `ffn_{gate,up,down}_exps`.
    pub experts: [QExperts<'a>; 3],
    /// `ffn_{gate,up,down}_shexp`.
    pub shared: [QMat<'a>; 3],
    /// `ffn_gate_inp_shexp` `[1, hidden]`.
    pub shared_gate: QMat<'a>,
}

/// The MoE weights a step always reads, with only the shapes of the merged experts.
#[derive(Clone, Copy)]
pub(crate) struct MoeDenseQWeights<'a> {
    /// As [`MoeQWeights::router`].
    pub router: QMat<'a>,
    /// `[experts, rows, cols]` of `ffn_{gate,up,down}_exps`.
    pub expert_shapes: [[usize; 3]; 3],
    /// As [`MoeQWeights::shared`].
    pub shared: [QMat<'a>; 3],
    /// As [`MoeQWeights::shared_gate`].
    pub shared_gate: QMat<'a>,
}

fn mul(a: usize, b: usize) -> OpResult<usize> {
    a.checked_mul(b).ok_or_else(|| "shape overflow".into())
}
fn ok(k: &str, cond: bool) -> OpResult<()> {
    ensure(k, usize::from(cond), 1)
}
fn sl(k: &str, xs: &[f32], n: usize) -> OpResult<()> {
    ensure(k, xs.len(), n).and_then(|()| ensure_finite(k, xs))
}
fn mv(k: &str, m: QMat<'_>, r: usize, c: usize, x: &[f32]) -> OpResult<Vec<f32>> {
    ok(k, (m.rows(), m.cols()) == (r, c))?;
    let y = m.matvec(x)?;
    ensure_finite(k, &y).map(|()| y)
}

/// Quantized hyper-connection stream mix with caller-supplied `down_inject`/`up` matvecs.
pub fn qmat_hc_mix_with(
    norm: &[f32],
    s: &HcShape,
    x: &[f32],
    down_inject: impl FnOnce(usize, usize, &[f32]) -> OpResult<Vec<f32>>,
    up: impl FnOnce(usize, usize, &[f32]) -> OpResult<Vec<f32>>,
) -> OpResult<HcOut> {
    let (h, c, ch) = (s.hidden, s.count, mul(s.count, s.hidden)?);
    ok(
        "eps",
        ch > 0 && s.lowrank > 0 && s.eps.is_finite() && s.eps > 0.0,
    )?;
    sl("streams", x, ch)?;
    sl("hc_norm", norm, ch)?;
    let (mut xn, mut mixed) = (vec![0.0; ch], vec![0.0; h]);
    for ((a, b), dst) in x
        .chunks_exact(h)
        .zip(norm.chunks_exact(h))
        .zip(xn.chunks_exact_mut(h))
    {
        rms_norm_into(a, b, s.eps, dst);
    }
    let di_r = s.lowrank.checked_add(c).ok_or("hc overflow")?;
    let di = down_inject(di_r, ch, &xn)?;
    sl("hc_down_inject", &di, di_r)?;
    let cf = c as f32;
    let low: Vec<_> = di[..s.lowrank].iter().map(|v| silu(v / cf)).collect();
    let mix = up(ch, s.lowrank, &low)?;
    sl("hc_up", &mix, ch)?;
    (0..ch).for_each(|i| mixed[i % h] += sigmoid(mix[i]) * xn[i] / cf);
    let inj = &di[s.lowrank..];
    let inject = inj.iter().map(|v| 2.0 * sigmoid(v / cf)).collect();
    Ok(HcOut { mixed, inject })
}

/// Quantized hyper-connection stream mix for one token (`streams`: `[count * hidden]`).
pub fn qmat_hc_mix(w: &HcQWeights<'_>, s: &HcShape, x: &[f32]) -> OpResult<HcOut> {
    qmat_hc_mix_with(
        w.norm,
        s,
        x,
        |r, c, v| mv("hc_down_inject", w.down_inject, r, c, v),
        |r, c, v| mv("hc_up", w.up, r, c, v),
    )
}

/// `out += s * down(silu(gate(x)) * up(x))`, with `w` = `[gate, up, down]`.
pub(crate) fn swiglu(w: [QMat<'_>; 3], x: &[f32], s: f32, out: &mut [f32]) -> OpResult<()> {
    let (mut g, u) = (w[0].matvec(x)?, w[1].matvec(x)?);
    for (a, b) in g.iter_mut().zip(u) {
        *a = silu(*a) * b;
    }
    let d = w[2].matvec(&g)?;
    out.iter_mut().zip(d).for_each(|(o, v)| *o += s * v);
    Ok(())
}

/// Quantized GDN layer weights (`attn_qkv_gate`, `ssm_*`).
#[derive(Clone, Copy)]
pub struct GdnQWeights<'a> {
    /// `attn_qkv_gate` `[q + k + v + gate rows, hidden]`.
    pub qkv_gate: QMat<'a>,
    /// `ssm_beta_alpha` `[2 * num_v_heads, hidden]`.
    pub beta_alpha: QMat<'a>,
    /// `ssm_dt.bias` `[num_v_heads]`.
    pub dt_bias: &'a [f32],
    /// `ssm_a` `[num_v_heads]`, already `-exp(A_log)`.
    pub a: &'a [f32],
    /// `ssm_conv1d` `[q + k + v rows, conv_kernel]`.
    pub conv: &'a [f32],
    /// `ssm_norm` `[head_v_dim]`.
    pub norm: &'a [f32],
    /// `ssm_out` `[hidden, num_v_heads * head_v_dim]`.
    pub out: QMat<'a>,
}

/// Quantized one-token Gated DeltaNet step; refuses invalid inputs before mutating state.
pub fn qmat_gdn_step(
    cfg: &LayerConfig,
    w: &GdnQWeights<'_>,
    conv: &mut [f32],
    rec: &mut [f32],
    x: &[f32],
) -> OpResult<Vec<f32>> {
    let (mut next_conv, mut next_rec) = (Vec::new(), Vec::new());
    let y_out = qmat_gdn_next(cfg, w, conv, rec, (&mut next_conv, &mut next_rec), x)?;
    conv.copy_from_slice(&next_conv);
    rec.copy_from_slice(&next_rec);
    Ok(y_out)
}

/// [`qmat_gdn_step`] that leaves the state as it is and writes the new conv and recurrent state
/// into the `next` buffers, whatever they held before. After an error `next` holds nothing usable.
pub(crate) fn qmat_gdn_next(
    cfg: &LayerConfig,
    w: &GdnQWeights<'_>,
    conv: &[f32],
    rec: &[f32],
    (next_conv, next_rec): (&mut Vec<f32>, &mut Vec<f32>),
    x: &[f32],
) -> OpResult<Vec<f32>> {
    let (d, h, eps) = (&cfg.gdn, cfg.attn.indexer.hidden, cfg.attn.indexer.eps);
    let (nk, nv, dk, dv) = (d.num_k_heads, d.num_v_heads, d.head_k_dim, d.head_v_dim);
    let (n, vr, ck) = (mul(nk, dk)?, mul(nv, dv)?, d.conv_kernel);
    let rows = mul(n, 2)?.checked_add(vr).ok_or("gdn overflow")?;
    let g_ok = n > 0 && vr > 0 && ck >= 2 && nv % nk == 0 && eps.is_finite() && eps > 0.0;
    ok("gdn", g_ok)?;
    ok("ssm_out", (w.out.rows(), w.out.cols()) == (h, vr))?;
    sl("x", x, h)?;
    sl("ssm_dt.bias", w.dt_bias, nv)?;
    sl("ssm_a", w.a, nv)?;
    sl("ssm_conv1d", w.conv, mul(rows, ck)?)?;
    sl("ssm_norm", w.norm, dv)?;
    sl("conv state", conv, mul(rows, ck - 1)?)?;
    sl("recurrent state", rec, mul(vr, dk)?)?;
    let qkvz_rows = rows.checked_add(vr).ok_or("gdn overflow")?;
    let qkvz = mv("attn_qkv_gate", w.qkv_gate, qkvz_rows, h, x)?;
    let ba = mv("ssm_beta_alpha", w.beta_alpha, mul(nv, 2)?, h, x)?;
    let ((qkv, z), mut y) = (qkvz.split_at(rows), vec![0.0; rows]);
    for (next, old) in [(&mut *next_conv, conv), (&mut *next_rec, rec)] {
        next.clear();
        next.extend_from_slice(old);
    }
    causal_conv1d(qkv, next_conv, w.conv, ck, rows, &mut y);
    for v in &mut y {
        *v = silu(*v);
    }
    l2_norm_per_head(&mut y[..2 * n], dk, eps);
    let (q, k, v, mut o) = (&y[..n], &y[n..2 * n], &y[2 * n..], vec![0.0; vr]);
    let beta: Vec<_> = ba[..nv].iter().map(|&b| sigmoid(b)).collect();
    let (dt, a, mut dec) = (w.dt_bias, w.a, vec![0.0; nv]);
    for i in 0..nv {
        dec[i] = softplus(ba[nv + i] + dt[i]) * a[i];
    }
    delta_rule_recurrence_gqa(q, k, v, &beta, &dec, next_rec, &mut o, nk, dk, nv, dv);
    let out = gated_rms_norm(&o, z, w.norm, eps, GateAct::Sigmoid);
    let y_out = w.out.matvec(&out)?;
    ensure_finite("ssm_out", &y_out).map(|()| y_out)
}

/// Quantized top-k MoE plus sigmoid-gated shared expert over [`QMat`] / [`QExperts`].
pub fn qmat_moe(cfg: &LayerConfig, w: &MoeQWeights<'_>, x: &[f32]) -> OpResult<Vec<f32>> {
    let ex = &w.experts;
    let dense = MoeDenseQWeights {
        router: w.router,
        expert_shapes: [ex[0].shape(), ex[1].shape(), ex[2].shape()],
        shared: w.shared,
        shared_gate: w.shared_gate,
    };
    qmat_moe_with(cfg, &dense, x, |id, wt, out| {
        let e = [ex[0].expert(id)?, ex[1].expert(id)?, ex[2].expert(id)?];
        swiglu(e, x, wt, out)
    })
}

/// [`qmat_moe`] with the experts behind `add_expert(id, weight, out)`, called once per routed
/// expert in routing order, so a caller can fetch only the experts a token uses.
pub(crate) fn qmat_moe_with(
    cfg: &LayerConfig,
    w: &MoeDenseQWeights<'_>,
    x: &[f32],
    mut add_expert: impl FnMut(usize, f32, &mut [f32]) -> OpResult<()>,
) -> OpResult<Vec<f32>> {
    let (h, f, n) = (cfg.attn.indexer.hidden, cfg.expert_ffn, cfg.num_experts);
    ok("moe dims", h > 0 && f > 0)?;
    ok("top_k", (1..=n).contains(&cfg.top_k))?;
    sl("x", x, h)?;
    for (i, (r, c)) in [(f, h), (f, h), (h, f)].into_iter().enumerate() {
        let s0 = w.shared[i];
        ok("ffn_exps", w.expert_shapes[i] == [n, r, c])?;
        ok("ffn_shexp", (s0.rows(), s0.cols()) == (r, c))?;
    }
    let logits = mv("ffn_gate_inp", w.router, n, h, x)?;
    let r = route_top_k(&logits, cfg.top_k, true, TieBreakOrder::LowestIndex);
    let mut out = vec![0.0; h];
    for (id, wt) in r.map_err(|e| format!("moe router: {e}"))? {
        add_expert(id, wt, &mut out)?;
    }
    let sg = mv("ffn_gate_inp_shexp", w.shared_gate, 1, h, x)?;
    swiglu(w.shared, x, sigmoid(sg[0]), &mut out)?;
    ensure_finite("moe out", &out).map(|()| out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::{dequantize_q4_k_to_f32, quantize_q4_k};
    use crate::qwen4_layer_cpu::{gdn_step, hc_mix, moe, tests::*, Mixer};
    use std::collections::HashMap;

    fn quant(qt: u32, v: &mut Vec<f32>) -> Vec<u8> {
        if qt == 12 {
            let b = (v.len() % 256 == 0)
                .then(|| quantize_q4_k(v))
                .unwrap_or_default();
            if !b.is_empty() {
                *v = dequantize_q4_k_to_f32(&b, v.len());
            }
            return b;
        }
        let (mut b, n) = (vec![], v.len() / 32 * 32);
        for (i, x) in v[..n].iter_mut().enumerate() {
            (i % 32 == 0).then(|| b.extend([0, 0x28]));
            let q = (*x * 32.0).round() as i8;
            (*x, _) = (f32::from(q) / 32.0, b.push(q as u8));
        }
        b
    }
    fn no<T>(r: OpResult<T>, k: &str) {
        assert!(r.err().unwrap().contains(k));
    }
    fn eq(a: &[f32], b: &[f32], tol: f32) {
        let d: f32 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
        let n: f32 = b.iter().map(|v| v * v).sum();
        assert!(n > 1e-8 && (d / n).sqrt() <= tol);
    }

    #[test]
    fn qmat_hc_and_moe_match_f32_q8_and_q4k_and_refuse_hostile() {
        for (qt, h, f, tol) in [(8u32, 32usize, 64usize, 1e-5f32), (12, 256, 256, 1e-4)] {
            let mut c = config(h, [2, 4, 8, 8, 3], [2, 1, 4, 4]);
            (c.hc_lowrank, c.expert_ffn) = (h, f);
            let mut fx = Fx::new(c, 0.15);
            let b: HashMap<_, _> = fx.t.iter_mut().map(|(&k, v)| (k, quant(qt, v))).collect();
            let lw = fx.weights(false);
            let (hu, fu) = (h as u64, f as u64);
            let qm = |k, r, cl| QMat::new(k, qt, &[r, cl], &b[k]).unwrap();
            let qe = |k, r, cl| QExperts::new(k, qt, &[5, r, cl], &b[k]).unwrap();
            let xh: Vec<_> = (0..2 * h).map(|i| (i % 9) as f32 * 0.03 - 0.12).collect();
            let s = HcShape {
                hidden: h,
                count: 2,
                lowrank: h,
                eps: 1e-6,
            };
            let hq = HcQWeights {
                norm: lw.hc_attn.norm,
                down_inject: qm("a_di", hu + 2, 2 * hu),
                up: qm("a_up", 2 * hu, hu),
            };
            let ho = qmat_hc_mix(&hq, &s, &xh).unwrap();
            let hr = hc_mix(&lw.hc_attn, &s, &xh).unwrap();
            eq(&ho.mixed, &hr.mixed, tol);
            eq(&ho.inject, &hr.inject, tol);
            let mq = MoeQWeights {
                router: qm("router", 5, hu),
                experts: [qe("eg", fu, hu), qe("eu", fu, hu), qe("ed", hu, fu)],
                shared: [qm("sg", fu, hu), qm("su", fu, hu), qm("sd", hu, fu)],
                shared_gate: QMat::new("sgate", qt, &[hu], &b["sgate"]).unwrap(),
            };
            let x = &xh[..h];
            let (ma, mb) = (qmat_moe(&c, &mq, x).unwrap(), moe(&c, &lw.moe, x).unwrap());
            eq(&ma, &mb, tol);
            if qt == 8 {
                let bad_s = HcShape { lowrank: 16, ..s };
                no(qmat_hc_mix(&hq, &HcShape { eps: 0.0, ..s }, &xh), "eps");
                no(qmat_hc_mix(&hq, &s, &[f32::NAN; 64]), "non-finite");
                no(qmat_hc_mix(&hq, &bad_s, &xh), "hc_down_inject");
                let tr = MoeQWeights {
                    experts: [mq.experts[0], mq.experts[1], mq.experts[0]],
                    ..mq
                };
                no(qmat_moe(&c, &tr, x), "ffn_exps");
                no(qmat_moe(&c, &mq, &[f32::NAN; 32]), "non-finite");
                c.top_k = 0;
                no(qmat_moe(&c, &mq, x), "top_k");
            }
        }
    }

    #[test]
    fn qmat_gdn_matches_f32_q8_and_refuses_hostile() {
        let c = config(32, [2, 4, 8, 8, 3], [2, 1, 4, 4]);
        let mut fx = Fx::new(c, 0.15);
        let b: HashMap<_, _> = fx.t.iter_mut().map(|(&k, v)| (k, quant(8, v))).collect();
        let Mixer::Gdn(gf) = fx.weights(false).mixer else {
            panic!("expected GDN mixer");
        };
        let qm = |k, r, cl| QMat::new(k, 8, &[r, cl], &b[k]).unwrap();
        let gq = GdnQWeights {
            qkv_gate: qm("qkvz", 96, 32),
            beta_alpha: qm("ba", 8, 32),
            dt_bias: gf.dt_bias,
            a: gf.a,
            conv: gf.conv,
            norm: gf.norm,
            out: qm("ssm_out", 32, 32),
        };
        let (mut cq, mut rq, mut cf, mut rf) = (
            vec![0.0; 128],
            vec![0.0; 256],
            vec![0.0; 128],
            vec![0.0; 256],
        );
        let xs: Vec<Vec<f32>> = (0..2)
            .map(|t| {
                (0..32)
                    .map(|i| ((i + t * 3) % 9) as f32 * 0.03 - 0.12)
                    .collect()
            })
            .collect();
        for x in &xs {
            let a = qmat_gdn_step(&c, &gq, &mut cq, &mut rq, x).unwrap();
            let b = gdn_step(&c, &gf, &mut cf, &mut rf, x).unwrap();
            eq(&a, &b, 1e-5);
        }
        eq(&cq, &cf, 1e-5);
        eq(&rq, &rf, 1e-5);
        let (cq0, rq0) = (cq.clone(), rq.clone());
        no(
            qmat_gdn_step(&c, &gq, &mut cq, &mut rq, &[f32::NAN; 32]),
            "non-finite",
        );
        no(
            qmat_gdn_step(&c, &gq, &mut [0.0; 10], &mut rq, &xs[0]),
            "conv state",
        );
        no(
            qmat_gdn_step(&c, &gq, &mut cq, &mut [0.0; 10], &xs[0]),
            "recurrent state",
        );
        let sq = qm("ssm_out", 32, 32);
        no(
            qmat_gdn_step(
                &c,
                &GdnQWeights { qkv_gate: sq, ..gq },
                &mut cq,
                &mut rq,
                &xs[0],
            ),
            "attn_qkv_gate",
        );
        no(
            qmat_gdn_step(
                &c,
                &GdnQWeights {
                    beta_alpha: sq,
                    ..gq
                },
                &mut cq,
                &mut rq,
                &xs[0],
            ),
            "ssm_beta_alpha",
        );
        no(
            qmat_gdn_step(
                &c,
                &GdnQWeights {
                    out: qm("ba", 8, 32),
                    ..gq
                },
                &mut cq,
                &mut rq,
                &xs[0],
            ),
            "ssm_out",
        );
        let mut bad_c = c;
        bad_c.gdn.num_k_heads = 3;
        no(qmat_gdn_step(&bad_c, &gq, &mut cq, &mut rq, &xs[0]), "gdn");
        let mut nan_out = vec![0u8; 32 * 32 * 4];
        nan_out[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        let bad_out = QMat::new("ssm_out", 0, &[32, 32], &nan_out).unwrap();
        no(
            qmat_gdn_step(
                &c,
                &GdnQWeights { out: bad_out, ..gq },
                &mut cq,
                &mut rq,
                &xs[0],
            ),
            "ssm_out",
        );
        assert_eq!((cq, rq), (cq0, rq0));
    }

    #[test]
    fn qmat_hc_mix_and_moe_inplace_match_exact_literals() {
        let f32b = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let z12 = f32b(&[0.0; 12]);
        let z4 = f32b(&[0.0; 4]);
        let s = HcShape {
            hidden: 2,
            count: 2,
            lowrank: 1,
            eps: 1e-6,
        };
        let hw = HcQWeights {
            norm: &[1.0, 2.0, 2.0, 1.0],
            down_inject: QMat::new("di", 0, &[3, 4], &z12).unwrap(),
            up: QMat::new("up", 0, &[4, 1], &z4).unwrap(),
        };
        let ho = qmat_hc_mix(&hw, &s, &[3.0, 0.0, 0.0, 4.0]).unwrap();
        assert!((ho.mixed[0] - 0.353_553_38).abs() < 1e-6);
        assert!((ho.mixed[1] - 0.353_553_38).abs() < 1e-6);
        assert_eq!(ho.inject, vec![1.0, 1.0]);
        let mut c = config(2, [1, 1, 2, 2, 2], [1, 1, 2, 2]);
        (c.expert_ffn, c.num_experts, c.top_k) = (2, 1, 1);
        let (rb, gb, ub, db, z2) = (
            f32b(&[1.0, 0.0]),
            f32b(&[2.0, 0.0, 0.0, 0.0]),
            f32b(&[3.0, 0.0, 0.0, 0.0]),
            f32b(&[1.0, 0.0, 0.0, 1.0]),
            f32b(&[0.0, 0.0]),
        );
        let mq = MoeQWeights {
            router: QMat::new("r", 0, &[1, 2], &rb).unwrap(),
            experts: [
                QExperts::new("eg", 0, &[1, 2, 2], &gb).unwrap(),
                QExperts::new("eu", 0, &[1, 2, 2], &ub).unwrap(),
                QExperts::new("ed", 0, &[1, 2, 2], &db).unwrap(),
            ],
            shared: [
                QMat::new("sg", 0, &[2, 2], &z4).unwrap(),
                QMat::new("su", 0, &[2, 2], &db).unwrap(),
                QMat::new("sd", 0, &[2, 2], &db).unwrap(),
            ],
            shared_gate: QMat::new("sgt", 0, &[1, 2], &z2).unwrap(),
        };
        let out = qmat_moe(&c, &mq, &[1.0, 0.0]).unwrap();
        assert!((out[0] - 5.284_782_4).abs() < 1e-5 && out[1] == 0.0);
        no(qmat_moe(&c, &mq, &[f32::NAN, 0.0]), "non-finite");
    }
}
