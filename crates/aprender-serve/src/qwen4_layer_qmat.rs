//! Quantized HC and MoE ops over [`QMat`] / [`QExperts`] (QWEN4-001, #8079 S3a-2a).

use crate::gguf::{forward_qwen35::silu, ops::rms_norm};
use crate::qwen4_exp_attn::{ensure, ensure_finite, sigmoid, HcOut, HcShape, OpResult};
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

/// Quantized hyper-connection stream mix for one token (`streams`: `[count * hidden]`).
pub fn qmat_hc_mix(w: &HcQWeights<'_>, s: &HcShape, x: &[f32]) -> OpResult<HcOut> {
    let (h, c, ch) = (s.hidden, s.count, mul(s.count, s.hidden)?);
    ok(
        "eps",
        ch > 0 && s.lowrank > 0 && s.eps.is_finite() && s.eps > 0.0,
    )?;
    sl("streams", x, ch)?;
    sl("hc_norm", w.norm, ch)?;
    let (mut xn, mut mixed) = (Vec::with_capacity(ch), vec![0.0; h]);
    for (a, b) in x.chunks_exact(h).zip(w.norm.chunks_exact(h)) {
        xn.extend(rms_norm(a, b, s.eps));
    }
    let di_r = s.lowrank.checked_add(c).ok_or("hc overflow")?;
    let di = mv("hc_down_inject", w.down_inject, di_r, ch, &xn)?;
    let cf = c as f32;
    let low: Vec<_> = di[..s.lowrank].iter().map(|v| silu(v / cf)).collect();
    let mix = mv("hc_up", w.up, ch, s.lowrank, &low)?;
    (0..ch).for_each(|i| mixed[i % h] += sigmoid(mix[i]) * xn[i] / cf);
    let inj = &di[s.lowrank..];
    let inject = inj.iter().map(|v| 2.0 * sigmoid(v / cf)).collect();
    Ok(HcOut { mixed, inject })
}

fn swiglu(w: [QMat<'_>; 3], x: &[f32], s: f32, out: &mut [f32]) -> OpResult<()> {
    let (g, u) = (w[0].matvec(x)?, w[1].matvec(x)?);
    let m: Vec<_> = g.into_iter().zip(u).map(|(a, b)| silu(a) * b).collect();
    let d = w[2].matvec(&m)?;
    out.iter_mut().zip(d).for_each(|(o, v)| *o += s * v);
    Ok(())
}

/// Quantized top-k MoE plus sigmoid-gated shared expert over [`QMat`] / [`QExperts`].
pub fn qmat_moe(cfg: &LayerConfig, w: &MoeQWeights<'_>, x: &[f32]) -> OpResult<Vec<f32>> {
    let (h, f, n) = (cfg.attn.indexer.hidden, cfg.expert_ffn, cfg.num_experts);
    ok("moe dims", h > 0 && f > 0)?;
    ok("top_k", (1..=n).contains(&cfg.top_k))?;
    sl("x", x, h)?;
    for (i, (r, c)) in [(f, h), (f, h), (h, f)].into_iter().enumerate() {
        let (ex, e0, s0) = (w.experts[i], w.experts[i].expert(0)?, w.shared[i]);
        let e_ok = ex.experts() == n && (e0.rows(), e0.cols()) == (r, c);
        ok("ffn_exps", e_ok)?;
        ok("ffn_shexp", (s0.rows(), s0.cols()) == (r, c))?;
    }
    let logits = mv("ffn_gate_inp", w.router, n, h, x)?;
    let r = route_top_k(&logits, cfg.top_k, true, TieBreakOrder::LowestIndex);
    let (mut out, ex) = (vec![0.0; h], &w.experts);
    for (id, wt) in r.map_err(|e| format!("moe router: {e}"))? {
        let e = [ex[0].expert(id)?, ex[1].expert(id)?, ex[2].expert(id)?];
        swiglu(e, x, wt, &mut out)?;
    }
    let sg = mv("ffn_gate_inp_shexp", w.shared_gate, 1, h, x)?;
    swiglu(w.shared, x, sigmoid(sg[0]), &mut out)?;
    ensure_finite("moe out", &out).map(|()| out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::{dequantize_q4_k_to_f32, quantize_q4_k};
    use crate::qwen4_layer_cpu::{hc_mix, moe, tests::*};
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
}
