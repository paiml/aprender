//! `layer_step` against (1) hand-computed literals and (2) a straight-line `f64`
//! reading of llama.cpp `qwen4exp.cpp` @ 0a59041a37 that calls none of the ops
//! under test. The per-op oracle dump does not exist yet (P1 gap).

use super::*;
use crate::qwen4_exp_attn::IndexerShape;
use crate::qwen4_parity::{compute_layer_parity, evaluate_per_op_parity, QWEN4_CPU_OP_VS_GOLDEN};
use std::collections::HashMap;

const SEQ: usize = 4;

pub(crate) struct Fx {
    cfg: LayerConfig,
    pub(crate) t: HashMap<&'static str, Vec<f32>>,
}

/// `(name, len, mean, half-range)` of every tensor.
fn table(c: &LayerConfig) -> Vec<(&'static str, usize, f32, f32)> {
    let (a, d, h) = (&c.attn, &c.gdn, c.attn.indexer.hidden);
    let (ch, hd, ih) = (c.hc_count * h, a.head_dim, a.indexer.head_dim);
    let (rows, ff) = (d.qkv_rows(), c.expert_ffn * h);
    vec![
        ("a_norm", ch, 1.0, 0.4),
        ("a_di", (c.hc_lowrank + c.hc_count) * ch, 0.0, 1.0),
        ("a_up", c.hc_lowrank * ch, 0.0, 1.0),
        ("f_norm", ch, 1.0, 0.4),
        ("f_di", (c.hc_lowrank + c.hc_count) * ch, 0.0, 1.0),
        ("f_up", c.hc_lowrank * ch, 0.0, 1.0),
        ("qkvz", (rows + d.v_rows()) * h, 0.0, 1.0),
        ("ba", 2 * d.num_v_heads * h, 0.0, 1.0),
        ("dt", d.num_v_heads, -1.0, 0.5),
        ("ssm_a", d.num_v_heads, -0.5, 0.3),
        ("conv", rows * d.conv_kernel, 0.0, 1.0),
        ("ssm_norm", d.head_v_dim, 1.0, 0.4),
        ("ssm_out", h * d.v_rows(), 0.0, 1.0),
        ("q", a.n_heads * hd * 2 * h, 0.0, 1.0),
        ("k", a.n_kv * hd * h, 0.0, 1.0),
        ("v", a.n_kv * hd * h, 0.0, 1.0),
        ("o", a.n_heads * hd * h, 0.0, 1.0),
        ("qn", hd, 1.0, 0.4),
        ("kn", hd, 1.0, 0.4),
        ("iqk", (a.indexer.n_heads + 1) * ih * h, 0.0, 1.0),
        ("iqn", ih, 1.0, 0.4),
        ("ikn", ih, 1.0, 0.4),
        ("router", c.num_experts * h, 0.0, 1.0),
        ("eg", c.num_experts * ff, 0.0, 1.0),
        ("eu", c.num_experts * ff, 0.0, 1.0),
        ("ed", c.num_experts * ff, 0.0, 1.0),
        ("sg", ff, 0.0, 1.0),
        ("su", ff, 0.0, 1.0),
        ("sd", ff, 0.0, 1.0),
        ("sgate", h, 0.0, 1.0),
    ]
}

fn lcg(n: usize, seed: &mut u64, mean: f32, half: f32) -> Vec<f32> {
    let mut next = || {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    (0..n).map(|_| mean + half * next()).collect()
}

impl Fx {
    /// `scale` 0.0 gives the all-mean (hand-computable) weights.
    pub(crate) fn new(cfg: LayerConfig, scale: f32) -> Self {
        let mut seed = 8079;
        let t = table(&cfg)
            .into_iter()
            .map(|(k, n, m, r)| (k, lcg(n, &mut seed, m, r * scale)))
            .collect();
        Self { cfg, t }
    }
    pub(crate) fn weights(&self, qsa: bool) -> LayerWeights<'_> {
        let g = |k| &self.t[k][..];
        let hc = |norm, down_inject, up| HcWeights {
            norm,
            down_inject,
            up,
        };
        let mixer = if qsa {
            Mixer::Qsa(AttentionParams {
                q_proj: g("q"),
                k_proj: g("k"),
                v_proj: g("v"),
                o_proj: g("o"),
                q_norm: g("qn"),
                k_norm: g("kn"),
                indexer: IndexerParams {
                    qk_proj: g("iqk"),
                    q_norm: g("iqn"),
                    k_norm: g("ikn"),
                },
            })
        } else {
            Mixer::Gdn(GdnWeights {
                qkv_gate: g("qkvz"),
                beta_alpha: g("ba"),
                dt_bias: g("dt"),
                a: g("ssm_a"),
                conv: g("conv"),
                norm: g("ssm_norm"),
                out: g("ssm_out"),
            })
        };
        LayerWeights {
            hc_attn: hc(g("a_norm"), g("a_di"), g("a_up")),
            mixer,
            hc_ffn: hc(g("f_norm"), g("f_di"), g("f_up")),
            moe: MoeWeights {
                router: g("router"),
                experts: [g("eg"), g("eu"), g("ed")],
                shared: [g("sg"), g("su"), g("sd")],
                shared_gate: g("sgate"),
            },
            has_ple: false,
        }
    }
    fn inputs(&self) -> Vec<Vec<f32>> {
        let n = self.cfg.hc_count * self.cfg.attn.indexer.hidden;
        (0..SEQ)
            .map(|t| lcg(n, &mut (t as u64 + 1), 0.2, 1.0))
            .collect()
    }
    fn run(&self, qsa: bool) -> Vec<f32> {
        let w = self.weights(qsa);
        let mut st = LayerState::cold(&self.cfg, &w.mixer);
        let step = |x: &Vec<f32>| layer_step(&self.cfg, &w, &mut st, x).expect("step");
        self.inputs().iter().flat_map(step).collect()
    }
}

pub(crate) fn config(h: usize, gdn: [usize; 5], qsa: [usize; 4]) -> LayerConfig {
    let indexer = IndexerShape {
        hidden: h,
        n_heads: 2,
        head_dim: qsa[3],
        budget: 64,
        ratio: 2,
        eps: 1e-6,
    };
    LayerConfig {
        attn: AttentionShape {
            n_heads: qsa[0],
            n_kv: qsa[1],
            head_dim: qsa[2],
            indexer,
        },
        gdn: GdnDims {
            num_k_heads: gdn[0],
            num_v_heads: gdn[1],
            head_k_dim: gdn[2],
            head_v_dim: gdn[3],
            conv_kernel: gdn[4],
        },
        hc_count: 2,
        hc_lowrank: 3,
        rope_dim: qsa[3],
        rope_theta: 100.0,
        num_experts: 5,
        top_k: 2,
        expert_ffn: 3,
    }
}

fn tiny() -> Fx {
    Fx::new(config(4, [2, 4, 3, 2, 3], [2, 1, 6, 4]), 1.0)
}

#[test]
fn layer_step_refuses_non_finite_streams_before_state_changes() {
    let fx = tiny();
    let w = fx.weights(true);
    let mut st = LayerState::cold(&fx.cfg, &w.mixer);
    let before = format!("{st:?}");
    let mut x = fx.inputs()[0].clone();
    x[0] = f32::NAN;
    let err = layer_step(&fx.cfg, &w, &mut st, &x).expect_err("NaN stream must be refused");
    assert!(err.contains("non-finite"), "{err}");
    assert_eq!(
        format!("{st:?}"),
        before,
        "state changed on a refused input"
    );
}

// ---- f64 reading of qwen4exp.cpp -------------------------------------------

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn lin(w: &[f32], x: &[f64]) -> Vec<f64> {
    let dot = |r: &[f32]| r.iter().zip(x).map(|(a, b)| f64::from(*a) * b).sum();
    w.chunks(x.len()).map(dot).collect()
}
fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let s = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-6).sqrt();
    x.iter()
        .zip(w)
        .map(|(v, g)| v / s * f64::from(*g))
        .collect()
}

/// The reference, with one deliberate defect named by `bug` (`""` for none).
struct Ref<'a>(&'a Fx, &'a str);

impl Ref<'_> {
    fn w(&self, k: &str) -> &[f32] {
        &self.0.t[k]
    }
    fn mix(&self, p: [&str; 3], x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (c, h) = (self.0.cfg.hc_count, self.0.cfg.attn.indexer.hidden);
        let one = if self.1 == "norm_1_plus_w" { 1.0 } else { 0.0 };
        let g: Vec<f32> = self.w(p[0]).iter().map(|v| v + one).collect();
        let xn: Vec<f64> = (0..c)
            .flat_map(|s| rms(&x[s * h..(s + 1) * h], &g[s * h..(s + 1) * h]))
            .collect();
        let li: Vec<f64> = lin(self.w(p[1]), &xn)
            .iter()
            .map(|v| v / c as f64)
            .collect();
        let (lo, inj) = li.split_at(self.0.cfg.hc_lowrank);
        let gate = lin(
            self.w(p[2]),
            &lo.iter().map(|v| v * sig(*v)).collect::<Vec<_>>(),
        );
        let at = |j: usize| {
            (0..c)
                .map(|s| xn[s * h + j] * sig(gate[s * h + j]))
                .sum::<f64>()
        };
        let mixed = (0..h).map(|j| at(j) / c as f64).collect();
        (mixed, inj.iter().map(|v| 2.0 * sig(*v)).collect())
    }
    fn gdn(&self, xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let d = self.0.cfg.gdn;
        let (nk, nv, dk, dv, kn) = (
            d.num_k_heads,
            d.num_v_heads,
            d.head_k_dim,
            d.head_v_dim,
            d.conv_kernel,
        );
        let raw: Vec<Vec<f64>> = xs.iter().map(|x| lin(self.w("qkvz"), x)).collect();
        let mut s = vec![0f64; nv * dk * dv]; // [head][key][value]
        let mut out = vec![];
        for (t, x) in xs.iter().enumerate() {
            let y = |c: usize| {
                let tap = |j: usize| f64::from(self.w("conv")[c * kn + kn - 1 - j]);
                let v: f64 = (0..kn.min(t + 1)).map(|j| tap(j) * raw[t - j][c]).sum();
                v * sig(v)
            };
            let unit = |base: usize| -> Vec<f64> {
                let v: Vec<f64> = (0..dk).map(|i| y(base + i)).collect();
                let n = (v.iter().map(|a| a * a).sum::<f64>() + 1e-6).sqrt();
                v.iter().map(|a| a / n).collect()
            };
            let ba = lin(self.w("ba"), x);
            let (vo, zo) = (2 * nk * dk, 2 * nk * dk + nv * dv);
            let mut o = vec![];
            for hd in 0..nv {
                let kh = if self.1 == "grouped" {
                    hd / (nv / nk)
                } else {
                    hd % nk
                };
                let (q, k) = (unit(kh * dk), unit((nk + kh) * dk));
                let lg = ba[nv + hd] + f64::from(self.w("dt")[hd]);
                let keep = (lg.exp().ln_1p() * f64::from(self.w("ssm_a")[hd])).exp();
                let sh = &mut s[hd * dk * dv..(hd + 1) * dk * dv];
                sh.iter_mut()
                    .for_each(|e| *e *= if self.1 == "cold" { 0.0 } else { keep });
                let mut r = vec![];
                for j in 0..dv {
                    let seen: f64 = (0..dk).map(|i| sh[i * dv + j] * k[i]).sum();
                    let delta = (y(vo + hd * dv + j) - seen) * sig(ba[hd]);
                    (0..dk).for_each(|i| sh[i * dv + j] += k[i] * delta);
                    r.push(
                        (0..dk).map(|i| sh[i * dv + j] * q[i]).sum::<f64>() / (dk as f64).sqrt(),
                    );
                }
                let z = &raw[t][zo + hd * dv..];
                o.extend(
                    rms(&r, self.w("ssm_norm"))
                        .iter()
                        .zip(z)
                        .map(|(a, z)| a * sig(*z)),
                );
            }
            out.push(lin(self.w("ssm_out"), &o));
        }
        out
    }
    fn rope(&self, x: &mut [f64], pos: usize) {
        let n = self.0.cfg.rope_dim / 2;
        for i in 0..n {
            let th = pos as f64 / self.0.cfg.rope_theta.powf(i as f64 / n as f64);
            let (a, b) = (x[i], x[i + n]);
            x[i] = a * th.cos() - b * th.sin();
            x[i + n] = a * th.sin() + b * th.cos();
        }
    }
    /// Dense softmax in which a token the indexer drops has weight 0 (`Ref::keep`).
    fn qsa(&self, xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let (a, d) = (self.0.cfg.attn, self.0.cfg.attn.head_dim);
        let head = |w: &str, norm: Option<&str>, t: usize, at: usize| -> Vec<f64> {
            let v = lin(self.w(w), &xs[t])[at..at + d].to_vec();
            let Some(nm) = norm else { return v };
            let mut v = rms(&v, self.w(nm));
            self.rope(&mut v, t);
            v
        };
        let row = |t: usize| {
            let mut o = vec![];
            let (keep, _) = self.keep(xs, t);
            for hd in 0..a.n_heads {
                let kv = hd / (a.n_heads / a.n_kv) * d;
                let q = head("q", Some("qn"), t, 2 * hd * d);
                let gate = head("q", None, t, (2 * hd + 1) * d);
                let first = if self.1 == "cold" { t } else { 0 };
                let e: Vec<f64> = (first..=t)
                    .map(|j| {
                        let k = head("k", Some("kn"), j, kv);
                        let dot: f64 = q.iter().zip(&k).map(|(x, y)| x * y).sum();
                        f64::from(u8::from(keep[j])) * (dot / (d as f64).sqrt()).exp()
                    })
                    .collect();
                let z: f64 = e.iter().sum();
                for i in 0..d {
                    let m = |(n, p): (usize, &f64)| p / z * head("v", None, first + n, kv)[i];
                    o.push(e.iter().enumerate().map(m).sum::<f64>() * sig(gate[i]));
                }
            }
            lin(self.w("o"), &o)
        };
        (0..xs.len()).map(row).collect()
    }
    fn moe(&self, x: &[f64]) -> Vec<f64> {
        let (h, f, c) = (x.len(), self.0.cfg.expert_ffn, self.0.cfg);
        let ffn = |g: &[f32], u: &[f32], d: &[f32]| {
            let m: Vec<f64> = lin(g, x)
                .iter()
                .zip(lin(u, x))
                .map(|(g, u)| g * sig(*g) * u)
                .collect();
            lin(d, &m)
        };
        let p: Vec<f64> = lin(self.w("router"), x).iter().map(|v| v.exp()).collect();
        let mut ids: Vec<usize> = (0..c.num_experts).collect();
        ids.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
        let z: f64 = ids[..c.top_k].iter().map(|i| p[*i]).sum();
        let mut out = vec![0f64; h];
        for &i in &ids[..c.top_k] {
            let e = |k| &self.w(k)[i * f * h..(i + 1) * f * h];
            let y = ffn(e("eg"), e("eu"), e("ed"));
            out.iter_mut().zip(y).for_each(|(o, v)| *o += p[i] / z * v);
        }
        let on = if self.1 == "no_shared" {
            0.0
        } else {
            sig(lin(self.w("sgate"), x)[0])
        };
        let y = ffn(self.w("sg"), self.w("su"), self.w("sd"));
        out.iter_mut().zip(y).for_each(|(o, v)| *o += on * v);
        out
    }
    /// Adds `block` of the mixed streams into every stream of every token.
    fn sub(
        &self,
        xs: &mut [Vec<f64>],
        p: [&str; 3],
        gain: f64,
        block: impl Fn(&[Vec<f64>]) -> Vec<Vec<f64>>,
    ) {
        let (m, inj): (Vec<_>, Vec<_>) = xs.iter().map(|x| self.mix(p, x)).unzip();
        for ((x, y), inj) in xs.iter_mut().zip(block(&m)).zip(inj) {
            for (c, s) in x.chunks_mut(y.len()).enumerate() {
                s.iter_mut()
                    .zip(&y)
                    .for_each(|(s, y)| *s += gain * y * inj[c]);
            }
        }
    }
    fn run(&self, qsa: bool) -> Vec<f32> {
        self.run_on(qsa, &self.0.inputs())
    }
    fn run_on(&self, qsa: bool, xs: &[Vec<f32>]) -> Vec<f32> {
        let mut xs: Vec<Vec<f64>> = xs
            .iter()
            .map(|x| x.iter().map(|v| f64::from(*v)).collect())
            .collect();
        let gain = if self.1 == "mixer_x2" { 2.0 } else { 1.0 };
        let attn = |m: &[Vec<f64>]| if qsa { self.qsa(m) } else { self.gdn(m) };
        let ffn = |m: &[Vec<f64>]| m.iter().map(|x| self.moe(x)).collect();
        if self.1 == "ffn_first" {
            self.sub(&mut xs, ["f_norm", "f_di", "f_up"], 1.0, ffn);
            self.sub(&mut xs, ["a_norm", "a_di", "a_up"], gain, attn);
        } else {
            self.sub(&mut xs, ["a_norm", "a_di", "a_up"], gain, attn);
            self.sub(&mut xs, ["f_norm", "f_di", "f_up"], 1.0, ffn);
        }
        let k = if self.1 == "out_x2" { 2.0 } else { 1.0 };
        xs.concat().iter().map(|v| (k * v) as f32).collect()
    }
}

#[path = "qwen4_layer_sparse_tests.rs"]
mod sparse;

// ---- tests -------------------------------------------------------------------

#[test]
fn qwen4_layer_matches_the_graph_reading() {
    let fx = tiny();
    for (name, qsa) in [("gdn", false), ("qsa", true)] {
        let (want, got) = (Ref(&fx, "").run(qsa), fx.run(qsa));
        let r = evaluate_per_op_parity(&[(name, &want, &got)], &QWEN4_CPU_OP_VS_GOLDEN);
        let r = r.expect("finite");
        assert!(r.passed(), "{r:?}");
    }
}

/// Each defect must move the output by far more than the 1e-4 gate; `out_x2` is
/// the one a cosine gate cannot see.
#[test]
fn qwen4_layer_parity_catches_scale_order_and_state_defects() {
    let fx = tiny();
    let both = [
        "out_x2",
        "mixer_x2",
        "ffn_first",
        "norm_1_plus_w",
        "no_shared",
        "cold",
    ];
    for (qsa, bugs) in [
        (false, &[&both[..], &["grouped"]].concat()),
        (true, &both.to_vec()),
    ] {
        let got = fx.run(qsa);
        for bug in bugs {
            let m = compute_layer_parity(&Ref(&fx, bug).run(qsa), &got).expect("finite");
            assert!(m.rel_l2 > 1e-2, "{bug} qsa={qsa} passed unseen: {m:?}");
            assert!(*bug != "out_x2" || m.cosine > 0.999_999, "{m:?}");
        }
    }
}

/// hidden 2, two equal streams [3, 4], zero hc gates: mixed = rmsnorm([3,4]) / 2 =
/// [0.424264, 0.565685], inject = 1, MoE = 0 (zero weights). Projections are identity.
#[test]
fn qwen4_layer_matches_hand_computed_values() {
    let mut fx = Fx::new(config(2, [1, 1, 2, 2, 2], [1, 1, 2, 2]), 0.0);
    let id = [1.0, 0.0, 0.0, 1.0];
    let mut set = |k, v: Vec<f32>| fx.t.insert(k, v);
    set("qkvz", [&id[..], &id, &id, &[0.0; 4]].concat()); // q = k = v = x, gate 0
    set("conv", [0.0, 1.0].repeat(6)); // current token only
    set("ssm_out", id.to_vec());
    set("q", [&id[..], &[0.0; 4]].concat()); // gate 0
    for k in ["k", "v", "o"] {
        set(k, id.to_vec());
    }
    for (qsa, want) in [
        // silu(mixed) = [0.256469, 0.360775]; the state only scales v, the RMSNorm
        // removes it up to eps (mean square 0.0122459 + 1e-6, which is how the 1/sqrt(2)
        // scale shows): [0.819364, 1.152598], then * sigmoid(0).
        (false, [3.409_681, 4.576_299]),
        // one key, weight 1: v * sigmoid(0).
        (true, [3.212_132, 4.282_843]),
    ] {
        let w = fx.weights(qsa);
        let mut st = LayerState::cold(&fx.cfg, &w.mixer);
        let got = layer_step(&fx.cfg, &w, &mut st, &[3.0, 4.0, 3.0, 4.0]).expect("step");
        for (g, e) in got.iter().zip(want.repeat(2)) {
            assert!((g - e).abs() < 2e-6, "qsa={qsa} {got:?}");
        }
    }
}

#[test]
fn qwen4_layer_refuses_by_name_and_leaves_the_state_alone() {
    let fx = tiny();
    let x = &fx.inputs()[0];
    let refuse = |qsa: bool, cold: bool, edit: &dyn Fn(&mut LayerConfig, &mut LayerWeights<'_>)| {
        let (mut cfg, mut w) = (fx.cfg, fx.weights(qsa));
        let mut st = LayerState::cold(&cfg, &fx.weights(cold).mixer);
        edit(&mut cfg, &mut w);
        let before = format!("{st:?}");
        let err = layer_step(&cfg, &w, &mut st, x).expect_err("refused");
        assert_eq!(before, format!("{st:?}"), "{err}");
        err
    };
    assert!(refuse(false, false, &|_, w| w.has_ple = true).contains("PLE"));
    assert!(refuse(false, true, &|_, _| ()).contains("kind"));
    assert!(refuse(false, false, &|c, _| c.gdn.conv_kernel = 1).contains("conv_kernel"));
    assert!(refuse(true, true, &|c, _| c.top_k = 6).contains("top_k"));
    assert!(refuse(true, true, &|_, w| w.hc_ffn.up = &[]).contains("hc_up"));
    assert!(refuse(true, true, &|c, _| c.rope_dim = 3).contains("rope_dim"));
    assert!(refuse(false, false, &|_, w| w.moe.experts[2] = &[]).contains("ffn_exps"));
}

/// Router rows of `inf` give a non-finite logit for any finite input, so the MoE
/// refuses after the mixer has already advanced the state. The state must come back.
#[test]
fn qwen4_layer_router_refusal_rolls_the_state_back() {
    let fx = tiny();
    let x = &fx.inputs()[0];
    let inf = vec![f32::INFINITY; fx.cfg.num_experts * fx.cfg.attn.indexer.hidden];
    for qsa in [false, true] {
        let ok = fx.weights(qsa);
        let mut st = LayerState::cold(&fx.cfg, &ok.mixer);
        layer_step(&fx.cfg, &ok, &mut st, x).expect("warm step");
        let before = format!("{st:?}");
        let mut bad = fx.weights(qsa);
        bad.moe.router = inf.as_slice();
        let err = layer_step(&fx.cfg, &bad, &mut st, x).expect_err("router refused");
        assert!(err.contains("moe router"), "qsa={qsa} {err}");
        assert_eq!(before, format!("{st:?}"), "qsa={qsa}");
        // The rolled-back state still steps exactly as it did before the refusal.
        let again = layer_step(&fx.cfg, &ok, &mut st, x).expect("step after refusal");
        let mut clean = LayerState::cold(&fx.cfg, &ok.mixer);
        layer_step(&fx.cfg, &ok, &mut clean, x).expect("warm step");
        let fresh = layer_step(&fx.cfg, &ok, &mut clean, x).expect("second step");
        assert_eq!(again, fresh, "qsa={qsa}");
    }
}

#[test]
fn qwen4_layer_step_with_ple_runs_ple_before_attn_and_validates_output() {
    let fx = tiny();
    let x = &fx.inputs()[0];
    let mut w = fx.weights(false);
    w.has_ple = true;

    // Applying a PLE residual transform via layer_step_with_ple must match calling
    // layer_step on the already-transformed streams (proving PLE runs before hc_attn).
    let shifted: Vec<f32> = x.iter().map(|v| v + 0.25).collect();
    let mut st_ple = LayerState::cold(&fx.cfg, &w.mixer);
    let out_ple = layer_step_with_ple(
        &fx.cfg,
        &w,
        &mut st_ple,
        x,
        Some(|s: &[f32]| Ok(s.iter().map(|v| v + 0.25).collect())),
    )
    .expect("PLE layer_step_with_ple must succeed");

    let mut w_no_ple = fx.weights(false);
    w_no_ple.has_ple = false;
    let mut st_ref = LayerState::cold(&fx.cfg, &w_no_ple.mixer);
    let out_ref = layer_step(&fx.cfg, &w_no_ple, &mut st_ref, &shifted).expect("ref");
    assert_eq!(out_ple, out_ref);
    assert_eq!(format!("{st_ple:?}"), format!("{st_ref:?}"));

    // Unexpected PLE on non-PLE layer is refused before mutating state.
    let err_unexp = layer_step_with_ple(
        &fx.cfg,
        &w_no_ple,
        &mut st_ref,
        x,
        Some(|s: &[f32]| Ok(s.to_vec())),
    )
    .expect_err("non-PLE layer must reject PLE transform");
    assert!(err_unexp.contains("non-PLE"));

    // Wrong output length or non-finite PLE output is refused before mutating state.
    let before = format!("{st_ple:?}");
    let len_err = layer_step_with_ple(&fx.cfg, &w, &mut st_ple, x, Some(|_: &[f32]| Ok(vec![0.0])))
        .expect_err("wrong ple_out length");
    assert!(len_err.contains("ple_out"), "got {len_err}");
    let nan_err = layer_step_with_ple(
        &fx.cfg,
        &w,
        &mut st_ple,
        x,
        Some(|s: &[f32]| Ok(vec![f32::NAN; s.len()])),
    )
    .expect_err("NaN ple_out");
    assert!(nan_err.contains("ple_out"), "got {nan_err}");
    assert_eq!(before, format!("{st_ple:?}"));
}
