//! Finite-difference gradient check for the LoRA q and v adapters (#8633, B1).
//!
//! Geometry is the Qwen2.5-0.5B attention block: hidden 896, `q_proj` 896 to 896,
//! `v_proj` 896 to 128 (grouped-query attention). The analytic gradient that the
//! autograd backward writes to `lora_a` and `lora_b` is compared with a central
//! difference of the loss, on sampled coordinates, at `lora_scale` 1.0 and 2.0.
//!
//! `lora_b` is zero at init, so `dL/dA` is identically zero there. `lora_b` is set
//! to a deterministic non-zero value so both gradients are exercised.

use crate::lora::LoRALayer;
use crate::Tensor;

const HIDDEN: usize = 896;
const RANK: usize = 16;
const SAMPLES: usize = 24;
/// The loss is multilinear in (A, B), so a central difference is exact in exact
/// arithmetic for any step. A larger step only lowers the f32 rounding error of the
/// loss (about 1e-5 absolute) divided by 2 * EPS.
const EPS: f32 = 1e-1;
/// Error bound relative to the largest gradient entry of the same matrix.
/// Measured worst case on this geometry was 1.18e-4 (run on the #8633 branch, 2026-12-12).
const TOL: f32 = 1e-3;

#[derive(Clone, Copy)]
enum Param {
    A,
    B,
}

fn pseudo(n: usize, seed: f32, amplitude: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * 0.37 + seed).sin() * amplitude).collect()
}

fn build(d_out: usize, alpha: f32) -> LoRALayer {
    let base = Tensor::from_vec(pseudo(d_out * HIDDEN, 0.1, 0.02), false);
    let mut layer = LoRALayer::new(base, d_out, HIDDEN, RANK, alpha);
    *layer.lora_b_mut().data_mut() = ndarray::Array1::from(pseudo(d_out * RANK, 0.7, 0.05));
    layer
}

fn get(layer: &LoRALayer, p: Param, i: usize) -> f32 {
    match p {
        Param::A => layer.lora_a().data()[i],
        Param::B => layer.lora_b().data()[i],
    }
}

fn set(layer: &mut LoRALayer, p: Param, i: usize, value: f32) {
    match p {
        Param::A => layer.lora_a_mut().data_mut()[i] = value,
        Param::B => layer.lora_b_mut().data_mut()[i] = value,
    }
}

/// `L = sum_i c_i * y_i`, so `dL/dy = c`. Accumulated in f64 to keep rounding out of the difference.
fn loss(layer: &LoRALayer, x: &Tensor, c: &[f32]) -> f32 {
    let y = layer.forward(x);
    let values = y.data();
    values.iter().zip(c).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32
}

/// Autograd gradients of `L` with respect to `lora_a` and `lora_b`.
fn analytic(layer: &LoRALayer, x: &Tensor, c: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let y = layer.forward(x);
    y.set_grad(ndarray::Array1::from(c.to_vec()));
    if let Some(op) = y.backward_op() {
        op.backward();
    }
    let ga: Vec<f32> = layer.lora_a().grad().expect("lora_a gradient").iter().copied().collect();
    let gb: Vec<f32> = layer.lora_b().grad().expect("lora_b gradient").iter().copied().collect();
    (ga, gb)
}

/// Worst relative error between analytic and central-difference gradients over sampled coordinates.
fn worst_relative_error(d_out: usize, alpha: f32, label: &str) -> f32 {
    let mut layer = build(d_out, alpha);
    let x = Tensor::from_vec(pseudo(HIDDEN, 1.3, 1.0), false);
    let c = pseudo(d_out, 2.1, 1.0);
    let (grad_a, grad_b) = analytic(&layer, &x, &c);

    let mut worst = 0.0_f32;
    for (p, grads, n) in [(Param::A, &grad_a, RANK * HIDDEN), (Param::B, &grad_b, d_out * RANK)] {
        let scale_max = grads.iter().fold(0.0_f32, |m, g| m.max(g.abs())).max(1e-6);
        for k in 0..SAMPLES {
            let i = (k * 2_654_435_761_usize + 12_345) % n;
            let original = get(&layer, p, i);
            set(&mut layer, p, i, original + EPS);
            let plus = loss(&layer, &x, &c);
            set(&mut layer, p, i, original - EPS);
            let minus = loss(&layer, &x, &c);
            set(&mut layer, p, i, original);

            let numeric = (plus - minus) / (2.0 * EPS);
            let analytic_value = grads[i];
            let rel = (analytic_value - numeric).abs() / scale_max;
            eprintln!(
                "[FD-8633] {label} {} idx={i} analytic={analytic_value:.6e} numeric={numeric:.6e} rel={rel:.3e}",
                if matches!(p, Param::A) { "A" } else { "B" }
            );
            worst = worst.max(rel);
        }
    }
    eprintln!("[FD-8633] {label} alpha={alpha} worst_rel={worst:.3e} (TOL {TOL:.0e})");
    worst
}

fn assert_gradients_match(scale: f32) {
    let alpha = RANK as f32 * scale;
    let q = worst_relative_error(HIDDEN, alpha, "q_proj 896->896");
    let v = worst_relative_error(128, alpha, "v_proj 896->128");
    assert!(q < TOL, "q_proj gradient disagrees with finite differences: rel={q:.3e}");
    assert!(v < TOL, "v_proj gradient disagrees with finite differences: rel={v:.3e}");
}

#[test]
fn fd_gradient_q_v_lora_scale_1_0() {
    assert_gradients_match(1.0);
}

#[test]
fn fd_gradient_q_v_lora_scale_2_0() {
    assert_gradients_match(2.0);
}

fn fd_check(g: &[f32], eps: f32, mut f: impl FnMut(usize, f32) -> f32) -> f32 {
    let sm = g.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    assert!(sm > 1e-4, "grad too small: {sm:.3e}");
    (0..SAMPLES).fold(0.0_f32, |w, k| {
        let i = (k * 2_654_435_761_usize + 12_345) % g.len();
        w.max((g[i] - (f(i, eps) - f(i, -eps)) / (2.0 * eps)).abs() / sm)
    })
}

fn fd_lora(l: &mut LoRALayer, eps: f32, f: impl Fn(&LoRALayer) -> f32) -> f32 {
    let mut w = 0.0_f32;
    for (p, t) in [(Param::A, l.lora_a().clone()), (Param::B, l.lora_b().clone())] {
        w = w.max(fd_check(&t.grad().expect("g").to_vec(), eps, |i, dv| {
            let ov = get(l, p, i);
            set(l, p, i, ov + dv);
            let v = f(l);
            set(l, p, i, ov);
            v
        }));
    }
    w
}

#[test]
fn fd_gradient_k_o_lora_scale_1_and_2() {
    use crate::transformer::{MultiHeadAttention, TransformerConfig};
    let mut cfg = TransformerConfig::tiny();
    (cfg.hidden_size, cfg.num_attention_heads, cfg.num_kv_heads, cfg.use_bias) =
        (HIDDEN, 14, 2, true);
    let mut attn = MultiHeadAttention::new(&cfg);
    for (w, f) in [(&mut attn.w_q, 3.0), (&mut attn.w_v, 20.0), (&mut attn.w_o, 20.0)] {
        *w.data_mut() *= f;
    }
    let c = pseudo(3 * HIDDEN, 2.1, 1.0);
    let d = |t: &Tensor, kl: &LoRALayer, ol: &LoRALayer| -> f32 {
        let y = attn.forward_with_lora_adapters(t, 3, [None, Some(kl), None, Some(ol)]);
        y.data().iter().zip(&c).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32
    };
    for s in [1.0_f32, 2.0] {
        let (mut k, mut o) = (build(128, RANK as f32 * s), build(HIDDEN, RANK as f32 * s));
        *k.lora_b_mut().data_mut() *= 3.5;
        let mut z = Tensor::from_vec(pseudo(3 * HIDDEN, 1.3, 1.0), true);
        let x = crate::autograd::ops::scale(&z, 1.0);
        let y = attn.forward_with_lora_adapters(&x, 3, [None, Some(&k), None, Some(&o)]);
        y.set_grad(ndarray::Array1::from(c.clone()));
        y.backward_op().expect("backward").backward();
        let (ke, oe) =
            (fd_lora(&mut k, EPS * 0.5, |l| d(&x, l, &o)), fd_lora(&mut o, EPS, |l| d(&x, &k, l)));
        let ze = fd_check(&z.grad().expect("gz").to_vec(), EPS, |i, dv| {
            let ov = z.data()[i];
            z.data_mut()[i] = ov + dv;
            let v = d(&crate::autograd::ops::scale(&z, 1.0), &k, &o);
            z.data_mut()[i] = ov;
            v
        });
        assert!(ke < TOL && oe < TOL && ze < TOL, "scale={s}: k={ke:.3e} o={oe:.3e} z={ze:.3e}");
    }
}
