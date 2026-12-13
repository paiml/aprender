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

fn check_fd_samples(
    layer: &mut LoRALayer,
    d_out: usize,
    eps: f32,
    label: &str,
    eval: impl Fn(&LoRALayer) -> f32,
) -> f32 {
    let g = |t: &Tensor| t.grad().expect("grad").iter().copied().collect::<Vec<f32>>();
    let (ga, gb, mut worst) = (g(layer.lora_a()), g(layer.lora_b()), 0.0_f32);
    for (p, grads, n) in [(Param::A, &ga, RANK * HIDDEN), (Param::B, &gb, d_out * RANK)] {
        let scale_max = grads.iter().fold(0.0_f32, |m, g| m.max(g.abs()));
        assert!(scale_max > 1e-4, "{label} gradient vacuously small: {scale_max:.3e}");
        for k in 0..SAMPLES {
            let i = (k * 2_654_435_761_usize + 12_345) % n;
            let orig = get(layer, p, i);
            set(layer, p, i, orig + eps);
            let plus = eval(layer);
            set(layer, p, i, orig - eps);
            let minus = eval(layer);
            set(layer, p, i, orig);
            worst = worst.max((grads[i] - (plus - minus) / (2.0 * eps)).abs() / scale_max);
        }
    }
    eprintln!("[FD-8634] {label} worst_rel={worst:.3e} (TOL {TOL:.0e})");
    worst
}

fn worst_relative_error(d_out: usize, alpha: f32, label: &str) -> f32 {
    let mut layer = build(d_out, alpha);
    let (x, c) = (Tensor::from_vec(pseudo(HIDDEN, 1.3, 1.0), false), pseudo(d_out, 2.1, 1.0));
    let _ = analytic(&layer, &x, &c);
    check_fd_samples(&mut layer, d_out, EPS, label, |l| loss(l, &x, &c))
}

fn assert_gradients_match(scale: f32) {
    let alpha = RANK as f32 * scale;
    let q = worst_relative_error(HIDDEN, alpha, "q_proj 896->896");
    let v = worst_relative_error(128, alpha, "v_proj 896->128");
    assert!(q < TOL, "q_proj gradient disagrees with finite differences: rel={q:.3e}");
    assert!(v < TOL, "v_proj gradient disagrees with finite differences: rel={v:.3e}");
}

fn assert_ko_gradients_match(scale: f32) {
    use crate::transformer::{MultiHeadAttention, TransformerConfig};
    let (seq_len, kv_dim, alpha) = (3usize, 128usize, RANK as f32 * scale);
    let cfg = TransformerConfig {
        hidden_size: HIDDEN,
        num_attention_heads: 14,
        num_kv_heads: 2,
        num_hidden_layers: 1,
        rope_theta: 1_000_000.0,
        use_bias: true,
        ..TransformerConfig::tiny()
    };
    let pw = |n: usize, s: f32, a: f32| {
        Tensor::from_vec((0..n).map(|i| ((i as f32) * 0.61 + s).sin() * a).collect(), false)
    };
    let mut attn = MultiHeadAttention::new(&cfg);
    attn.w_q = pw(HIDDEN * HIDDEN, 0.1, 0.22);
    attn.w_k = pw(kv_dim * HIDDEN, 0.2, 0.02);
    attn.w_v = pw(kv_dim * HIDDEN, 0.3, 0.2);
    attn.w_o = pw(HIDDEN * HIDDEN, 0.4, 0.2);
    let mut k_lora = build(kv_dim, alpha);
    *k_lora.lora_a_mut().data_mut() = ndarray::Array1::from(pseudo(RANK * HIDDEN, 0.3, 0.03));
    *k_lora.lora_b_mut().data_mut() = ndarray::Array1::from(pseudo(kv_dim * RANK, 0.7, 0.35));
    let mut o_lora = build(HIDDEN, alpha);
    let (x, c) = (
        Tensor::from_vec(pseudo(seq_len * HIDDEN, 1.3, 1.0), false),
        pseudo(seq_len * HIDDEN, 2.1, 1.0),
    );
    let dot = |y: Tensor| {
        y.data().iter().zip(&c).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32
    };
    let y =
        attn.forward_with_lora_adapters(&x, seq_len, [None, Some(&k_lora), None, Some(&o_lora)]);
    y.set_grad(ndarray::Array1::from(c.clone()));
    y.backward_op().expect("backward").backward();
    let k_err = check_fd_samples(&mut k_lora, kv_dim, 5e-2 / scale, "k_proj 896->128", |l| {
        dot(attn.forward_with_lora_adapters(&x, seq_len, [None, Some(l), None, Some(&o_lora)]))
    });
    let o_err = check_fd_samples(&mut o_lora, HIDDEN, EPS, "o_proj 896->896", |l| {
        dot(attn.forward_with_lora_adapters(&x, seq_len, [None, Some(&k_lora), None, Some(l)]))
    });
    assert!(k_err < TOL && o_err < TOL, "FD mismatch: k={k_err:.3e} o={o_err:.3e}");
}

#[test]
fn fd_gradient_q_v_lora_scale_1_0() {
    assert_gradients_match(1.0);
}
#[test]
fn fd_gradient_q_v_lora_scale_2_0() {
    assert_gradients_match(2.0);
}
#[test]
fn fd_gradient_k_o_lora_scale_1_0() {
    assert_ko_gradients_match(1.0);
}
#[test]
fn fd_gradient_k_o_lora_scale_2_0() {
    assert_ko_gradients_match(2.0);
}
