#![cfg(feature = "realizar")]
//! Integration tests for Qwen4 QSA layer 3 partial RoPE autograd op (#8892, G9 S8a).

use entrenar::transformer::qwen4_qsa_ops::partial_rope_tensor;
use entrenar::Tensor;
use ndarray::Array1;

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn loss_dot(out: &Tensor, w: &[f32]) -> f32 {
    out.data().iter().zip(w).map(|(&y, &wi)| y * wi).sum()
}

fn backward_with_weights(out: &Tensor, w: &[f32]) {
    out.accumulate_grad(Array1::from(w.to_vec()));
    if let Some(op) = out.backward_op() {
        op.backward();
    }
}

fn fd_grad(data: &[f32], w: &[f32], eps: f32, f: impl Fn(&[f32]) -> Tensor) -> Vec<f32> {
    let mut g = Vec::with_capacity(data.len());
    let mut buf = data.to_vec();
    for i in 0..data.len() {
        let orig = buf[i];
        buf[i] = orig + eps;
        let lp = loss_dot(&f(&buf), w);
        buf[i] = orig - eps;
        let lm = loss_dot(&f(&buf), w);
        buf[i] = orig;
        g.push((lp - lm) / (2.0 * eps));
    }
    g
}

#[test]
fn partial_rope_fd_and_bit_exact_unrotated() {
    let (seq, n_heads, head_dim, rotary_dim) = (3, 2, 8, 2);
    let x_data: Vec<f32> =
        (0..seq * n_heads * head_dim).map(|i| ((i as f32) * 0.13 - 1.2).sin()).collect();
    let w: Vec<f32> =
        (0..seq * n_heads * head_dim).map(|i| ((i as f32) * 0.27 + 0.4).cos()).collect();

    let x = Tensor::from_vec(x_data.clone(), true);
    let out = partial_rope_tensor(&x, seq, n_heads, head_dim, rotary_dim, 10_000.0, 1).unwrap();

    // Verify non-rotated channels (rotary_dim..head_dim) are bit-exact in forward.
    let out_data = out.data().to_vec();
    for t in 0..seq {
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for d in rotary_dim..head_dim {
                assert_eq!(out_data[base + d].to_bits(), x_data[base + d].to_bits());
            }
        }
    }

    backward_with_weights(&out, &w);
    let analytic = x.grad().unwrap().to_vec();

    // Verify non-rotated channels are bit-exact in backward.
    for t in 0..seq {
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for d in rotary_dim..head_dim {
                assert_eq!(analytic[base + d].to_bits(), w[base + d].to_bits());
            }
        }
    }

    let numeric = fd_grad(&x_data, &w, 1e-3, |buf| {
        let xt = Tensor::from_vec(buf.to_vec(), false);
        partial_rope_tensor(&xt, seq, n_heads, head_dim, rotary_dim, 10_000.0, 1).unwrap()
    });
    let cos = cosine_sim(&analytic, &numeric);
    assert!(cos >= 0.99, "partial_rope cos={cos}");
    let neg: Vec<f32> = analytic.iter().map(|v| -v).collect();
    assert!(cosine_sim(&neg, &numeric) < 0.5);
}

#[test]
fn refusal_checks() {
    let x = Tensor::from_vec(vec![0.0; 8], false);
    assert!(partial_rope_tensor(&x, 1, 1, 8, 3, 10_000.0, 0).is_err());
    assert!(partial_rope_tensor(&x, 1, 1, 8, 10, 10_000.0, 0).is_err());
    let x_nan = Tensor::from_vec(vec![f32::NAN; 8], false);
    assert!(partial_rope_tensor(&x_nan, 1, 1, 8, 2, 10_000.0, 0).is_err());
}
