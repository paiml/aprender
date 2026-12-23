//! Normalization correctness tests — verifies RMSNorm and LayerNorm
//! against reference implementations.
//!
//! Batuta: NR-14 (Normalization Layer Correctness)

use super::{layer_norm, LayerNormBackward};
use crate::autograd::{backward, BackwardOp, Tensor};
use ndarray::Array1;
use std::cell::RefCell;
use std::rc::Rc;

/// Reference LayerNorm (f64 precision)
fn reference_layer_norm_f64(x: &[f32], gamma: &[f32], beta: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f64;
    let x_f64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let mean: f64 = x_f64.iter().sum::<f64>() / n;
    let variance: f64 = x_f64.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let std = (variance + f64::from(eps)).sqrt();
    x_f64
        .iter()
        .enumerate()
        .map(|(i, &v)| ((v - mean) / std * f64::from(gamma[i]) + f64::from(beta[i])) as f32)
        .collect()
}

#[test]
fn norm_test_matches_reference() {
    let x_data = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0];
    let gamma_data = vec![1.0_f32; 5];
    let beta_data = vec![0.0_f32; 5];
    let eps = 1e-5;
    let reference = reference_layer_norm_f64(&x_data, &gamma_data, &beta_data, eps);
    let x = Tensor::from_vec(x_data, false);
    let gamma = Tensor::from_vec(gamma_data, false);
    let beta = Tensor::from_vec(beta_data, false);
    let result = layer_norm(&x, &gamma, &beta, eps);
    for (i, (&actual, &expected)) in result.data().iter().zip(reference.iter()).enumerate() {
        let diff = (actual - expected).abs();
        assert!(diff < 1e-5, "Correctness[{i}]: actual={actual}, ref={expected}, diff={diff}");
    }
}

#[test]
fn norm_test_mean_zero() {
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], false);
    let gamma = Tensor::from_vec(vec![1.0; 5], false);
    let beta = Tensor::from_vec(vec![0.0; 5], false);
    let result = layer_norm(&x, &gamma, &beta, 1e-5);
    let mean: f32 = result.data().iter().sum::<f32>() / result.len() as f32;
    assert!(mean.abs() < 1e-5, "Output mean should be ~0, got {mean}");
}

#[test]
fn norm_test_variance_one() {
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], false);
    let gamma = Tensor::from_vec(vec![1.0; 5], false);
    let beta = Tensor::from_vec(vec![0.0; 5], false);
    let result = layer_norm(&x, &gamma, &beta, 1e-5);
    let mean: f32 = result.data().iter().sum::<f32>() / result.len() as f32;
    let variance: f32 =
        result.data().iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / result.len() as f32;
    assert!((variance - 1.0).abs() < 1e-4, "Output variance should be ~1, got {variance}");
}

fn ln_loss(x: &[f32], gamma: &[f32], beta: &[f32], weights: &[f32], eps: f32) -> f64 {
    let t = |v: &[f32]| Tensor::from_vec(v.to_vec(), false);
    let y = layer_norm(&t(x), &t(gamma), &t(beta), eps);
    y.data().iter().zip(weights).map(|(&yi, &wi)| f64::from(yi) * f64::from(wi)).sum()
}

fn fd_slice(f: impl Fn(&[f32]) -> f64, point: &[f32], step: f32) -> Vec<f64> {
    (0..point.len())
        .map(|i| {
            let (mut hi, mut lo) = (point.to_vec(), point.to_vec());
            hi[i] += step;
            lo[i] -= step;
            (f(&hi) - f(&lo)) / (2.0 * f64::from(step))
        })
        .collect()
}

fn assert_grad_close(label: &str, actual: &Array1<f32>, expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!((f64::from(got) - want).abs() < tol, "{label}[{i}]: got={got}, want={want}");
    }
}

#[test]
fn norm_test_single_x_broadcast_params_grads_and_fd() {
    let (x_data, g_data, b_data) = ([3.0_f32], [2.0_f32, -4.0], [0.5_f32, -1.5]);
    let (weights, eps, step) = ([1.0_f32, 2.0], 1e-5_f32, 1.0_f32 / 64.0);
    let t = |v: &[f32]| Tensor::from_vec(v.to_vec(), true);
    let (x, gamma, beta) = (t(&x_data), t(&g_data), t(&b_data));
    let mut y = layer_norm(&x, &gamma, &beta, eps);
    assert_eq!(y.len(), 2);
    backward(&mut y, Some(Array1::from(weights.to_vec())));

    let b_grad = beta.grad().expect("beta grad");
    let g_grad = gamma.grad().expect("gamma grad");
    let x_grad = x.grad().expect("x grad");
    assert_grad_close("beta exact", &b_grad, &[1.0, 2.0], 1e-6);
    assert_grad_close("gamma exact", &g_grad, &[0.0, 0.0], 1e-6);
    assert_grad_close("x exact", &x_grad, &[0.0], 1e-6);

    let fd_b = fd_slice(|b| ln_loss(&x_data, &g_data, b, &weights, eps), &b_data, step);
    let fd_g = fd_slice(|g| ln_loss(&x_data, g, &b_data, &weights, eps), &g_data, step);
    let fd_x = fd_slice(|xv| ln_loss(xv, &g_data, &b_data, &weights, eps), &x_data, step);
    assert_grad_close("beta fd", &b_grad, &fd_b, 1e-4);
    assert_grad_close("gamma fd", &g_grad, &fd_g, 1e-4);
    assert_grad_close("x fd", &x_grad, &fd_x, 1e-4);
}

#[test]
fn norm_test_single_x_mixed_and_nonzero_norm_backward() {
    let t = |v: &[f32]| Tensor::from_vec(v.to_vec(), true);
    let (x1, g1, b1) = (t(&[3.0]), t(&[2.0, -4.0]), t(&[0.5]));
    let mut y1 = layer_norm(&x1, &g1, &b1, 1e-5);
    backward(&mut y1, Some(Array1::from(vec![1.0_f32, 2.0])));
    assert_grad_close("mixed beta", &b1.grad().expect("b1"), &[3.0], 1e-6);
    assert_grad_close("mixed gamma", &g1.grad().expect("g1"), &[0.0, 0.0], 1e-6);
    assert_grad_close("mixed x", &x1.grad().expect("x1"), &[0.0], 1e-6);

    let (x2, g2, b2) = (t(&[3.0]), t(&[2.0, 5.0]), t(&[0.0, 0.0]));
    let op = LayerNormBackward {
        x: x2.clone(),
        gamma: g2.clone(),
        beta: b2.clone(),
        normalized: Array1::from(vec![0.5_f32]),
        stds: vec![2.0],
        row_len: 1,
        result_grad: Rc::new(RefCell::new(Some(Array1::from(vec![1.0_f32, 2.0])))),
    };
    op.backward();
    assert_grad_close("bwd beta", &b2.grad().expect("b2"), &[1.0, 2.0], 1e-6);
    assert_grad_close("bwd gamma", &g2.grad().expect("g2"), &[0.5, 1.0], 1e-6);
    assert_grad_close("bwd x", &x2.grad().expect("x2"), &[-1.5], 1e-6);
}
