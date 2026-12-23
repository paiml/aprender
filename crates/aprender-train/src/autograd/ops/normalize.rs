//! Normalization autograd operations: layer_norm

use crate::autograd::{BackwardOp, Tensor};
use ndarray::Array1;
use std::cell::RefCell;
use std::rc::Rc;

/// Layer Normalization
///
/// Normalizes input to have mean=0 and variance=1, then applies learned scale (gamma) and shift (beta)
/// LayerNorm(x) = gamma * (x - mean) / sqrt(var + epsilon) + beta
///
/// # Panics
///
/// Panics if `x`, `gamma`, and `beta` are not 1-D broadcast-compatible.
pub fn layer_norm(x: &Tensor, gamma: &Tensor, beta: &Tensor, epsilon: f32) -> Tensor {
    let n = x.len() as f32;

    // Compute mean
    let mean = x.data().sum() / n;

    // Compute variance
    let variance = x.data().mapv(|val| (val - mean).powi(2)).sum() / n;
    let std = (variance + epsilon).sqrt();

    // Normalize
    let normalized = x.data().mapv(|val| (val - mean) / std);

    // Scale and shift
    let data = &normalized * gamma.data() + beta.data();

    let requires_grad = x.requires_grad() || gamma.requires_grad() || beta.requires_grad();
    let mut result = Tensor::new(data, requires_grad);

    if requires_grad {
        let x_clone = x.clone();
        let gamma_clone = gamma.clone();
        let beta_clone = beta.clone();
        let backward_op = Rc::new(LayerNormBackward {
            x: x_clone,
            gamma: gamma_clone,
            beta: beta_clone,
            normalized: normalized.clone(),
            stds: vec![std],
            row_len: x.len(),
            result_grad: result.grad_cell(),
        });
        result.set_backward_op(backward_op);
    }

    contract_post_layernorm!(result.data().as_slice().unwrap_or(&[]));
    result
}

/// Backward of layer norm over `stds.len()` equal rows of `normalized`.
pub(crate) struct LayerNormBackward {
    pub(crate) x: Tensor,
    pub(crate) gamma: Tensor,
    pub(crate) beta: Tensor,
    pub(crate) normalized: Array1<f32>,
    pub(crate) stds: Vec<f32>,
    /// Length of one row.
    pub(crate) row_len: usize,
    pub(crate) result_grad: Rc<RefCell<Option<Array1<f32>>>>,
}

impl LayerNormBackward {
    fn norm_index(&self, i: usize, out_row: usize) -> Option<usize> {
        (self.row_len > 0 && out_row > 0)
            .then(|| (i / out_row) * self.row_len + (i % out_row) % self.row_len)
    }

    fn scale_grad_normalized(&self, grad_output: &Array1<f32>, out_row: usize) -> Vec<f32> {
        let gamma = self.gamma.data();
        let g_stride = out_row.min(gamma.len());
        if self.row_len == 0 || g_stride == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0_f32; self.normalized.len()];
        for (i, &g) in grad_output.iter().enumerate() {
            if let Some(slot) = self.norm_index(i, out_row).and_then(|z| out.get_mut(z)) {
                *slot += g * gamma[(i % out_row) % g_stride];
            }
        }
        out
    }
}

impl BackwardOp for LayerNormBackward {
    fn backward(&self) {
        if let Some(grad_output) = self.result_grad.borrow().as_ref() {
            let h = self.row_len.max(1); // `chunks(0)` panics
            let out_row = grad_output.len().checked_div(self.stds.len()).unwrap_or(0);
            let n = h as f32;
            // As long as the parameter, with zeros past the row. A shorter
            // parameter (e.g. length 1 broadcast over rows) sums into its entries.
            let sum_rows = |v: &Array1<f32>, len: usize| {
                let mut sum = Array1::<f32>::zeros(len);
                let stride = out_row.min(len);
                if stride > 0 {
                    v.iter().enumerate().for_each(|(i, &g)| sum[(i % out_row) % stride] += g);
                }
                sum
            };

            // ∂L/∂beta = ∂L/∂y, summed over rows
            if self.beta.requires_grad() {
                self.beta.accumulate_grad(sum_rows(grad_output, self.beta.len()));
            }

            // ∂L/∂gamma = ∂L/∂y * x_normalized, summed over rows
            if self.gamma.requires_grad() {
                let terms = grad_output.iter().enumerate().map(|(i, &g)| {
                    let z = self.norm_index(i, out_row).and_then(|k| self.normalized.get(k));
                    g * z.copied().unwrap_or(0.0)
                });
                let grad_gamma: Array1<f32> = terms.collect();
                self.gamma.accumulate_grad(sum_rows(&grad_gamma, self.gamma.len()));
            }

            // ∂L/∂x is complex due to mean and variance dependencies
            if self.x.requires_grad() {
                // Gradient through scale: grad_normalized = grad_output * gamma
                let grad_normalized = self.scale_grad_normalized(grad_output, out_row);
                let normalized = self.normalized.to_vec();

                // Full gradient formula, row by row (mean and variance are per row):
                // ∂L/∂x_i = (1/std) * [grad_normalized_i - (1/n)*sum_grad - (1/n)*normalized_i*sum_grad_normalized]
                let mut grad_x = Vec::with_capacity(grad_normalized.len());
                let rows = grad_normalized.chunks(h).zip(normalized.chunks(h)).zip(&self.stds);
                for ((grad, norm), &std) in rows {
                    let sum: f32 = grad.iter().sum();
                    let dot: f32 = grad.iter().zip(norm).map(|(g, z)| g * z).sum();
                    grad_x.extend(
                        grad.iter().zip(norm).map(|(&g, &z)| (g - sum / n - z * dot / n) / std),
                    );
                }

                grad_x.resize(self.x.len(), 0.0); // no row reads the rest of x
                self.x.accumulate_grad(Array1::from(grad_x));
            }

            // Continue backward through the graph
            if let Some(op) = self.x.backward_op() {
                op.backward();
            }
            if let Some(op) = self.gamma.backward_op() {
                op.backward();
            }
            if let Some(op) = self.beta.backward_op() {
                op.backward();
            }
        }
    }
}

// =========================================================================
// FALSIFY-LN: layernorm-kernel-v1.yaml contract (entrenar layer_norm)
//
// Five-Whys (PMAT-354, Phase 10):
//   Why 1: entrenar had zero FALSIFY-LN-* tests despite a full LayerNorm impl
//   Why 2: autograd backward tests verify gradients, not output invariants
//   Why 3: no mapping from layernorm-kernel-v1.yaml to entrenar tests
//   Why 4: entrenar predates the provable-contracts YAML convention
//   Why 5: LayerNorm was "obviously correct" (y = (x-μ)/σ * γ + β)
//
// References:
//   - provable-contracts/contracts/layernorm-kernel-v1.yaml
//   - Ba et al. (2016) "Layer Normalization"
// =========================================================================

#[cfg(test)]
mod normalization_correctness_tests {
    use super::*;
    use crate::autograd::Tensor;

    /// Reference LayerNorm (f64 precision) for correctness verification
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
    fn test_normalization_correctness_matches_reference() {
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
            assert!(
                diff < 1e-5,
                "LayerNorm correctness[{i}]: actual={actual}, ref={expected}, diff={diff}"
            );
        }
    }

    #[test]
    fn test_normalization_correctness_with_scaling() {
        let x_data = vec![1.0_f32, 2.0, 3.0, 4.0];
        let gamma_data = vec![2.0_f32; 4];
        let beta_data = vec![1.0_f32; 4];
        let eps = 1e-5;
        let reference = reference_layer_norm_f64(&x_data, &gamma_data, &beta_data, eps);
        let x = Tensor::from_vec(x_data, false);
        let gamma = Tensor::from_vec(gamma_data, false);
        let beta = Tensor::from_vec(beta_data, false);
        let result = layer_norm(&x, &gamma, &beta, eps);
        for (i, (&actual, &expected)) in result.data().iter().zip(reference.iter()).enumerate() {
            let diff = (actual - expected).abs();
            assert!(diff < 1e-5, "LayerNorm correctness scaled[{i}]: diff={diff}");
        }
    }
}

#[cfg(test)]
mod ln_contract_tests {
    use super::*;
    use crate::autograd::Tensor;

    fn make_unit_params(dim: usize) -> (Tensor, Tensor) {
        let gamma = Tensor::from_vec(vec![1.0; dim], false);
        let beta = Tensor::from_vec(vec![0.0; dim], false);
        (gamma, beta)
    }

    /// FALSIFY-LN-001: Centering — mean of LN output ≈ 0 (with beta=0)
    #[test]
    fn falsify_ln_001_centering() {
        let (gamma, beta) = make_unit_params(8);
        let data = vec![1.0, -2.0, 3.0, 0.5, -1.5, 2.5, -0.5, 1.5];
        let x = Tensor::from_vec(data, false);
        let y = layer_norm(&x, &gamma, &beta, 1e-5);

        let mean: f32 = y.data().sum() / y.len() as f32;
        assert!(mean.abs() < 1e-5, "FALSIFIED LN-001: mean(LN(x)) = {mean}, expected ≈ 0");
    }

    /// FALSIFY-LN-002: Standardization — variance of LN output ≈ 1 (with gamma=1)
    #[test]
    fn falsify_ln_002_standardization() {
        let (gamma, beta) = make_unit_params(8);
        let data = vec![1.0, -2.0, 3.0, 0.5, -1.5, 2.5, -0.5, 1.5];
        let x = Tensor::from_vec(data, false);
        let y = layer_norm(&x, &gamma, &beta, 1e-5);
        let y_data = y.data();
        let n = y.len() as f32;

        let mean: f32 = y_data.sum() / n;
        let var: f32 = y_data.mapv(|v| (v - mean).powi(2)).sum() / n;
        assert!((var - 1.0).abs() < 0.05, "FALSIFIED LN-002: var(LN(x)) = {var}, expected ≈ 1.0");
    }

    /// FALSIFY-LN-003: Denominator safety — output finite for all finite input
    #[test]
    fn falsify_ln_003_denominator_safety() {
        let (gamma, beta) = make_unit_params(4);
        let test_cases: Vec<(&str, Vec<f32>)> = vec![
            ("normal", vec![1.0, 2.0, 3.0, 4.0]),
            ("small", vec![1e-7, 1e-7, 1e-7, 1e-7]),
            ("large", vec![1e6, 1e6, 1e6, 1e6]),
            ("mixed_sign", vec![-3.0, 2.0, -1.0, 4.0]),
            ("near_zero", vec![1e-20, 0.0, 1e-20, 0.0]),
            ("all_zero", vec![0.0, 0.0, 0.0, 0.0]),
        ];

        for (name, data) in &test_cases {
            let x = Tensor::from_vec(data.clone(), false);
            let y = layer_norm(&x, &gamma, &beta, 1e-5);
            for (i, &val) in y.data().iter().enumerate() {
                assert!(
                    val.is_finite(),
                    "FALSIFIED LN-003: output[{i}] = {val} not finite for case '{name}'"
                );
            }
        }
    }

    /// FALSIFY-LN-005: Idempotency — LN(LN(x)) ≈ LN(x)
    #[test]
    fn falsify_ln_005_idempotency() {
        let (gamma, beta) = make_unit_params(6);
        let x = Tensor::from_vec(vec![10.0, -5.0, 3.0, 7.0, -2.0, 0.5], false);
        let y1 = layer_norm(&x, &gamma, &beta, 1e-5);
        let y2 = layer_norm(&y1, &gamma, &beta, 1e-5);

        for (i, (&a, &b)) in y1.data().iter().zip(y2.data().iter()).enumerate() {
            let diff = (a - b).abs();
            assert!(
                diff < 1e-4,
                "FALSIFIED LN-005: LN(LN(x))[{i}] = {b}, LN(x)[{i}] = {a}, diff = {diff}"
            );
        }
    }

    /// FALSIFY-LN-006: Shift invariance — LN(x + c) = LN(x)
    #[test]
    fn falsify_ln_006_shift_invariance() {
        let (gamma, beta) = make_unit_params(5);
        let data = vec![1.0, -2.0, 3.0, 0.5, -1.5];
        let x = Tensor::from_vec(data.clone(), false);
        let y_base = layer_norm(&x, &gamma, &beta, 1e-5);

        for &c in &[10.0_f32, -100.0, 0.001, 1000.0] {
            let shifted: Vec<f32> = data.iter().map(|&v| v + c).collect();
            let x_shifted = Tensor::from_vec(shifted, false);
            let y_shifted = layer_norm(&x_shifted, &gamma, &beta, 1e-5);

            for (i, (&a, &b)) in y_base.data().iter().zip(y_shifted.data().iter()).enumerate() {
                let tol = 1e-3 * a.abs().max(1.0);
                assert!(
                    (a - b).abs() < tol,
                    "FALSIFIED LN-006: LN(x)[{i}]={a}, LN(x+{c})[{i}]={b}"
                );
            }
        }
    }

    /// FALSIFY-LN-007: Constant input → output ≈ beta (0)
    #[test]
    fn falsify_ln_007_constant_input() {
        let (gamma, beta) = make_unit_params(4);
        for &c in &[0.0_f32, 1.0, -5.0, 1e6, 1e-6] {
            let x = Tensor::from_vec(vec![c; 4], false);
            let y = layer_norm(&x, &gamma, &beta, 1e-5);

            for (i, &val) in y.data().iter().enumerate() {
                assert!(val.is_finite(), "FALSIFIED LN-003 (via LN-007): NaN/Inf for constant {c}");
                assert!(
                    val.abs() < 1e-3,
                    "FALSIFIED LN-007: LN([{c};4])[{i}] = {val}, expected ≈ 0"
                );
            }
        }
    }

    mod ln_proptest_falsify {
        use super::*;
        use proptest::prelude::*;

        // LN-001-prop: centering
        proptest! {
            #![proptest_config(ProptestConfig::with_cases(200))]
            #[test]
            fn falsify_ln_001_prop_centering(
                dim in prop::sample::select(vec![4_usize, 8, 16, 32, 64]),
                scale in 0.01_f32..100.0,
            ) {
                let (gamma, beta) = make_unit_params(dim);
                let data: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.37 * scale).sin() * scale).collect();
                let x = Tensor::from_vec(data, false);
                let y = layer_norm(&x, &gamma, &beta, 1e-5);

                let mean: f32 = y.data().sum() / dim as f32;
                prop_assert!(
                    mean.abs() < 1e-4,
                    "FALSIFIED LN-001-prop: mean(LN(x)) = {} (d={}, scale={})",
                    mean, dim, scale
                );
            }
        }

        // LN-002-prop: standardization
        proptest! {
            #![proptest_config(ProptestConfig::with_cases(200))]
            #[test]
            fn falsify_ln_002_prop_standardization(
                dim in prop::sample::select(vec![8_usize, 16, 32, 64]),
                scale in 0.1_f32..100.0,
            ) {
                let (gamma, beta) = make_unit_params(dim);
                let data: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.23).sin() * scale).collect();
                let x = Tensor::from_vec(data, false);
                let y = layer_norm(&x, &gamma, &beta, 1e-5);
                let y_data = y.data();
                let n = dim as f32;

                let mean: f32 = y_data.sum() / n;
                let var: f32 = y_data.mapv(|v| (v - mean).powi(2)).sum() / n;
                prop_assert!(
                    (var - 1.0).abs() < 0.1,
                    "FALSIFIED LN-002-prop: var(LN(x)) = {} (d={}, scale={})",
                    var, dim, scale
                );
            }
        }

        // LN-006-prop: shift invariance
        proptest! {
            #![proptest_config(ProptestConfig::with_cases(100))]
            #[test]
            fn falsify_ln_006_prop_shift_invariance(
                dim in prop::sample::select(vec![4_usize, 8, 16, 32]),
                shift in prop::sample::select(vec![-100.0_f32, -1.0, 0.5, 10.0, 1000.0]),
            ) {
                let (gamma, beta) = make_unit_params(dim);
                let data: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.37).sin() * 5.0).collect();
                let x = Tensor::from_vec(data.clone(), false);
                let y_base = layer_norm(&x, &gamma, &beta, 1e-5);

                let shifted: Vec<f32> = data.iter().map(|&v| v + shift).collect();
                let x_shifted = Tensor::from_vec(shifted, false);
                let y_shifted = layer_norm(&x_shifted, &gamma, &beta, 1e-5);

                for (i, (&a, &b)) in y_base.data().iter().zip(y_shifted.data().iter()).enumerate() {
                    let tol = 1e-3 * a.abs().max(1.0);
                    prop_assert!(
                        (a - b).abs() < tol,
                        "FALSIFIED LN-006-prop: LN(x)[{i}]={a}, LN(x+{shift})[{i}]={b} (d={dim})"
                    );
                }
            }
        }

        // LN-007-prop: constant input
        proptest! {
            #![proptest_config(ProptestConfig::with_cases(100))]
            #[test]
            fn falsify_ln_007_prop_constant_input(
                dim in prop::sample::select(vec![4_usize, 8, 16, 32]),
                c in prop::sample::select(vec![-1e6_f32, -1.0, 0.0, 1.0, 1e6]),
            ) {
                let (gamma, beta) = make_unit_params(dim);
                let x = Tensor::from_vec(vec![c; dim], false);
                let y = layer_norm(&x, &gamma, &beta, 1e-5);

                for (i, &val) in y.data().iter().enumerate() {
                    prop_assert!(
                        val.is_finite(),
                        "FALSIFIED LN-003-prop: NaN/Inf at [{i}] for constant {c} (d={dim})"
                    );
                    prop_assert!(
                        val.abs() < 1e-3,
                        "FALSIFIED LN-007-prop: LN([{c};{dim}])[{i}] = {val} (expected ≈ 0)"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod ln_broadcast_grad_tests {
    use super::*;

    fn weighted_loss(x: &[f32], gamma: &[f32], beta: &[f32], weights: &[f32], eps: f32) -> f64 {
        let y = layer_norm(
            &Tensor::from_vec(x.to_vec(), false),
            &Tensor::from_vec(gamma.to_vec(), false),
            &Tensor::from_vec(beta.to_vec(), false),
            eps,
        );
        y.data().iter().zip(weights.iter()).map(|(&yi, &wi)| f64::from(yi) * f64::from(wi)).sum()
    }

    fn central_fd(f: impl Fn(f32) -> f64, point: f32, step: f32) -> f64 {
        (f(point + step) - f(point - step)) / (2.0 * f64::from(step))
    }

    fn assert_close(label: &str, actual: f32, expected: f64, tol: f64) {
        let diff = (f64::from(actual) - expected).abs();
        assert!(
            diff < tol,
            "{label}: actual={actual}, expected={expected}, diff={diff}, tol={tol}"
        );
    }

    fn assert_slice_close(label: &str, actual: &Array1<f32>, expected: &[f64], tol: f64) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_close(&format!("{label}[{i}]"), got, want, tol);
        }
    }

    fn run_multi_row(gamma: &Tensor, beta: &Tensor) {
        let grad_out = Array1::from(vec![1.0_f32, -2.0, 3.0, 0.5, -1.5, 2.5, -0.5, 4.0]);
        let op = LayerNormBackward {
            x: Tensor::from_vec(vec![0.0; 8], false),
            gamma: gamma.clone(),
            beta: beta.clone(),
            normalized: Array1::from(vec![-1.0_f32, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0]),
            stds: vec![1.0, 2.0],
            row_len: 4,
            result_grad: Rc::new(RefCell::new(Some(grad_out))),
        };
        op.backward();
    }

    /// FALSIFY-LN-BCAST-001: length-1 gamma and beta gradients match central finite differences
    /// and have length 1; input gradient matches central finite differences.
    #[test]
    fn falsify_ln_broadcast_param_and_input_grads_finite_diff() {
        let x_data = vec![-5.0_f32, 1.0, 3.0, 4.0, 7.0];
        let gamma_val = 1.5_f32;
        let beta_val = -0.25_f32;
        let weights = vec![0.5_f32, -1.25, 2.0, -0.75, 1.75];
        let eps = 1e-5_f32;
        let step = 1.0_f32 / 64.0;

        let x = Tensor::from_vec(x_data.clone(), true);
        let gamma = Tensor::from_vec(vec![gamma_val], true);
        let beta = Tensor::from_vec(vec![beta_val], true);
        let mut y = layer_norm(&x, &gamma, &beta, eps);
        crate::autograd::backward(&mut y, Some(Array1::from(weights.clone())));

        let beta_grad = beta.grad().expect("beta gradient");
        let fd_beta = central_fd(
            |b| weighted_loss(&x_data, &[gamma_val], &[b], &weights, eps),
            beta_val,
            step,
        );
        assert_slice_close("beta_grad vs fd", &beta_grad, &[fd_beta], 1e-3);
        assert_slice_close("beta_grad vs exact", &beta_grad, &[2.25], 1e-5);

        let gamma_grad = gamma.grad().expect("gamma gradient");
        let fd_gamma = central_fd(
            |g| weighted_loss(&x_data, &[g], &[beta_val], &weights, eps),
            gamma_val,
            step,
        );
        assert_slice_close("gamma_grad vs fd", &gamma_grad, &[fd_gamma], 1e-3);
        assert_slice_close("gamma_grad vs exact", &gamma_grad, &[1.75], 1e-4);

        let x_grad = x.grad().expect("x gradient");
        let exact_x: [f64; 5] =
            [159.0 / 640.0, -387.0 / 640.0, 351.0 / 640.0, -33.0 / 64.0, 207.0 / 640.0];
        assert_slice_close("x_grad vs exact", &x_grad, &exact_x, 1e-4);
        for (i, &actual) in x_grad.iter().enumerate() {
            let fd_xi = central_fd(
                |xi| {
                    let mut x_pert = x_data.clone();
                    x_pert[i] = xi;
                    weighted_loss(&x_pert, &[gamma_val], &[beta_val], &weights, eps)
                },
                x_data[i],
                step,
            );
            assert_close(&format!("x_grad[{i}] vs fd"), actual, fd_xi, 1e-3);
        }
    }

    /// FALSIFY-LN-BCAST-002: broadcasting only gamma or only beta keeps length-1 gradient on the
    /// broadcast parameter and full-row gradient on the non-broadcast parameter.
    #[test]
    fn falsify_ln_mixed_broadcast_single_param_grads() {
        let x_data = vec![-5.0_f32, 1.0, 3.0, 4.0, 7.0];
        let weights = vec![0.5_f32, -1.25, 2.0, -0.75, 1.75];
        let eps = 1e-5_f32;
        let step = 1.0_f32 / 64.0;

        let x1 = Tensor::from_vec(x_data.clone(), false);
        let gamma1 = Tensor::from_vec(vec![1.5], true);
        let beta1_data = vec![0.1_f32, -0.2, 0.3, -0.4, 0.5];
        let beta1 = Tensor::from_vec(beta1_data.clone(), true);
        let mut y1 = layer_norm(&x1, &gamma1, &beta1, eps);
        crate::autograd::backward(&mut y1, Some(Array1::from(weights.clone())));

        let g1 = gamma1.grad().expect("broadcast gamma gradient");
        let fd_g1 =
            central_fd(|g| weighted_loss(&x_data, &[g], &beta1_data, &weights, eps), 1.5, step);
        assert_slice_close("mixed gamma_grad vs fd", &g1, &[fd_g1], 1e-3);
        let b1 = beta1.grad().expect("full beta gradient");
        assert_slice_close("mixed beta_grad", &b1, &[0.5, -1.25, 2.0, -0.75, 1.75], 1e-5);

        let x2 = Tensor::from_vec(x_data.clone(), false);
        let gamma2_data = vec![1.0_f32, 2.0, 0.5, -1.0, 1.5];
        let gamma2 = Tensor::from_vec(gamma2_data.clone(), true);
        let beta2 = Tensor::from_vec(vec![-0.25], true);
        let mut y2 = layer_norm(&x2, &gamma2, &beta2, eps);
        crate::autograd::backward(&mut y2, Some(Array1::from(weights.clone())));

        let b2 = beta2.grad().expect("broadcast beta gradient");
        let fd_b2 =
            central_fd(|b| weighted_loss(&x_data, &gamma2_data, &[b], &weights, eps), -0.25, step);
        assert_slice_close("mixed beta_grad vs fd", &b2, &[fd_b2], 1e-3);
        let g2 = gamma2.grad().expect("full gamma gradient");
        assert_slice_close("mixed gamma_grad", &g2, &[-0.875, 0.3125, 0.5, -0.375, 2.1875], 1e-4);
    }

    /// FALSIFY-LN-BCAST-003: multi-row LayerNormBackward sums a length-1 parameter to length 1
    /// while preserving zeros past the row for a parameter longer than one row.
    #[test]
    fn falsify_ln_backward_multi_row_broadcast_and_longer_param() {
        let gamma_short = Tensor::from_vec(vec![2.0], true);
        let beta_long = Tensor::from_vec(vec![0.0; 6], true);
        run_multi_row(&gamma_short, &beta_long);
        let g_short = gamma_short.grad().expect("multi-row length-1 gamma grad");
        let b_long = beta_long.grad().expect("multi-row longer beta grad");
        assert_slice_close("multi-row gamma_short", &g_short, &[13.0], 1e-5);
        assert_slice_close("beta_long", &b_long, &[-0.5, 0.5, 2.5, 4.5, 0.0, 0.0], 1e-5);

        let gamma_long = Tensor::from_vec(vec![1.0; 6], true);
        let beta_short = Tensor::from_vec(vec![0.5], true);
        run_multi_row(&gamma_long, &beta_short);
        let b_short = beta_short.grad().expect("multi-row length-1 beta grad");
        let g_long = gamma_long.grad().expect("multi-row longer gamma grad");
        assert_slice_close("multi-row beta_short", &b_short, &[7.0], 1e-5);
        assert_slice_close("gamma_long", &g_long, &[0.5, 4.5, 3.5, 4.5, 0.0, 0.0], 1e-5);
    }
}
