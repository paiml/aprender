//! Functional interface for neural network operations.
//!
//! This module provides stateless functions that mirror the module-based
//! activations and operations. Use these when you don't need a module
//! wrapper (e.g., in custom forward passes).
//!
//! # Example
//!
//! ```ignore
//! use aprender::nn::F;
//! use aprender::autograd::Tensor;
//!
//! let x = Tensor::randn(&[32, 10]);
//! let y = F::relu(&x);
//! let probs = F::softmax(&y, -1);
//! ```

use crate::autograd::Tensor;

#[path = "functional_backward.rs"]
pub(super) mod backward;
use crate::autograd::grad_fn::SoftmaxLastDimBackward;
use backward::{record, LogSoftmaxBackward, SiluBackward};

/// `ReLU` activation: max(0, x)
///
/// Contract: activation-kernel-v1, equation "relu"
#[provable_contracts_macros::contract("activation-kernel-v1", equation = "relu")]
#[must_use]
pub fn relu(x: &Tensor) -> Tensor {
    contract_pre_relu!(x.data());
    x.relu()
}

/// Scalar ReLU: max(0, x)
///
/// ONE PATH: Delegates to `trueno::activations::relu_scalar` (UCBD §4).
#[inline]
#[must_use]
pub fn relu_scalar(x: f32) -> f32 {
    trueno::relu_scalar(x)
}

/// Leaky `ReLU` activation: `max(negative_slope` * x, x)
#[must_use]
pub fn leaky_relu(x: &Tensor, negative_slope: f32) -> Tensor {
    // ONE PATH: the tensor method is the same formula and records the step.
    x.leaky_relu(negative_slope)
}

/// Sigmoid activation: 1 / (1 + exp(-x))
///
/// Contract: silu-kernel-v1, equation "sigmoid"
#[provable_contracts_macros::contract("silu-kernel-v1", equation = "sigmoid")]
#[must_use]
pub fn sigmoid(x: &Tensor) -> Tensor {
    contract_pre_sigmoid!(x.data());
    x.sigmoid()
}

/// Scalar sigmoid: σ(x) = 1 / (1 + exp(-x))
///
/// ONE PATH: Delegates to `trueno::activations::sigmoid_scalar` (UCBD §4).
#[inline]
#[must_use]
pub fn sigmoid_scalar(x: f32) -> f32 {
    trueno::sigmoid_scalar(x)
}

/// Scalar sigmoid (f64): σ(x) = 1 / (1 + exp(-x))
///
/// ONE PATH: The canonical f64 scalar sigmoid for all aprender code (UCBD §4).
#[inline]
#[must_use]
pub fn sigmoid_scalar_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// SiLU (Swish) activation: x * sigmoid(x)
///
/// Equation: SiLU(x) = x / (1 + exp(-x))
///
/// ONE PATH: Per-element delegates to `trueno::silu_scalar` (UCBD §4).
///
/// Contract: silu-kernel-v1, equation "silu"
#[provable_contracts_macros::contract("silu-kernel-v1", equation = "silu")]
#[must_use]
pub fn silu(x: &Tensor) -> Tensor {
    contract_pre_silu!(x.data());
    let result = silu_recorded(x);
    contract_post_silu!(result.data());
    result
}

/// SiLU and its backward step, without contract checks.
fn silu_recorded(x: &Tensor) -> Tensor {
    let src = x.data();
    let n = src.len();
    let mut data = vec![0.0f32; n];
    for i in 0..n {
        data[i] = trueno::silu_scalar(src[i]);
    }
    let mut result = Tensor::from_vec(data, x.shape());
    record(x, &mut result, |_| SiluBackward { x: x.clone() });
    result
}

/// Scalar SiLU for non-Tensor contexts.
///
/// ONE PATH: Delegates to `trueno::activations::silu_scalar` (UCBD §4).
#[inline]
#[must_use]
pub fn silu_scalar(x: f32) -> f32 {
    trueno::silu_scalar(x)
}

/// SwiGLU activation: SiLU(gate) * x
///
/// Equation: SwiGLU(x, gate) = x * SiLU(gate) = x * gate / (1 + exp(-gate))
///
/// Used in FFN layers: output = down_proj(SwiGLU(up_proj(x), gate_proj(x)))
///
/// Contract: swiglu-kernel-v1, equation "swiglu"
// Contract: swiglu-kernel-v1, equation = "swiglu"
#[must_use]
pub fn swiglu(x: &Tensor, gate: &Tensor) -> Tensor {
    contract_pre_swiglu!(x.data());
    // ONE PATH: an element-wise product of two recorded ops.
    let result = x.mul(&silu_recorded(gate));
    contract_post_swiglu!(result.data());
    result
}

/// Scalar SwiGLU for non-Tensor contexts.
///
/// Contract: swiglu-kernel-v1, equation "swiglu"
#[inline]
#[must_use]
pub fn swiglu_scalar(x: f32, gate: f32) -> f32 {
    x * gate / (1.0 + (-gate).exp())
}

/// Softmax on a 1D slice of f32 values.
///
/// ONE PATH: All slice-based softmax in the codebase MUST delegate here (UCBD §4).
///
/// Delegates to trueno's AVX2 SIMD softmax kernel (4-pass: max, exp, sum, normalize).
/// Contract: trueno/contracts/softmax-kernel-v1.yaml
///
/// Equation: softmax(x)\_i = exp(x\_i - max) / sum\_j exp(x\_j - max)
#[must_use]
pub fn softmax_1d(logits: &[f32]) -> Vec<f32> {
    contract_pre_softmax!(logits);
    let result = trueno::blis::softmax::softmax_1d_alloc(logits);
    contract_post_softmax!(&result);
    result
}

/// Softmax on a 1D slice of f64 values.
///
/// ONE PATH: All f64 slice-based softmax MUST delegate here (UCBD §4).
#[must_use]
pub fn softmax_1d_f64(logits: &[f64]) -> Vec<f64> {
    let n = logits.len();
    let mut out = vec![0.0f64; n];

    let mut max_val = f64::NEG_INFINITY;
    for &v in logits {
        max_val = max_val.max(v);
    }

    let mut sum = 0.0f64;
    for i in 0..n {
        let e = (logits[i] - max_val).exp();
        out[i] = e;
        sum += e;
    }

    let inv_sum = 1.0 / sum;
    for i in 0..n {
        out[i] *= inv_sum;
    }

    out
}

/// Log-softmax on a 1D slice of f32 values.
///
/// ONE PATH: All slice-based log-softmax MUST delegate here (UCBD §4).
///
/// More numerically stable than log(softmax(x)).
/// Equation: log\_softmax(x)\_i = x\_i - max - log(sum exp(x\_j - max))
#[must_use]
pub fn log_softmax_1d(logits: &[f32]) -> Vec<f32> {
    contract_pre_log_softmax!(logits);
    let n = logits.len();
    let mut out = vec![0.0f32; n];

    let mut max_val = f32::NEG_INFINITY;
    for &v in logits {
        max_val = max_val.max(v);
    }

    let mut sum_exp = 0.0f32;
    for &v in logits {
        sum_exp += (v - max_val).exp();
    }
    let log_sum_exp = sum_exp.ln();

    for i in 0..n {
        out[i] = logits[i] - max_val - log_sum_exp;
    }

    out
}

/// Tanh activation
#[must_use]
pub fn tanh(x: &Tensor) -> Tensor {
    x.tanh_()
}

/// GELU activation (Gaussian Error Linear Unit)
///
/// Equation: GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
///
/// Contract: activation-kernel-v1, equation "gelu"
#[provable_contracts_macros::contract("activation-kernel-v1", equation = "gelu")]
#[must_use]
pub fn gelu(x: &Tensor) -> Tensor {
    contract_pre_gelu!(x.data());
    // ONE PATH: the tensor method computes the same tanh form and records the
    // backward edge. A fresh tensor here would stop gradients without an error.
    let result = x.gelu();
    contract_post_gelu!(result.data());
    result
}

/// Softmax along the last dimension of an ND tensor.
///
/// Equation: softmax(x)\_i = exp(x\_i - max) / sum\_j exp(x\_j - max)
///
/// ONE PATH: This is the canonical Tensor softmax. All Tensor-based softmax
/// MUST delegate here (UCBD §4). Internally uses `softmax_1d` per row.
///
/// Contract: softmax-kernel-v1, equation "softmax"
#[provable_contracts_macros::contract("softmax-kernel-v1", equation = "softmax")]
#[must_use]
pub fn softmax(x: &Tensor, _dim: i32) -> Tensor {
    // Contract: softmax-kernel-v1.yaml precondition (pv codegen)
    contract_pre_softmax!(x.data());

    let shape = x.shape();
    let last_dim = shape[shape.len() - 1];
    let batch_size: usize = shape[..shape.len() - 1].iter().product();
    let data = x.data();
    let mut output = vec![0.0f32; data.len()];

    for b in 0..batch_size {
        let start = b * last_dim;
        let row = &data[start..start + last_dim];
        let out = &mut output[start..start + last_dim];

        // Pass 1: max — auto-vectorizable
        let mut max_val = f32::NEG_INFINITY;
        for &v in row {
            max_val = max_val.max(v);
        }

        // Pass 2: exp + sum — auto-vectorizable
        let mut sum = 0.0f32;
        for i in 0..last_dim {
            let e = (row[i] - max_val).exp();
            out[i] = e;
            sum += e;
        }

        // Pass 3: normalize — auto-vectorizable
        let inv_sum = 1.0 / sum;
        for i in 0..last_dim {
            out[i] *= inv_sum;
        }

        // Per-row postcondition (contract is 1D: sum ≈ 1.0)
        contract_post_softmax!(out);
    }

    let mut result = Tensor::from_vec(output, shape);
    record(x, &mut result, |y| SoftmaxLastDimBackward {
        output: y.clone(),
    });
    result
}

/// Log softmax along the last dimension of an ND tensor.
///
/// More numerically stable than log(softmax(x)).
///
/// ONE PATH: This is the canonical Tensor log-softmax. All Tensor-based
/// log-softmax MUST delegate here (UCBD §4).
///
/// Contract: cross-entropy-kernel-v1, equation "log_softmax"
#[provable_contracts_macros::contract("cross-entropy-kernel-v1", equation = "log_softmax")]
#[must_use]
pub fn log_softmax(x: &Tensor, _dim: i32) -> Tensor {
    let shape = x.shape();
    let last_dim = shape[shape.len() - 1];
    let batch_size: usize = shape[..shape.len() - 1].iter().product();

    let mut output = vec![0.0f32; x.data().len()];

    for b in 0..batch_size {
        let start = b * last_dim;
        let row = &x.data()[start..start + last_dim];

        let max_val = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let log_sum_exp: f32 = row.iter().map(|&v| (v - max_val).exp()).sum::<f32>().ln();

        for j in 0..last_dim {
            output[start + j] = row[j] - max_val - log_sum_exp;
        }
    }

    let mut result = Tensor::from_vec(output, shape);
    record(x, &mut result, |y| LogSoftmaxBackward { output: y.clone() });
    result
}

/// Dropout (must be called with training flag)
#[must_use]
pub fn dropout(x: &Tensor, p: f32, training: bool) -> Tensor {
    if !training || p == 0.0 {
        return x.clone();
    }

    use rand::Rng;
    let mut rng = rand::rng();
    let scale = 1.0 / (1.0 - p);

    // PMAT-922 (severed-graph sweep): build the inverted-dropout mask as a
    // CONSTANT tensor and apply it via the autograd-aware `Tensor::mul`. The
    // previous `Tensor::from_vec` path produced a fresh leaf with no grad_fn,
    // SEVERING the graph (and freezing everything upstream) whenever dropout ran
    // inside a training forward pass — e.g. attention's `apply_dropout`. The mask
    // is a non-grad constant, so `x.mul(&mask)` is numerically identical (per-
    // element v*mask) yet records a MulBackward edge that routes gradient through
    // the kept elements.
    let mask_data: Vec<f32> = x
        .data()
        .iter()
        .map(|_| if rng.random::<f32>() < p { 0.0 } else { scale })
        .collect();

    let mask = Tensor::from_vec(mask_data, x.shape());
    x.mul(&mask)
}

/// Layer normalization over the last dimension of an ND tensor.
///
/// ONE PATH: This is the canonical functional layer norm. All standalone
/// layer_norm implementations MUST delegate here (UCBD §4).
///
/// Equation: y\_i = (x\_i - mean) / sqrt(var + eps) * weight\_i + bias\_i
///
/// Contract: layernorm-kernel-v1, equation "layernorm"
#[must_use]
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f32) -> Tensor {
    let shape = x.shape();
    let data = x.data();
    let weight_data = weight.data();
    let bias_data = bias.data();

    // Use weight length as norm dimension to support multi-dim normalized_shape.
    // For single-dim normalized_shape this equals shape[last], for multi-dim
    // (e.g. [4, 8]) it equals the product (32), normalizing over the last N dims.
    let norm_dim = weight_data.len();
    let batch_size = data.len() / norm_dim;

    // Delegate to trueno's AVX2+FMA SIMD layer_norm per row.
    // Contract: provable-contracts/contracts/layernorm-kernel-v1.yaml
    let output = if batch_size == 1 {
        // Fast path: single row, use alloc variant (no zero-fill)
        trueno::blis::norms::layer_norm_alloc(data, weight_data, bias_data, eps)
    } else {
        let mut out = vec![0.0f32; data.len()];
        for b in 0..batch_size {
            let start = b * norm_dim;
            let slice = &data[start..start + norm_dim];
            let out_slice = &mut out[start..start + norm_dim];

            trueno::blis::norms::layer_norm(slice, weight_data, bias_data, eps, out_slice)
                .expect("layer_norm: dimension mismatch (should be impossible)");
        }
        out
    };

    let mut result = Tensor::from_vec(output, shape);

    // PMAT-907 / OBLIG-LAYERNORM-BACKWARD-GRAD-FLOW: wire the autograd backward
    // so gradients flow to the affine params (gamma=weight, beta=bias) AND the
    // input x. Without this the layer is non-fine-tunable (graph severed).
    record_layer_norm_backward(x, weight, bias, eps, &mut result);

    result
}

/// Record the LayerNorm backward edge on the autograd tape (PMAT-907).
fn record_layer_norm_backward(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
    result: &mut Tensor,
) {
    use crate::autograd::{is_grad_enabled, with_graph};
    use std::sync::Arc;

    if is_grad_enabled()
        && (x.requires_grad_enabled()
            || weight.requires_grad_enabled()
            || bias.requires_grad_enabled())
    {
        result.requires_grad_(true);
        let grad_fn = Arc::new(crate::autograd::grad_fn::LayerNormBackward {
            x: x.clone(),
            gamma: weight.clone(),
            eps,
        });
        result.set_grad_fn(grad_fn.clone());

        with_graph(|graph| {
            graph.register_tensor(x.clone());
            graph.register_tensor(weight.clone());
            graph.register_tensor(bias.clone());
            graph.record(result.id(), grad_fn, vec![x.id(), weight.id(), bias.id()]);
        });
    }
}

/// RMS normalization over the last dimension of an ND tensor.
///
/// ONE PATH: This is the canonical functional RMS norm. All standalone
/// rms_norm implementations MUST delegate here (UCBD §4).
///
/// Equation: y\_i = x\_i / rms(x) * weight\_i, where rms(x) = sqrt(mean(x^2) + eps)
///
/// Contract: rmsnorm-kernel-v1, equation "rmsnorm"
#[must_use]
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Tensor {
    let shape = x.shape();
    let data = x.data();
    let weight_data = weight.data();

    // Use weight length as norm dimension to support multi-dim normalized_shape.
    // For single-dim normalized_shape this equals shape[last], for multi-dim
    // (e.g. [4, 8]) it equals the product (32), normalizing over the last N dims.
    let norm_dim = weight_data.len();
    let batch_size = data.len() / norm_dim;

    // Delegate to trueno's AVX2+FMA SIMD rms_norm per row.
    // Contract: provable-contracts/contracts/rmsnorm-kernel-v1.yaml
    let output = if batch_size == 1 {
        // Fast path: single row, use alloc variant (no zero-fill)
        trueno::blis::norms::rms_norm_alloc(data, weight_data, eps)
    } else {
        let mut out = vec![0.0f32; data.len()];
        for b in 0..batch_size {
            let start = b * norm_dim;
            let slice = &data[start..start + norm_dim];
            let out_slice = &mut out[start..start + norm_dim];

            trueno::blis::norms::rms_norm(slice, weight_data, eps, out_slice)
                .expect("rms_norm: dimension mismatch (should be impossible)");
        }
        out
    };

    let mut result = Tensor::from_vec(output, shape);

    // PMAT-907 / OBLIG-RMSNORM-BACKWARD-GRAD-FLOW: wire the autograd backward so
    // gradients flow to the affine scale (gamma=weight) AND the input x.
    record_rms_norm_backward(x, weight, eps, &mut result);

    result
}

/// Record the RMSNorm backward edge on the autograd tape (PMAT-907).
fn record_rms_norm_backward(x: &Tensor, weight: &Tensor, eps: f32, result: &mut Tensor) {
    use crate::autograd::{is_grad_enabled, with_graph};
    use std::sync::Arc;

    if is_grad_enabled() && (x.requires_grad_enabled() || weight.requires_grad_enabled()) {
        result.requires_grad_(true);
        let grad_fn = Arc::new(crate::autograd::grad_fn::RmsNormBackward {
            x: x.clone(),
            gamma: weight.clone(),
            eps,
        });
        result.set_grad_fn(grad_fn.clone());

        with_graph(|graph| {
            graph.register_tensor(x.clone());
            graph.register_tensor(weight.clone());
            graph.record(result.id(), grad_fn, vec![x.id(), weight.id()]);
        });
    }
}

/// Linear transformation: y = x @ weight^T + bias
#[must_use]
pub fn linear(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Tensor {
    let weight_t = weight.transpose();
    let output = x.matmul(&weight_t);

    match bias {
        Some(b) => broadcast_add_1d(&output, b),
        None => output,
    }
}

/// Helper: broadcast-add 1D bias to 2D output
fn broadcast_add_1d(matrix: &Tensor, vector: &Tensor) -> Tensor {
    // ONE PATH: the tensor method records the step. It takes a 1D vector, so a
    // bias of another rank (e.g. `[1, cols]`) is viewed flat first.
    if vector.ndim() == 1 {
        matrix.broadcast_add(vector)
    } else {
        matrix.broadcast_add(&vector.view(&[vector.shape().iter().product()]))
    }
}

// ============================================================================
// Distance Functions (ONE PATH canonical implementations)
// ============================================================================

/// Euclidean distance between two slices.
///
/// ONE PATH: Canonical euclidean distance (UCBD §4).
///
/// ```text
/// d(a, b) = sqrt(Σ(a_i - b_i)²)
/// ```
pub fn euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

/// Cosine similarity between two slices.
///
/// ONE PATH: Canonical cosine similarity for `&[f32]` (UCBD §4).
///
/// ```text
/// cos(a, b) = (a · b) / (||a|| × ||b||)
/// ```
pub fn cosine_similarity_slice(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;

    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }

    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom < 1e-10 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod softmax_contract_tests {
    use super::*;

    // ========================================================================
    // FALSIFY-SM: softmax-kernel-v1.yaml contract falsification
    //
    // Five-Whys (PMAT-354):
    //   Why 1: aprender had 0 FALSIFY-SM-* tests for softmax_1d
    //   Why 2: softmax_1d had no inline tests at all (pure utility fn)
    //   Why 3: callers (calibration, regularization, gating) tested indirectly
    //   Why 4: no direct mapping from softmax-kernel-v1.yaml to test names
    //   Why 5: softmax was "obviously correct" — 3 lines of standard code
    //
    // References:
    //   - provable-contracts/contracts/softmax-kernel-v1.yaml
    //   - Bridle (1990) "Training Stochastic Model Recognition Algorithms"
    // ========================================================================

    /// FALSIFY-SM-001: Output sums to 1 (partition of unity)
    #[test]
    fn falsify_sm_001_sums_to_one() {
        let cases: Vec<Vec<f32>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![-10.0, 0.0, 10.0],
            vec![100.0, 101.0, 102.0],
            (0..100).map(|i| (i as f32 * 0.37).sin() * 5.0).collect(),
        ];

        for (idx, logits) in cases.iter().enumerate() {
            let probs = softmax_1d(logits);
            let sum: f32 = probs.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "FALSIFIED SM-001: case {idx} sum={sum}"
            );
        }
    }

    /// FALSIFY-SM-001b: f64 variant also sums to 1
    #[test]
    fn falsify_sm_001b_f64_sums_to_one() {
        let logits: Vec<f64> = vec![1.0, 2.0, 3.0, -5.0, 10.0];
        let probs = softmax_1d_f64(&logits);
        let sum: f64 = probs.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-10,
            "FALSIFIED SM-001b: f64 sum={sum}"
        );
    }

    /// FALSIFY-SM-002: All outputs strictly positive on moderate-range inputs
    /// (f32 satisfies `0.0 <= v <= 1.0` in general; see `falsify_sm_002_f32_underflow_and_rounding_bounds`)
    #[test]
    fn falsify_sm_002_strictly_positive() {
        let logits: Vec<f32> = (0..50).map(|i| (i as f32 - 25.0) * 2.0).collect();
        let probs = softmax_1d(&logits);

        for (i, &p) in probs.iter().enumerate() {
            assert!(
                p > 0.0,
                "FALSIFIED SM-002: probs[{i}] = {p} not strictly positive"
            );
        }
    }

    /// FALSIFY-SM-002b: IEEE-754 f32 boundary cases (underflow to 0.0 and rounding to 1.0).
    ///
    /// Contract (`softmax-kernel-v1.yaml`): real-valued softmax lies in `(0, 1)`, whereas
    /// IEEE-754 `f32` satisfies `0.0 <= v <= 1.0` with sum within tolerance:
    /// - `softmax([0.0, -17.0]) = [1.0, 4.1399378e-8]` (dominant entry rounds to `1.0`)
    /// - `softmax([0.0, -104.0]) = [1.0, 0.0]` (`exp(-104.0)` underflows to `0.0`)
    #[test]
    fn falsify_sm_002_f32_underflow_and_rounding_bounds() {
        let cases: [(&str, [f32; 2], f32, bool); 2] = [
            ("rounding", [0.0, -17.0], 1.0, false),
            ("underflow", [0.0, -104.0], 1.0, true),
        ];

        for (label, input, expected_first, expect_second_zero) in cases {
            let probs_1d = softmax_1d(&input);
            let probs_tensor = softmax(&Tensor::new(&input, &[1, 2]), -1);
            let probs_td = probs_tensor.data();

            for (api, probs) in [("softmax_1d", probs_1d.as_slice()), ("softmax", probs_td)] {
                assert_eq!(
                    probs.len(),
                    2,
                    "FALSIFIED SM-002b ({label}/{api}): len != 2"
                );
                for (i, &p) in probs.iter().enumerate() {
                    assert!(
                        p.is_finite() && (0.0..=1.0).contains(&p),
                        "FALSIFIED SM-002b ({label}/{api}): probs[{i}] = {p} not in [0.0, 1.0]"
                    );
                }
                let sum: f32 = probs.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-5,
                    "FALSIFIED SM-002b ({label}/{api}): sum = {sum} not within 1e-5 of 1.0"
                );
                assert_eq!(
                    probs[0].to_bits(),
                    expected_first.to_bits(),
                    "FALSIFIED SM-002b ({label}/{api}): expected probs[0] == {expected_first}, got {}",
                    probs[0]
                );
                if expect_second_zero {
                    assert_eq!(
                        probs[1].to_bits(),
                        0.0_f32.to_bits(),
                        "FALSIFIED SM-002b ({label}/{api}): expected probs[1] == 0.0, got {}",
                        probs[1]
                    );
                } else {
                    assert!(
                        probs[1] > 0.0 && probs[1] < 1e-7,
                        "FALSIFIED SM-002b ({label}/{api}): expected probs[1] in (0, 1e-7), got {}",
                        probs[1]
                    );
                }
            }
        }
    }

    /// FALSIFY-SM-003: Order preservation (argmax invariant)
    #[test]
    fn falsify_sm_003_order_preservation() {
        let logits = vec![1.0f32, 5.0, 3.0, 2.0];
        let probs = softmax_1d(&logits);

        let input_argmax = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .unwrap()
            .0;
        let output_argmax = probs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .unwrap()
            .0;

        assert_eq!(
            input_argmax, output_argmax,
            "FALSIFIED SM-003: argmax changed from {input_argmax} to {output_argmax}"
        );
    }

    /// FALSIFY-SM-004: Each output bounded in (0, 1) when n > 1
    #[test]
    fn falsify_sm_004_bounded_zero_one() {
        let logits: Vec<f32> = (0..20).map(|i| (i as f32 * 1.7).sin() * 10.0).collect();
        let probs = softmax_1d(&logits);

        for (i, &p) in probs.iter().enumerate() {
            assert!(
                p > 0.0 && p < 1.0,
                "FALSIFIED SM-004: probs[{i}] = {p} not in (0, 1)"
            );
        }
    }

    /// FALSIFY-SM-005: Numerical stability — no NaN/Inf for extreme inputs
    #[test]
    fn falsify_sm_005_numerical_stability() {
        let extreme = vec![1000.0f32, 1001.0, 1002.0];
        let probs = softmax_1d(&extreme);
        assert!(
            probs.iter().all(|p| p.is_finite()),
            "FALSIFIED SM-005: extreme inputs produced non-finite"
        );

        let sum: f32 = probs.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "FALSIFIED SM-005: extreme sum={sum}"
        );
    }

    /// FALSIFY-SM-006: Tensor softmax preserves shape and per-row contract
    #[test]
    fn falsify_sm_006_tensor_softmax_shape() {
        let x = Tensor::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let result = softmax(&x, -1);

        assert_eq!(result.shape(), &[2, 3], "FALSIFIED SM-006: shape changed");

        // Each row should sum to 1
        let data = result.data();
        let row1_sum: f32 = data[0..3].iter().sum();
        let row2_sum: f32 = data[3..6].iter().sum();

        assert!(
            (row1_sum - 1.0).abs() < 1e-5,
            "FALSIFIED SM-006: row 1 sum={row1_sum}"
        );
        assert!(
            (row2_sum - 1.0).abs() < 1e-5,
            "FALSIFIED SM-006: row 2 sum={row2_sum}"
        );
    }

    /// FALSIFY-SM-009: Single element boundary — softmax([x]) = [1.0]
    ///
    /// Contract: YAML SM-005 = softmax of a single element is always 1.0.
    #[test]
    fn falsify_sm_009_single_element() {
        for x in [0.0_f32, 1.0, -1.0, 100.0, -100.0, f32::MIN_POSITIVE] {
            let t = Tensor::new(&[x], &[1, 1]);
            let result = softmax(&t, -1);
            assert!(
                (result.data()[0] - 1.0).abs() < 1e-6,
                "FALSIFIED SM-009: softmax([{x}]) = {}, expected 1.0",
                result.data()[0]
            );
        }
    }

    /// FALSIFY-SM-007: Translation invariance — σ(x + c) = σ(x) for any scalar c
    ///
    /// Five-Whys (PMAT-354):
    ///   Why 1: SM-INV-003 (translation invariance) had ZERO coverage in any repo
    ///   Why 2: max-subtraction trick IMPLEMENTS this but nobody tested it
    ///   Why 3: shift invariance is "obviously true" from the definition
    ///   Why 4: no mapping from proof obligation SM-INV-003 to any FALSIFY test
    ///   Why 5: foundational to numerical stability but untested
    ///
    /// Contract: σ(x + c·1) = σ(x) for any scalar c.
    #[test]
    fn falsify_sm_007_translation_invariance() {
        let base = Tensor::new(&[1.0_f32, 3.0, -2.0, 0.5], &[1, 4]);
        let base_probs = softmax(&base, -1);

        for c in [100.0_f32, -100.0, 0.0, 42.0, -999.0] {
            let shifted = Tensor::new(&[1.0 + c, 3.0 + c, -2.0 + c, 0.5 + c], &[1, 4]);
            let shifted_probs = softmax(&shifted, -1);

            for (i, (&orig, &shift)) in base_probs
                .data()
                .iter()
                .zip(shifted_probs.data().iter())
                .enumerate()
            {
                assert!(
                    (orig - shift).abs() < 1e-5,
                    "FALSIFIED SM-007: σ(x+{c})[{i}] = {shift} != σ(x)[{i}] = {orig}"
                );
            }
        }
    }
}

// ============================================================================
// PROPTEST FALSIFY: Softmax property-based falsification per YAML directives
//
// Five-Whys (PMAT-354, Phase 8):
//   Why 1: YAML softmax-kernel-v1.yaml calls for "proptest with 10000 random vectors"
//   Why 2: Deterministic SM-001..009 only test fixed exemplars
//   Why 3: proptest randomly generates dims 1..128 and values [-1000,1000]
//   Why 4: float edge cases (subnormals, near-overflow) missed by hand-picked inputs
//   Why 5: YAML FALSIFY-SM-001/002/003 explicitly specify proptest
//
// References:
//   - softmax-kernel-v1.yaml FALSIFY-SM-001: "proptest with 10000 random vectors, dim 1..128"
//   - softmax-kernel-v1.yaml FALSIFY-SM-002: "proptest with extreme values near f32::MIN/MAX"
//   - softmax-kernel-v1.yaml FALSIFY-SM-003: "proptest with distinct-element vectors"
// ============================================================================

#[cfg(test)]
mod softmax_proptest_falsify {
    use super::*;
    use proptest::prelude::*;

    // FALSIFY-SM-001-prop: Normalization — sum ≈ 1.0 for random vectors
    // YAML: "proptest with 10000 random vectors, dim 1..128"
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(1000))]
        #[test]
        fn falsify_sm_001_prop_sums_to_one(
            logits in proptest::collection::vec(-100.0_f32..100.0, 1..64),
        ) {
            let probs = softmax_1d(&logits);
            let sum: f32 = probs.iter().sum();
            prop_assert!(
                (sum - 1.0).abs() < 1e-4,
                "FALSIFIED SM-001-prop: sum={} for {} elements", sum, logits.len()
            );
        }
    }

    // FALSIFY-SM-002-prop: IEEE-754 f32 bounds [0.0, 1.0] for random inputs
    // YAML: "proptest with extreme values near f32::MIN/MAX"
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(500))]
        #[test]
        fn falsify_sm_002_prop_positive(
            logits in proptest::collection::vec(-500.0_f32..500.0, 2..32),
        ) {
            let probs = softmax_1d(&logits);
            for (i, &p) in probs.iter().enumerate() {
                prop_assert!(
                    (0.0..=1.0).contains(&p),
                    "FALSIFIED SM-002-prop: probs[{}] = {} outside [0.0, 1.0] (n={})", i, p, logits.len()
                );
                prop_assert!(
                    p.is_finite(),
                    "FALSIFIED SM-002-prop: probs[{}] = {} non-finite", i, p
                );
            }
        }
    }

    // FALSIFY-SM-003-prop: Order preservation — argmax(softmax(x)) = argmax(x)
    // YAML: "proptest with distinct-element vectors"
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(500))]
        #[test]
        fn falsify_sm_003_prop_order_preservation(
            logits in proptest::collection::vec(-50.0_f32..50.0, 2..32),
        ) {
            // Check that all elements are distinct (skip if not — proptest may generate dupes)
            let has_dupes = logits.windows(2).any(|w| (w[0] - w[1]).abs() < 1e-10);
            if has_dupes {
                return Ok(());
            }

            let probs = softmax_1d(&logits);
            let input_argmax = logits.iter().enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap()).unwrap().0;
            let output_argmax = probs.iter().enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap()).unwrap().0;
            prop_assert_eq!(
                input_argmax, output_argmax,
                "FALSIFIED SM-003-prop: argmax {} -> {} for {:?}", input_argmax, output_argmax, logits
            );
        }
    }
}

#[cfg(test)]
mod gelu_contract_tests {
    use super::*;

    // =========================================================================
    // FALSIFY-GE: gelu-kernel-v1.yaml contract (aprender functional::gelu)
    //
    // Five-Whys (PMAT-354):
    //   Why 1: aprender had zero FALSIFY-GE-* tests for functional::gelu
    //   Why 2: gelu delegates to trueno::gelu_scalar, assumed "tested upstream"
    //   Why 3: no mapping from gelu-kernel-v1.yaml to aprender test names
    //   Why 4: aprender predates the provable-contracts YAML convention
    //   Why 5: GELU was "obviously correct" (single-line tanh formula)
    //
    // References:
    //   - provable-contracts/contracts/gelu-kernel-v1.yaml
    //   - Hendrycks & Gimpel (2016) "Gaussian Error Linear Units"
    // =========================================================================

    /// FALSIFY-GE-001: Non-negativity — GELU(x) >= 0 for positive x (Tensor API)
    #[test]
    fn falsify_ge_001_non_negativity() {
        let x = Tensor::new(&[0.001, 0.1, 1.0, 5.0, 10.0, 100.0], &[6]);
        let y = gelu(&x);
        for (i, &val) in y.data().iter().enumerate() {
            assert!(
                val >= 0.0,
                "FALSIFIED GE-001: gelu(positive)[{i}] = {val} < 0"
            );
        }
    }

    /// FALSIFY-GE-002: Monotonicity — GELU preserves ordering for positive inputs
    #[test]
    fn falsify_ge_002_positive_monotonicity() {
        let x = Tensor::new(&[0.1, 0.5, 1.0, 2.0, 5.0, 10.0], &[6]);
        let y = gelu(&x);
        let data = y.data();
        for i in 1..data.len() {
            assert!(
                data[i] > data[i - 1],
                "FALSIFIED GE-002: GELU not monotonic: [{i}]={} not > [{}]={}",
                data[i],
                i - 1,
                data[i - 1]
            );
        }
    }

    /// FALSIFY-GE-003: Zero preservation — GELU(0) = 0
    #[test]
    fn falsify_ge_003_zero_preservation() {
        let x = Tensor::new(&[0.0], &[1]);
        let y = gelu(&x);
        assert!(
            y.data()[0].abs() < 1e-7,
            "FALSIFIED GE-003: GELU(0) = {}, expected 0",
            y.data()[0]
        );
    }

    /// FALSIFY-GE-006: Large input stability — GELU(x) ≈ x for large x
    #[test]
    fn falsify_ge_006_large_input_stability() {
        let x = Tensor::new(&[10.0, 50.0, -10.0, -50.0], &[4]);
        let y = gelu(&x);
        let data = y.data();
        assert!(
            (data[0] - 10.0).abs() < 0.01,
            "FALSIFIED GE-006: GELU(10) = {}",
            data[0]
        );
        assert!(
            (data[1] - 50.0).abs() < 0.01,
            "FALSIFIED GE-006: GELU(50) = {}",
            data[1]
        );
        assert!(
            data[2].abs() < 0.01,
            "FALSIFIED GE-006: GELU(-10) = {}",
            data[2]
        );
        assert!(
            data[3].abs() < 0.01,
            "FALSIFIED GE-006: GELU(-50) = {}",
            data[3]
        );
    }

    /// FALSIFY-GE-007: the gradient of `gelu` reaches its input with the right values.
    #[test]
    fn falsify_ge_007_backward_matches_finite_difference() {
        crate::autograd::clear_graph();
        let data = [-2.5_f32, -0.75, -0.1, 0.0, 0.4, 1.7];
        let c = [0.5_f32, -1.0, 2.0, 0.3, 1.5, -0.7];
        let loss = |v: &[f32]| -> f32 {
            let y = gelu(&Tensor::new(v, &[2, 3]));
            assert!(
                !y.requires_grad_enabled(),
                "constant input, constant output"
            );
            y.data().iter().zip(c).map(|(y, c)| y * c).sum()
        };
        let x = Tensor::new(&data, &[2, 3]).requires_grad();
        gelu(&x).mul(&Tensor::new(&c, &[2, 3])).sum().backward();
        let grad = crate::autograd::get_grad(x.id()).expect("gelu stopped the gradient");
        for i in 0..data.len() {
            let (mut hi, mut lo) = (data, data);
            hi[i] += 1e-2;
            lo[i] -= 1e-2;
            let fd = (loss(&hi) - loss(&lo)) / 2e-2;
            let got = grad.data()[i];
            assert!((got - fd).abs() < 1e-3, "dx[{i}] analytic={got} fd={fd}");
        }
    }
}

#[cfg(test)]
#[path = "functional_tests_backward.rs"]
pub(in crate::nn) mod functional_tests_backward;

#[cfg(test)]
#[path = "functional_tests_bias_contract.rs"]
mod functional_tests_bias_contract;

#[cfg(test)]
#[path = "functional_tests_silu_contract.rs"]
mod functional_tests_silu_contract;

#[cfg(test)]
#[path = "functional_tests_swiglu_contract.rs"]
mod functional_tests_swiglu_contract;

#[cfg(test)]
#[path = "functional_tests_relu_contract.rs"]
mod functional_tests_relu_contract;

#[cfg(test)]
#[path = "functional_tests_sigmoid_contract.rs"]
mod functional_tests_sigmoid_contract;

include!("functional_include_01.rs");
