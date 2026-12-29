//! Muon optimizer (MomentUm Orthogonalized by Newton-schulz)
//!
//! Implements the Muon optimizer for 2D weight matrices with 5-step quintic
//! Newton-Schulz orthogonalization, Nesterov momentum, decoupled weight decay,
//! Moonshot AI per-parameter RMS scaling (`0.2 * sqrt(max(rows, cols))`), and
//! a decoupled AdamW fallback for 1D / non-matrix parameters.
//!
//! # References
//!
//! - Keller Jordan et al. (2024), "Muon: An optimizer for hidden layers in neural networks"
//! - Moonshot AI (2025), "Muon is Scalable for LLM Training" (arXiv:2502.16982)

use super::Optimizer;
use crate::Tensor;
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

/// Default quintic Newton-Schulz coefficient `a`.
pub const MUON_NS_COEFF_A: f32 = 3.4445;

/// Default quintic Newton-Schulz coefficient `b`.
pub const MUON_NS_COEFF_B: f32 = -4.7750;

/// Default quintic Newton-Schulz coefficient `c`.
pub const MUON_NS_COEFF_C: f32 = 2.0315;

/// Default Frobenius-norm stabilization epsilon for Newton-Schulz orthogonalization.
pub const MUON_NS_DEFAULT_EPS: f32 = 1e-7;

/// Default number of Newton-Schulz orthogonalization iterations.
pub const MUON_NS_DEFAULT_STEPS: usize = 5;

/// Moonshot AI per-parameter RMS scaling constant (`0.2 * sqrt(max(rows, cols))`).
pub const MUON_RMS_SCALE_COEFF: f32 = 0.2;

/// Errors returned by [`Muon`] configuration validation and optimization steps.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum MuonError {
    /// A floating-point hyperparameter is non-finite or outside its valid domain.
    #[error("invalid Muon hyperparameter `{name}` = {value}: {reason}")]
    InvalidHyperparameter {
        /// Hyperparameter name.
        name: &'static str,
        /// Rejected value.
        value: f32,
        /// Human-readable validation failure reason.
        reason: &'static str,
    },

    /// Newton-Schulz iteration count must be at least 1.
    #[error("invalid Newton-Schulz step count {ns_steps}: must be >= 1")]
    InvalidStepCount {
        /// Rejected iteration count.
        ns_steps: usize,
    },

    /// A 2D matrix dimension is zero.
    #[error("invalid matrix dimensions ({rows}, {cols}): dimensions must be > 0")]
    ZeroDimension {
        /// Row count.
        rows: usize,
        /// Column count.
        cols: usize,
    },

    /// Slice or buffer length does not match expected matrix/tensor dimensions.
    #[error("shape mismatch in {context}: expected {expected} elements, got {actual}")]
    ShapeMismatch {
        /// Expected element count.
        expected: usize,
        /// Observed element count.
        actual: usize,
        /// Context describing the mismatched buffer.
        context: &'static str,
    },

    /// Input weights or gradients contain NaN or Inf.
    #[error("non-finite value in {context} at index {index}: {value}")]
    NonFiniteInput {
        /// Context describing the input buffer.
        context: &'static str,
        /// First offending element index.
        index: usize,
        /// Offending non-finite value.
        value: f32,
    },

    /// Computed update or updated weights became non-finite.
    #[error("non-finite value produced in {context} at index {index}: {value}")]
    NonFiniteOutput {
        /// Context describing the output buffer.
        context: &'static str,
        /// First offending element index.
        index: usize,
        /// Offending non-finite value.
        value: f32,
    },
}

/// Configuration for the [`Muon`] optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MuonConfig {
    /// Learning rate (must be finite and `> 0.0`).
    pub lr: f32,
    /// Momentum factor `beta` for 2D Muon updates (finite, in `[0.0, 1.0)`).
    pub beta: f32,
    /// Enable Nesterov lookahead momentum (`G + beta * B`).
    pub nesterov: bool,
    /// Number of Newton-Schulz orthogonalization iterations (default `5`, must be `>= 1`).
    pub ns_steps: usize,
    /// Stabilization epsilon added to Frobenius norm before Newton-Schulz (default `1e-7`).
    pub ns_eps: f32,
    /// Decoupled weight decay coefficient (finite, `>= 0.0`).
    pub weight_decay: f32,
    /// Apply Moonshot AI per-parameter RMS scaling `0.2 * sqrt(max(rows, cols))`.
    pub use_rms_scaling: bool,
    /// AdamW fallback first-moment decay `beta1` for 1D / non-matrix parameters.
    pub beta1: f32,
    /// AdamW fallback second-moment decay `beta2` for 1D / non-matrix parameters.
    pub beta2: f32,
    /// AdamW fallback numerical stability epsilon for 1D / non-matrix parameters.
    pub eps: f32,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            lr: 0.02,
            beta: 0.95,
            nesterov: true,
            ns_steps: MUON_NS_DEFAULT_STEPS,
            ns_eps: MUON_NS_DEFAULT_EPS,
            weight_decay: 0.01,
            use_rms_scaling: true,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }
}

impl MuonConfig {
    /// Create a configuration with the given learning rate and standard Muon defaults.
    #[must_use]
    pub fn new(lr: f32) -> Self {
        Self { lr, ..Self::default() }
    }

    /// Set the Muon momentum coefficient `beta`.
    #[must_use]
    pub fn with_beta(mut self, beta: f32) -> Self {
        self.beta = beta;
        self
    }

    /// Enable or disable Nesterov momentum.
    #[must_use]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }

    /// Set the number of Newton-Schulz iterations.
    #[must_use]
    pub fn with_ns_steps(mut self, ns_steps: usize) -> Self {
        self.ns_steps = ns_steps;
        self
    }

    /// Set the Newton-Schulz Frobenius normalization epsilon.
    #[must_use]
    pub fn with_ns_eps(mut self, ns_eps: f32) -> Self {
        self.ns_eps = ns_eps;
        self
    }

    /// Set the decoupled weight decay coefficient.
    #[must_use]
    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Enable or disable Moonshot AI RMS scaling (`0.2 * sqrt(max(rows, cols))`).
    #[must_use]
    pub fn with_rms_scaling(mut self, use_rms_scaling: bool) -> Self {
        self.use_rms_scaling = use_rms_scaling;
        self
    }

    /// Set the AdamW fallback hyperparameters `(beta1, beta2, eps)` for 1D parameters.
    #[must_use]
    pub fn with_adamw_fallback(mut self, beta1: f32, beta2: f32, eps: f32) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self.eps = eps;
        self
    }

    /// Validate all hyperparameters, failing closed on NaN, Inf, or out-of-range values.
    pub fn validate(&self) -> Result<(), MuonError> {
        check_positive("lr", self.lr)?;
        check_unit_interval("beta", self.beta)?;
        if self.ns_steps == 0 {
            return Err(MuonError::InvalidStepCount { ns_steps: self.ns_steps });
        }
        check_positive("ns_eps", self.ns_eps)?;
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(MuonError::InvalidHyperparameter {
                name: "weight_decay",
                value: self.weight_decay,
                reason: "must be finite and >= 0.0",
            });
        }
        check_unit_interval("beta1", self.beta1)?;
        check_unit_interval("beta2", self.beta2)?;
        check_positive("eps", self.eps)?;
        Ok(())
    }
}

fn check_positive(name: &'static str, value: f32) -> Result<(), MuonError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(MuonError::InvalidHyperparameter {
            name,
            value,
            reason: "must be finite and > 0.0",
        });
    }
    Ok(())
}

fn check_unit_interval(name: &'static str, value: f32) -> Result<(), MuonError> {
    if !value.is_finite() || !(0.0..1.0).contains(&value) {
        return Err(MuonError::InvalidHyperparameter {
            name,
            value,
            reason: "must be finite and in [0.0, 1.0)",
        });
    }
    Ok(())
}

/// Compute Moonshot AI per-parameter RMS scaling factor:
/// `0.2 * sqrt(max(rows, cols))` (arXiv:2502.16982).
///
/// Returns an error if either dimension is zero.
pub fn rms_scale(rows: usize, cols: usize) -> Result<f32, MuonError> {
    if rows == 0 || cols == 0 {
        return Err(MuonError::ZeroDimension { rows, cols });
    }
    Ok(MUON_RMS_SCALE_COEFF * (rows.max(cols) as f32).sqrt())
}

/// Perform 5-step quintic Newton-Schulz orthogonalization on a row-major 2D matrix.
///
/// Computes `X <- a X + b (X X^T) X + c (X X^T)^2 X` with
/// `(a = 3.4445, b = -4.7750, c = 2.0315)` after normalizing by `||M||_F + 1e-7`.
/// Automatically transposes when `rows > cols` so the inner Gram matrix `X X^T`
/// always has size `min(rows, cols) x min(rows, cols)`.
pub fn newton_schulz_5(matrix: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, MuonError> {
    newton_schulz(matrix, rows, cols, MUON_NS_DEFAULT_STEPS, MUON_NS_DEFAULT_EPS)
}

/// Perform configurable-step quintic Newton-Schulz orthogonalization on a row-major 2D matrix.
pub fn newton_schulz(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    steps: usize,
    eps: f32,
) -> Result<Vec<f32>, MuonError> {
    let expected = validate_ns_inputs(matrix, rows, cols, steps, eps)?;
    let norm_sq: f64 = matrix.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if !norm_sq.is_finite() {
        return Err(MuonError::NonFiniteOutput {
            context: "newton_schulz frobenius norm",
            index: 0,
            value: norm_sq as f32,
        });
    }
    let frob_norm = norm_sq.sqrt();
    if frob_norm == 0.0 {
        return Ok(vec![0.0; expected]);
    }

    let inv_norm = (1.0 / (frob_norm + f64::from(eps))) as f32;
    let transposed = rows > cols;
    let (r, c) = if transposed { (cols, rows) } else { (rows, cols) };
    let mut x = scale_and_orient(matrix, rows, cols, inv_norm, transposed);

    let mut gram = vec![0.0_f32; r * r];
    let mut gram_sq = vec![0.0_f32; r * r];
    let mut poly = vec![0.0_f32; r * r];
    let mut next_x = vec![0.0_f32; expected];

    for _ in 0..steps {
        // A = X X^T (r x r symmetric), A^2 = A * A, B = b * A + c * A^2
        matmul_a_bt(&x, r, c, &mut gram);
        matmul_square(&gram, r, &mut gram_sq);
        for k in 0..(r * r) {
            poly[k] = MUON_NS_COEFF_B * gram[k] + MUON_NS_COEFF_C * gram_sq[k];
        }
        // X_next = a * X + B * X
        matmul_add_scaled(&poly, &x, r, c, MUON_NS_COEFF_A, &mut next_x);
        std::mem::swap(&mut x, &mut next_x);
    }

    validate_finite(&x, "newton_schulz output")?;
    Ok(if transposed { transpose_copy(&x, cols, rows) } else { x })
}

fn validate_ns_inputs(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    steps: usize,
    eps: f32,
) -> Result<usize, MuonError> {
    if rows == 0 || cols == 0 {
        return Err(MuonError::ZeroDimension { rows, cols });
    }
    if steps == 0 {
        return Err(MuonError::InvalidStepCount { ns_steps: steps });
    }
    check_positive("ns_eps", eps)?;
    let expected = rows.checked_mul(cols).ok_or(MuonError::ShapeMismatch {
        expected: usize::MAX,
        actual: matrix.len(),
        context: "newton_schulz dimensions overflow",
    })?;
    if matrix.len() != expected {
        return Err(MuonError::ShapeMismatch {
            expected,
            actual: matrix.len(),
            context: "newton_schulz matrix",
        });
    }
    validate_finite(matrix, "newton_schulz input")?;
    Ok(expected)
}

fn scale_and_orient(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    inv_norm: f32,
    transposed: bool,
) -> Vec<f32> {
    if transposed {
        let mut x = vec![0.0_f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                x[j * rows + i] = matrix[i * cols + j] * inv_norm;
            }
        }
        x
    } else {
        matrix.iter().map(|&v| v * inv_norm).collect()
    }
}

fn transpose_copy(matrix: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = matrix[i * cols + j];
        }
    }
    out
}

/// Muon optimizer with hybrid 2D Newton-Schulz and 1D decoupled AdamW updates.
///
/// Register 2D parameter shapes with [`Muon::register_matrix_shape`] before calling
/// [`Optimizer::step`] or [`Muon::try_step`], or invoke [`Muon::step_matrix_2d`] directly
/// on explicit `(rows, cols)` matrices. Unregistered or 1D parameters fall back cleanly
/// to decoupled AdamW.
#[derive(Debug, Clone)]
pub struct Muon {
    config: MuonConfig,
    param_shapes: HashMap<usize, (usize, usize)>,
    momentum_buffers: Vec<Option<Vec<f32>>>,
    adam_m: Vec<Option<Vec<f32>>>,
    adam_v: Vec<Option<Vec<f32>>>,
    adam_steps: Vec<u64>,
    step_count: u64,
    last_error: Option<MuonError>,
}

impl Muon {
    /// Create a new Muon optimizer after validating `config`.
    pub fn new(config: MuonConfig) -> Result<Self, MuonError> {
        config.validate()?;
        Ok(Self {
            config,
            param_shapes: HashMap::new(),
            momentum_buffers: Vec::new(),
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            adam_steps: Vec::new(),
            step_count: 0,
            last_error: None,
        })
    }

    /// Return the current configuration.
    #[must_use]
    pub fn config(&self) -> &MuonConfig {
        &self.config
    }

    /// Return total completed optimizer steps.
    #[must_use]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Return the last validation or runtime error captured by [`Optimizer::step`] or [`Optimizer::set_lr`].
    #[must_use]
    pub fn last_error(&self) -> Option<&MuonError> {
        self.last_error.as_ref()
    }

    /// Register a 2D matrix shape `(rows, cols)` for parameter index `param_idx`.
    ///
    /// Parameters registered with `rows > 1 && cols > 1` receive Newton-Schulz
    /// orthogonalized Muon updates. Parameters without a registered shape (or with
    /// `rows == 1 || cols == 1`) receive the decoupled AdamW fallback.
    pub fn register_matrix_shape(
        &mut self,
        param_idx: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), MuonError> {
        if rows == 0 || cols == 0 {
            return Err(MuonError::ZeroDimension { rows, cols });
        }
        if rows.checked_mul(cols).is_none() {
            return Err(MuonError::ShapeMismatch {
                expected: usize::MAX,
                actual: 0,
                context: "register_matrix_shape overflow",
            });
        }
        self.param_shapes.insert(param_idx, (rows, cols));
        Ok(())
    }

    /// Look up the registered 2D shape for `param_idx`, if any.
    #[must_use]
    pub fn matrix_shape(&self, param_idx: usize) -> Option<(usize, usize)> {
        self.param_shapes.get(&param_idx).copied()
    }

    /// Perform an explicit 2D Muon update on a row-major weight matrix and gradient.
    ///
    /// Validates all inputs and hyperparameters before mutating `weights` or
    /// optimizer state (atomic fail-closed semantics).
    pub fn step_matrix_2d(
        &mut self,
        param_idx: usize,
        weights: &mut [f32],
        grad: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<(), MuonError> {
        self.config.validate()?;
        if rows == 0 || cols == 0 {
            return Err(MuonError::ZeroDimension { rows, cols });
        }
        let expected = rows.checked_mul(cols).ok_or(MuonError::ShapeMismatch {
            expected: usize::MAX,
            actual: weights.len(),
            context: "step_matrix_2d dimensions overflow",
        })?;
        if weights.len() != expected {
            return Err(MuonError::ShapeMismatch {
                expected,
                actual: weights.len(),
                context: "step_matrix_2d weights",
            });
        }
        if grad.len() != expected {
            return Err(MuonError::ShapeMismatch {
                expected,
                actual: grad.len(),
                context: "step_matrix_2d grad",
            });
        }
        validate_finite(weights, "weights")?;
        validate_finite(grad, "grad")?;

        if let Some(Some(existing)) = self.momentum_buffers.get(param_idx) {
            if existing.len() != expected {
                return Err(MuonError::ShapeMismatch {
                    expected,
                    actual: existing.len(),
                    context: "muon momentum buffer",
                });
            }
        }

        let beta = self.config.beta;
        let mut next_buf = vec![0.0_f32; expected];
        if let Some(Some(prev)) = self.momentum_buffers.get(param_idx) {
            for k in 0..expected {
                next_buf[k] = beta * prev[k] + grad[k];
            }
        } else {
            next_buf.copy_from_slice(grad);
        }
        validate_finite(&next_buf, "muon momentum buffer")?;

        let mut ns_input = vec![0.0_f32; expected];
        if self.config.nesterov {
            for k in 0..expected {
                ns_input[k] = grad[k] + beta * next_buf[k];
            }
        } else {
            ns_input.copy_from_slice(&next_buf);
        }
        validate_finite(&ns_input, "muon nesterov momentum")?;

        let ortho = newton_schulz(&ns_input, rows, cols, self.config.ns_steps, self.config.ns_eps)?;
        let scale = if self.config.use_rms_scaling { rms_scale(rows, cols)? } else { 1.0 };
        let step_scale = self.config.lr * scale;
        let decay_factor = 1.0 - self.config.lr * self.config.weight_decay;

        let mut next_weights = vec![0.0_f32; expected];
        for k in 0..expected {
            next_weights[k] = weights[k] * decay_factor - step_scale * ortho[k];
        }
        validate_finite(&next_weights, "muon updated weights")?;

        if self.momentum_buffers.len() <= param_idx {
            self.momentum_buffers.resize(param_idx + 1, None);
        }
        weights.copy_from_slice(&next_weights);
        self.momentum_buffers[param_idx] = Some(next_buf);
        Ok(())
    }

    /// Perform a fallible optimization step over `params`.
    ///
    /// Validates all parameters and gradients before applying any updates so that
    /// an invalid gradient leaves all weights and optimizer buffers untouched.
    pub fn try_step(&mut self, params: &mut [Tensor]) -> Result<(), MuonError> {
        let mut refs: Vec<&mut Tensor> = params.iter_mut().collect();
        self.try_step_refs(&mut refs)
    }

    /// Perform a fallible optimization step over referenced parameters.
    pub fn try_step_refs(&mut self, params: &mut [&mut Tensor]) -> Result<(), MuonError> {
        self.config.validate()?;
        self.validate_batch(params)?;

        for (i, param) in params.iter_mut().enumerate() {
            let grad_opt = param.grad();
            let Some(grad_arr) = grad_opt else {
                continue;
            };
            let grad_vec = array1_to_vec(&grad_arr);
            let mut weight_vec = array1_to_vec(param.data());

            match self.param_shapes.get(&i).copied() {
                Some((rows, cols)) if rows > 1 && cols > 1 => {
                    self.step_matrix_2d(i, &mut weight_vec, &grad_vec, rows, cols)?;
                }
                _ => {
                    self.step_adamw_1d(i, &mut weight_vec, &grad_vec)?;
                }
            }

            write_back_array1(param.data_mut(), &weight_vec);
        }

        self.step_count += 1;
        self.last_error = None;
        Ok(())
    }

    fn validate_batch(&self, params: &[&mut Tensor]) -> Result<(), MuonError> {
        for (i, param) in params.iter().enumerate() {
            let grad_cell = param.grad_cell();
            let grad_borrow = grad_cell.borrow();
            let Some(grad) = grad_borrow.as_ref() else {
                continue;
            };
            let data = param.data();
            if data.len() != grad.len() {
                return Err(MuonError::ShapeMismatch {
                    expected: data.len(),
                    actual: grad.len(),
                    context: "parameter and gradient length",
                });
            }
            if data.is_empty() {
                return Err(MuonError::ZeroDimension { rows: 0, cols: 0 });
            }
            validate_array1_finite(data, "weights")?;
            validate_array1_finite(grad, "grad")?;

            if let Some(&(rows, cols)) = self.param_shapes.get(&i) {
                let expected = rows.checked_mul(cols).ok_or(MuonError::ShapeMismatch {
                    expected: usize::MAX,
                    actual: data.len(),
                    context: "registered shape overflow",
                })?;
                if expected != data.len() {
                    return Err(MuonError::ShapeMismatch {
                        expected,
                        actual: data.len(),
                        context: "registered 2D matrix shape",
                    });
                }
            }
        }
        Ok(())
    }

    fn step_adamw_1d(
        &mut self,
        param_idx: usize,
        weights: &mut [f32],
        grad: &[f32],
    ) -> Result<(), MuonError> {
        let n = weights.len();
        if n == 0 {
            return Err(MuonError::ZeroDimension { rows: 0, cols: 0 });
        }
        if grad.len() != n {
            return Err(MuonError::ShapeMismatch {
                expected: n,
                actual: grad.len(),
                context: "adamw fallback grad",
            });
        }
        validate_finite(weights, "adamw fallback weights")?;
        validate_finite(grad, "adamw fallback grad")?;

        if let Some(Some(existing)) = self.adam_m.get(param_idx) {
            if existing.len() != n {
                return Err(MuonError::ShapeMismatch {
                    expected: n,
                    actual: existing.len(),
                    context: "adamw fallback first moment",
                });
            }
        }
        if let Some(Some(existing)) = self.adam_v.get(param_idx) {
            if existing.len() != n {
                return Err(MuonError::ShapeMismatch {
                    expected: n,
                    actual: existing.len(),
                    context: "adamw fallback second moment",
                });
            }
        }

        let prev_step = self.adam_steps.get(param_idx).copied().unwrap_or(0);
        let next_step = prev_step.saturating_add(1);
        let step_i32 = i32::try_from(next_step).unwrap_or(i32::MAX);

        let beta1 = self.config.beta1;
        let beta2 = self.config.beta2;
        let one_minus_b1 = 1.0 - beta1;
        let one_minus_b2 = 1.0 - beta2;
        let bias_corr1 = 1.0 - beta1.powi(step_i32);
        let bias_corr2 = 1.0 - beta2.powi(step_i32);
        let lr_t = self.config.lr * (bias_corr2.sqrt() / bias_corr1);
        let decay_factor = 1.0 - self.config.lr * self.config.weight_decay;

        let mut next_m = vec![0.0_f32; n];
        let mut next_v = vec![0.0_f32; n];
        let mut next_w = vec![0.0_f32; n];

        let prev_m = self.adam_m.get(param_idx).and_then(Option::as_deref);
        let prev_v = self.adam_v.get(param_idx).and_then(Option::as_deref);

        for k in 0..n {
            let g = grad[k];
            let m_prev = prev_m.map_or(0.0, |m| m[k]);
            let v_prev = prev_v.map_or(0.0, |v| v[k]);
            let m_k = beta1 * m_prev + one_minus_b1 * g;
            let v_k = beta2 * v_prev + one_minus_b2 * g * g;
            let update = lr_t * m_k / (v_k.sqrt() + self.config.eps);
            next_m[k] = m_k;
            next_v[k] = v_k;
            next_w[k] = weights[k] * decay_factor - update;
        }

        validate_finite(&next_m, "adamw fallback first moment")?;
        validate_finite(&next_v, "adamw fallback second moment")?;
        validate_finite(&next_w, "adamw fallback updated weights")?;

        if self.adam_m.len() <= param_idx {
            self.adam_m.resize(param_idx + 1, None);
            self.adam_v.resize(param_idx + 1, None);
            self.adam_steps.resize(param_idx + 1, 0);
        }
        weights.copy_from_slice(&next_w);
        self.adam_m[param_idx] = Some(next_m);
        self.adam_v[param_idx] = Some(next_v);
        self.adam_steps[param_idx] = next_step;
        Ok(())
    }
}

impl Optimizer for Muon {
    fn step(&mut self, params: &mut [Tensor]) {
        if let Err(err) = self.try_step(params) {
            self.last_error = Some(err);
        }
    }

    fn step_refs(&mut self, params: &mut [&mut Tensor]) {
        if let Err(err) = self.try_step_refs(params) {
            self.last_error = Some(err);
        }
    }

    fn lr(&self) -> f32 {
        self.config.lr
    }

    fn set_lr(&mut self, lr: f32) {
        if lr.is_finite() && lr > 0.0 {
            self.config.lr = lr;
        } else {
            self.last_error = Some(MuonError::InvalidHyperparameter {
                name: "lr",
                value: lr,
                reason: "must be finite and > 0.0",
            });
        }
    }
}

fn validate_finite(slice: &[f32], context: &'static str) -> Result<(), MuonError> {
    for (index, &value) in slice.iter().enumerate() {
        if !value.is_finite() {
            return Err(MuonError::NonFiniteInput { context, index, value });
        }
    }
    Ok(())
}

fn validate_array1_finite(arr: &Array1<f32>, context: &'static str) -> Result<(), MuonError> {
    for (index, &value) in arr.iter().enumerate() {
        if !value.is_finite() {
            return Err(MuonError::NonFiniteInput { context, index, value });
        }
    }
    Ok(())
}

fn array1_to_vec(arr: &Array1<f32>) -> Vec<f32> {
    if let Some(slice) = arr.as_slice() {
        slice.to_vec()
    } else {
        arr.iter().copied().collect()
    }
}

fn write_back_array1(dst: &mut Array1<f32>, src: &[f32]) {
    if let Some(slice) = dst.as_slice_mut() {
        slice.copy_from_slice(src);
    } else {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s;
        }
    }
}

/// Compute `out = A * A^T` where `A` is `r x c` row-major and `out` is `r x r`.
fn matmul_a_bt(a: &[f32], r: usize, c: usize, out: &mut [f32]) {
    for i in 0..r {
        let row_i = &a[i * c..(i + 1) * c];
        for j in i..r {
            let row_j = &a[j * c..(j + 1) * c];
            let mut sum = 0.0_f64;
            for k in 0..c {
                sum += f64::from(row_i[k]) * f64::from(row_j[k]);
            }
            let val = sum as f32;
            out[i * r + j] = val;
            out[j * r + i] = val;
        }
    }
}

/// Compute `out = A * A` where `A` is `r x r` symmetric row-major.
fn matmul_square(a: &[f32], r: usize, out: &mut [f32]) {
    for i in 0..r {
        for j in i..r {
            let mut sum = 0.0_f64;
            for k in 0..r {
                sum += f64::from(a[i * r + k]) * f64::from(a[k * r + j]);
            }
            let val = sum as f32;
            out[i * r + j] = val;
            out[j * r + i] = val;
        }
    }
}

/// Compute `out = scale * X + B * X` where `B` is `r x r` and `X` is `r x c`.
fn matmul_add_scaled(b: &[f32], x: &[f32], r: usize, c: usize, scale: f32, out: &mut [f32]) {
    for i in 0..r {
        let b_row = &b[i * r..(i + 1) * r];
        let x_row = &x[i * c..(i + 1) * c];
        let out_row = &mut out[i * c..(i + 1) * c];
        for j in 0..c {
            let mut sum = f64::from(scale) * f64::from(x_row[j]);
            for k in 0..r {
                sum += f64::from(b_row[k]) * f64::from(x[k * c + j]);
            }
            out_row[j] = sum as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn transpose_mat(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut t = vec![0.0_f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                t[j * rows + i] = m[i * cols + j];
            }
        }
        t
    }

    /// Compute `||U^T U - I||_F` when `rows >= cols`, or `||U U^T - I||_F` when `rows < cols`.
    fn orthogonality_error(u: &[f32], rows: usize, cols: usize) -> f32 {
        let (r, mat) =
            if rows >= cols { (cols, transpose_mat(u, rows, cols)) } else { (rows, u.to_vec()) };
        let c = rows.max(cols);
        let mut gram = vec![0.0_f32; r * r];
        matmul_a_bt(&mat, r, c, &mut gram);
        let mut err_sq = 0.0_f64;
        for i in 0..r {
            for j in 0..r {
                let target = if i == j { 1.0_f64 } else { 0.0_f64 };
                let diff = f64::from(gram[i * r + j]) - target;
                err_sq += diff * diff;
            }
        }
        err_sq.sqrt() as f32
    }

    fn off_diagonal_norm(u: &[f32], rows: usize, cols: usize) -> f32 {
        let (r, mat) =
            if rows >= cols { (cols, transpose_mat(u, rows, cols)) } else { (rows, u.to_vec()) };
        let c = rows.max(cols);
        let mut gram = vec![0.0_f32; r * r];
        matmul_a_bt(&mat, r, c, &mut gram);
        let mut err_sq = 0.0_f64;
        for i in 0..r {
            for j in 0..r {
                if i != j {
                    let v = f64::from(gram[i * r + j]);
                    err_sq += v * v;
                }
            }
        }
        err_sq.sqrt() as f32
    }

    #[test]
    fn test_newton_schulz_orthogonality_error() {
        // Well-conditioned 4x4 matrix
        let rows = 4;
        let cols = 4;
        let mut m = vec![0.0_f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                m[i * cols + j] =
                    if i == j { 2.0 + 0.3 * i as f32 } else { 0.15 * ((i + j) as f32).sin() };
            }
        }

        let u = newton_schulz_5(&m, rows, cols).expect("newton_schulz_5 should succeed");
        let err = orthogonality_error(&u, rows, cols);
        let off_diag = off_diagonal_norm(&u, rows, cols);

        // Quintic Muon coefficients map singular values into ~[0.68, 1.15] in 5 steps
        // (not identically 1.0), so U^T U = V f(Sigma)^2 V^T has bounded off-diagonal
        // norm proportional to the singular value spread.
        assert!(err < 1.2, "orthogonality error ||U^T U - I||_F too large: {err}");
        assert!(off_diag < 0.3, "off-diagonal inner products should be bounded: {off_diag}");

        // Compare against raw Frobenius-normalized matrix: NS-5 must reduce orthogonality error.
        let norm: f32 = m.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let normalized: Vec<f32> = m.iter().map(|&v| v / norm).collect();
        let raw_err = orthogonality_error(&normalized, rows, cols);
        assert!(
            err < raw_err,
            "NS-5 error ({err}) should be smaller than Frobenius-normalized error ({raw_err})"
        );
    }

    #[test]
    fn test_newton_schulz_tall_vs_wide_transpose_symmetry() {
        let rows = 6;
        let cols = 3;
        let tall: Vec<f32> =
            (0..(rows * cols)).map(|k| ((k as f32) * 0.73 + 0.1).sin() * 1.5).collect();
        let wide = transpose_mat(&tall, rows, cols);

        let u_tall = newton_schulz_5(&tall, rows, cols).expect("tall NS-5");
        let u_wide = newton_schulz_5(&wide, cols, rows).expect("wide NS-5");
        let u_tall_t = transpose_mat(&u_tall, rows, cols);

        for (i, (&a, &b)) in u_tall_t.iter().zip(u_wide.iter()).enumerate() {
            assert_abs_diff_eq!(a, b, epsilon = 1e-6);
            assert!(a.is_finite(), "element {i} non-finite");
        }

        let err_tall = orthogonality_error(&u_tall, rows, cols);
        let err_wide = orthogonality_error(&u_wide, cols, rows);
        assert_abs_diff_eq!(err_tall, err_wide, epsilon = 1e-5);
    }

    #[test]
    fn test_rms_scale_exactness() {
        // Moonshot AI formula: 0.2 * sqrt(max(rows, cols))
        let cases = [(4, 4, 0.4_f32), (16, 4, 0.8_f32), (4, 16, 0.8_f32), (100, 25, 2.0_f32)];
        for (r, c, expected) in cases {
            let got = rms_scale(r, c).expect("valid dims");
            assert_abs_diff_eq!(got, expected, epsilon = 1e-6);
        }
        assert!(matches!(rms_scale(0, 4), Err(MuonError::ZeroDimension { rows: 0, cols: 4 })));
        assert!(matches!(rms_scale(4, 0), Err(MuonError::ZeroDimension { rows: 4, cols: 0 })));
    }

    #[test]
    fn test_muon_quadratic_convergence_2d_and_1d_hybrid() {
        // Minimize f(W, b) = 0.5 * ||W - W*||_F^2 + 0.5 * ||b - b*||_2^2
        let rows = 4;
        let cols = 3;
        let w_target: Vec<f32> = (0..(rows * cols)).map(|i| (i as f32) * 0.25 - 1.5).collect();
        let b_target: Vec<f32> = vec![1.0, -2.0, 0.5, 1.5];

        let mut params = vec![
            Tensor::from_vec(vec![0.0; rows * cols], true),
            Tensor::from_vec(vec![0.0; rows], true),
        ];

        let config = MuonConfig::new(0.1).with_beta(0.5).with_weight_decay(0.0);
        let mut opt = Muon::new(config).expect("valid config");
        opt.register_matrix_shape(0, rows, cols).expect("valid shape");

        let init_loss_w: f32 = w_target.iter().map(|x| 0.5 * x * x).sum();
        let init_loss_b: f32 = b_target.iter().map(|x| 0.5 * x * x).sum();

        let total_steps = 200;
        for step in 0..total_steps {
            // Muon normalizes 2D updates to ~unit singular values, so decaying LR
            // avoids constant-step orbiting around the quadratic minimum.
            let frac = step as f32 / total_steps as f32;
            opt.set_lr(0.1 * (1.0 - 0.98 * frac));
            let g_w: Vec<f32> =
                params[0].data().iter().zip(w_target.iter()).map(|(&w, &wt)| w - wt).collect();
            let g_b: Vec<f32> =
                params[1].data().iter().zip(b_target.iter()).map(|(&b, &bt)| b - bt).collect();
            params[0].set_grad(Array1::from(g_w));
            params[1].set_grad(Array1::from(g_b));
            opt.try_step(&mut params).expect("step succeeds");
        }

        let final_loss_w: f32 = params[0]
            .data()
            .iter()
            .zip(w_target.iter())
            .map(|(&w, &wt)| 0.5 * (w - wt) * (w - wt))
            .sum();
        let final_loss_b: f32 = params[1]
            .data()
            .iter()
            .zip(b_target.iter())
            .map(|(&b, &bt)| 0.5 * (b - bt) * (b - bt))
            .sum();

        assert!(
            final_loss_w < 0.05 * init_loss_w,
            "2D Muon weights did not converge: final_loss_w={final_loss_w}, init_loss_w={init_loss_w}"
        );
        assert!(
            final_loss_b < 0.05 * init_loss_b,
            "1D AdamW fallback bias did not converge: final_loss_b={final_loss_b}, init_loss_b={init_loss_b}"
        );
        assert_eq!(opt.step_count(), total_steps as u64);
    }

    #[test]
    fn test_muon_zero_grad_applies_only_decoupled_weight_decay() {
        let mut opt = Muon::new(MuonConfig::new(0.1).with_weight_decay(0.2)).expect("valid config");
        let mut weights = vec![1.0, -2.0, 3.0, -4.0];
        let grad = vec![0.0; 4];

        opt.step_matrix_2d(0, &mut weights, &grad, 2, 2).expect("zero grad step");
        // factor = 1 - 0.1 * 0.2 = 0.98
        let expected = [0.98_f32, -1.96, 2.94, -3.92];
        for (&got, &exp) in weights.iter().zip(expected.iter()) {
            assert_abs_diff_eq!(got, exp, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_muon_refuses_invalid_config_and_non_finite_inputs() {
        // Invalid hyperparams
        assert!(Muon::new(MuonConfig::new(0.0)).is_err());
        assert!(Muon::new(MuonConfig::new(-0.01)).is_err());
        assert!(Muon::new(MuonConfig::new(f32::NAN)).is_err());
        assert!(Muon::new(MuonConfig::new(f32::INFINITY)).is_err());
        assert!(Muon::new(MuonConfig::new(0.01).with_beta(1.0)).is_err());
        assert!(Muon::new(MuonConfig::new(0.01).with_beta(-0.1)).is_err());
        assert!(Muon::new(MuonConfig::new(0.01).with_ns_steps(0)).is_err());
        assert!(Muon::new(MuonConfig::new(0.01).with_ns_eps(0.0)).is_err());
        assert!(Muon::new(MuonConfig::new(0.01).with_weight_decay(-0.01)).is_err());
        assert!(Muon::new(MuonConfig::new(0.01).with_adamw_fallback(1.0, 0.999, 1e-8)).is_err());
        assert!(Muon::new(MuonConfig::new(0.01).with_adamw_fallback(0.9, 1.0, 1e-8)).is_err());
        assert!(Muon::new(MuonConfig::new(0.01).with_adamw_fallback(0.9, 0.999, 0.0)).is_err());

        // Non-finite gradient leaves weights untouched (atomic fail-closed)
        let mut opt = Muon::new(MuonConfig::new(0.02)).expect("valid config");
        let original = vec![1.0_f32, 2.0, 3.0, 4.0];
        let mut weights = original.clone();
        let bad_grad = vec![0.1, f32::NAN, 0.3, 0.4];
        let res = opt.step_matrix_2d(0, &mut weights, &bad_grad, 2, 2);
        assert!(matches!(res, Err(MuonError::NonFiniteInput { context: "grad", index: 1, .. })));
        assert_eq!(weights, original);

        let inf_grad = vec![0.1, 0.2, f32::INFINITY, 0.4];
        let res_inf = opt.step_matrix_2d(0, &mut weights, &inf_grad, 2, 2);
        assert!(matches!(
            res_inf,
            Err(MuonError::NonFiniteInput { context: "grad", index: 2, .. })
        ));
        assert_eq!(weights, original);

        // Zero dimensions & shape mismatch
        assert!(matches!(
            opt.step_matrix_2d(0, &mut weights, &[0.1; 4], 0, 4),
            Err(MuonError::ZeroDimension { rows: 0, cols: 4 })
        ));
        assert!(matches!(
            opt.step_matrix_2d(0, &mut weights, &[0.1; 3], 2, 2),
            Err(MuonError::ShapeMismatch { expected: 4, actual: 3, .. })
        ));

        // Optimizer::set_lr rejects NaN/non-positive without corrupting lr
        opt.set_lr(f32::NAN);
        assert_abs_diff_eq!(opt.lr(), 0.02, epsilon = 1e-7);
        assert!(opt.last_error().is_some());
    }
}
