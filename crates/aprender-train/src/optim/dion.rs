//! Dion optimizer (Distributed Orthonormalized Updates)
//!
//! Implements the Dion low-rank orthonormalized momentum optimizer using
//! amortized randomized power iteration, Modified Gram-Schmidt QR
//! orthonormalization (`rank <= min(rows, cols)`), error-feedback momentum,
//! decoupled weight decay, and a deterministic PRNG seed.
//!
//! # References
//!
//! - Ahn, Xu, Abreu, Langford (2025), "Dion: Distributed Orthonormalized Updates"
//!   (arXiv:2504.05295)

use super::Optimizer;
use crate::Tensor;
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

/// Errors returned by [`Dion`] configuration validation and optimization steps.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum DionError {
    /// A floating-point hyperparameter is non-finite or outside its valid domain.
    #[error("invalid Dion hyperparameter `{name}` = {value}: {reason}")]
    InvalidHyperparameter {
        /// Hyperparameter name.
        name: &'static str,
        /// Rejected value.
        value: f32,
        /// Human-readable validation failure reason.
        reason: &'static str,
    },

    /// Low-rank target `rank` must be at least 1.
    #[error("invalid Dion rank {rank}: must be >= 1")]
    InvalidRank {
        /// Rejected rank.
        rank: usize,
    },

    /// Power iteration count must be at least 1.
    #[error("invalid Dion power_iters {power_iters}: must be >= 1")]
    InvalidPowerIters {
        /// Rejected iteration count.
        power_iters: usize,
    },

    /// A 2D matrix dimension is zero.
    #[error("invalid matrix dimensions ({rows}, {cols}): dimensions must be > 0")]
    ZeroDimension {
        /// Row count.
        rows: usize,
        /// Column count.
        cols: usize,
    },

    /// Requested rank exceeds `min(rows, cols)`.
    #[error("Dion rank {rank} exceeds min(rows={rows}, cols={cols})")]
    RankExceedsDimension {
        /// Requested low-rank dimension.
        rank: usize,
        /// Matrix row count.
        rows: usize,
        /// Matrix column count.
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

    /// Input weights, gradients, or basis contain NaN or Inf.
    #[error("non-finite value in {context} at index {index}: {value}")]
    NonFiniteInput {
        /// Context describing the input buffer.
        context: &'static str,
        /// First offending element index.
        index: usize,
        /// Offending non-finite value.
        value: f32,
    },

    /// Computed factorization or updated weights became non-finite.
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

/// Configuration for the [`Dion`] optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DionConfig {
    /// Learning rate (finite, `> 0.0`).
    pub lr: f32,
    /// Error-feedback momentum decay `mu` (finite, in `[0.0, 1.0)`).
    pub momentum: f32,
    /// Low-rank approximation target `r` (must satisfy `1 <= rank <= min(rows, cols)`).
    pub rank: usize,
    /// Number of randomized power iterations per step (default `1`, must be `>= 1`).
    pub power_iters: usize,
    /// Decoupled weight decay coefficient (finite, `>= 0.0`).
    pub weight_decay: f32,
    /// Numerical stability epsilon for Gram-Schmidt column normalization (finite, `> 0.0`).
    pub eps: f32,
    /// Deterministic PRNG seed for initializing right-basis projections `Q`.
    pub seed: u64,
    /// Scale 2D orthonormalized updates by `sqrt(rows / cols)` (arXiv:2504.05295).
    pub use_dim_scaling: bool,
    /// AdamW fallback first-moment decay `beta1` for 1D / non-matrix parameters.
    pub beta1: f32,
    /// AdamW fallback second-moment decay `beta2` for 1D / non-matrix parameters.
    pub beta2: f32,
    /// AdamW fallback numerical stability epsilon for 1D / non-matrix parameters.
    pub adam_eps: f32,
}

impl Default for DionConfig {
    fn default() -> Self {
        Self {
            lr: 0.01,
            momentum: 0.95,
            rank: 16,
            power_iters: 1,
            weight_decay: 0.01,
            eps: 1e-7,
            seed: 42,
            use_dim_scaling: true,
            beta1: 0.9,
            beta2: 0.999,
            adam_eps: 1e-8,
        }
    }
}

impl DionConfig {
    /// Create a configuration with the given learning rate and target rank.
    #[must_use]
    pub fn new(lr: f32, rank: usize) -> Self {
        Self { lr, rank, ..Self::default() }
    }

    /// Set the error-feedback momentum coefficient.
    #[must_use]
    pub fn with_momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
    }

    /// Set the number of power iterations per step.
    #[must_use]
    pub fn with_power_iters(mut self, power_iters: usize) -> Self {
        self.power_iters = power_iters;
        self
    }

    /// Set the decoupled weight decay coefficient.
    #[must_use]
    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Set the Gram-Schmidt numerical stability epsilon.
    #[must_use]
    pub fn with_eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// Set the deterministic PRNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enable or disable `sqrt(rows / cols)` dimension scaling.
    #[must_use]
    pub fn with_dim_scaling(mut self, use_dim_scaling: bool) -> Self {
        self.use_dim_scaling = use_dim_scaling;
        self
    }

    /// Set the AdamW fallback hyperparameters `(beta1, beta2, adam_eps)` for 1D parameters.
    #[must_use]
    pub fn with_adamw_fallback(mut self, beta1: f32, beta2: f32, adam_eps: f32) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self.adam_eps = adam_eps;
        self
    }

    /// Validate all hyperparameters, failing closed on NaN, Inf, or out-of-range values.
    pub fn validate(&self) -> Result<(), DionError> {
        check_dion_positive("lr", self.lr)?;
        check_dion_unit_interval("momentum", self.momentum)?;
        if self.rank == 0 {
            return Err(DionError::InvalidRank { rank: self.rank });
        }
        if self.power_iters == 0 {
            return Err(DionError::InvalidPowerIters { power_iters: self.power_iters });
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(DionError::InvalidHyperparameter {
                name: "weight_decay",
                value: self.weight_decay,
                reason: "must be finite and >= 0.0",
            });
        }
        check_dion_positive("eps", self.eps)?;
        check_dion_unit_interval("beta1", self.beta1)?;
        check_dion_unit_interval("beta2", self.beta2)?;
        check_dion_positive("adam_eps", self.adam_eps)?;
        Ok(())
    }
}

fn check_dion_positive(name: &'static str, value: f32) -> Result<(), DionError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(DionError::InvalidHyperparameter {
            name,
            value,
            reason: "must be finite and > 0.0",
        });
    }
    Ok(())
}

fn check_dion_unit_interval(name: &'static str, value: f32) -> Result<(), DionError> {
    if !value.is_finite() || !(0.0..1.0).contains(&value) {
        return Err(DionError::InvalidHyperparameter {
            name,
            value,
            reason: "must be finite and in [0.0, 1.0)",
        });
    }
    Ok(())
}

/// Result of Dion randomized power-iteration low-rank orthonormalization.
///
/// For input `B` (`rows x cols`) and target rank `r <= min(rows, cols)`:
/// - `p` (`rows x rank`) has orthonormal active columns (`P^T P = I` on active subspace).
/// - `r` (`cols x rank`) equals `B^T P`, so `P R^T` is the rank-`r` projection of `B`.
/// - `q` (`cols x rank`) is the orthonormalized `R`, so `P Q^T` is an orthonormalized
///   rank-`r` update direction and `Q` warm-starts the next step's power iteration.
#[derive(Debug, Clone, PartialEq)]
pub struct DionFactorization {
    /// Left orthonormal factor `P` (`rows x rank`, row-major).
    pub p: Vec<f32>,
    /// Projected right factor `R = B^T P` (`cols x rank`, row-major).
    pub r: Vec<f32>,
    /// Orthonormal right factor `Q = QR(R)` (`cols x rank`, row-major).
    pub q: Vec<f32>,
    /// Matrix row count.
    pub rows: usize,
    /// Matrix column count.
    pub cols: usize,
    /// Target rank.
    pub rank: usize,
    /// Number of non-degenerate orthonormal columns recovered (`<= rank`).
    pub effective_rank: usize,
}

impl DionFactorization {
    /// Reconstruct the low-rank approximation `P R^T` (`rows x cols`, row-major).
    #[must_use]
    pub fn reconstruct(&self) -> Vec<f32> {
        matmul_a_bt(&self.p, &self.r, self.rows, self.cols, self.rank)
    }

    /// Compute the orthonormalized rank-`r` update `P Q^T` (`rows x cols`, row-major).
    #[must_use]
    pub fn orthonormal_update(&self) -> Vec<f32> {
        matmul_a_bt(&self.p, &self.q, self.rows, self.cols, self.rank)
    }
}

/// Orthonormalize the columns of a row-major `rows x cols` matrix in place using
/// two-pass Modified Gram-Schmidt (Kahan-Parlett re-orthogonalization).
///
/// Returns the numerical rank (number of columns with post-projection norm `> eps`).
/// Degenerate columns with norm `<= eps` are zeroed out cleanly without dividing by zero.
pub fn orthonormalize_columns(
    mat: &mut [f32],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<usize, DionError> {
    validate_ortho_inputs(mat, rows, cols, eps)?;

    let eps_f64 = f64::from(eps);
    let mut active_cols = Vec::with_capacity(cols);

    for j in 0..cols {
        // Two-pass Modified Gram-Schmidt for high orthogonality precision in f32.
        orthogonalize_column(mat, rows, cols, j, &active_cols);
        orthogonalize_column(mat, rows, cols, j, &active_cols);

        if normalize_or_zero_column(mat, rows, cols, j, eps_f64) {
            active_cols.push(j);
        }
    }

    validate_finite(mat, "orthonormalize_columns output")?;
    Ok(active_cols.len())
}

fn validate_ortho_inputs(mat: &[f32], rows: usize, cols: usize, eps: f32) -> Result<(), DionError> {
    if rows == 0 || cols == 0 {
        return Err(DionError::ZeroDimension { rows, cols });
    }
    if cols > rows {
        return Err(DionError::RankExceedsDimension { rank: cols, rows, cols: rows });
    }
    check_dion_positive("eps", eps)?;
    let expected = rows.checked_mul(cols).ok_or(DionError::ShapeMismatch {
        expected: usize::MAX,
        actual: mat.len(),
        context: "orthonormalize_columns overflow",
    })?;
    if mat.len() != expected {
        return Err(DionError::ShapeMismatch {
            expected,
            actual: mat.len(),
            context: "orthonormalize_columns matrix",
        });
    }
    validate_finite(mat, "orthonormalize_columns input")
}

fn orthogonalize_column(
    mat: &mut [f32],
    rows: usize,
    cols: usize,
    j: usize,
    active_cols: &[usize],
) {
    for &k in active_cols {
        let mut dot = 0.0_f64;
        for i in 0..rows {
            dot += f64::from(mat[i * cols + k]) * f64::from(mat[i * cols + j]);
        }
        let dot_f32 = dot as f32;
        for i in 0..rows {
            mat[i * cols + j] -= dot_f32 * mat[i * cols + k];
        }
    }
}

fn normalize_or_zero_column(
    mat: &mut [f32],
    rows: usize,
    cols: usize,
    j: usize,
    eps_f64: f64,
) -> bool {
    let mut norm_sq = 0.0_f64;
    for i in 0..rows {
        let v = f64::from(mat[i * cols + j]);
        norm_sq += v * v;
    }
    let norm = norm_sq.sqrt();
    if norm.is_finite() && norm > eps_f64 {
        let inv = (1.0 / norm) as f32;
        for i in 0..rows {
            mat[i * cols + j] *= inv;
        }
        true
    } else {
        for i in 0..rows {
            mat[i * cols + j] = 0.0;
        }
        false
    }
}

/// Perform randomized power iteration + Modified Gram-Schmidt QR orthonormalization
/// on row-major `matrix` (`rows x cols`) with initial right basis `q_init` (`cols x rank`).
pub fn low_rank_orthonormalize(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    q_init: &[f32],
    rank: usize,
    power_iters: usize,
    eps: f32,
) -> Result<DionFactorization, DionError> {
    if rows == 0 || cols == 0 {
        return Err(DionError::ZeroDimension { rows, cols });
    }
    if rank == 0 {
        return Err(DionError::InvalidRank { rank });
    }
    if power_iters == 0 {
        return Err(DionError::InvalidPowerIters { power_iters });
    }
    if rank > rows.min(cols) {
        return Err(DionError::RankExceedsDimension { rank, rows, cols });
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(DionError::InvalidHyperparameter {
            name: "eps",
            value: eps,
            reason: "must be finite and > 0.0",
        });
    }
    let expected_m = rows.checked_mul(cols).ok_or(DionError::ShapeMismatch {
        expected: usize::MAX,
        actual: matrix.len(),
        context: "low_rank_orthonormalize matrix overflow",
    })?;
    if matrix.len() != expected_m {
        return Err(DionError::ShapeMismatch {
            expected: expected_m,
            actual: matrix.len(),
            context: "low_rank_orthonormalize matrix",
        });
    }
    let expected_q = cols.checked_mul(rank).ok_or(DionError::ShapeMismatch {
        expected: usize::MAX,
        actual: q_init.len(),
        context: "low_rank_orthonormalize q_init overflow",
    })?;
    if q_init.len() != expected_q {
        return Err(DionError::ShapeMismatch {
            expected: expected_q,
            actual: q_init.len(),
            context: "low_rank_orthonormalize q_init",
        });
    }
    validate_finite(matrix, "low_rank_orthonormalize matrix")?;
    validate_finite(q_init, "low_rank_orthonormalize q_init")?;

    let mut q = q_init.to_vec();
    let mut p = vec![0.0_f32; rows * rank];
    let mut r = vec![0.0_f32; cols * rank];
    let mut effective_rank = 0;

    for _ in 0..power_iters {
        // P = B * Q  (rows x rank)
        matmul_a_b(matrix, &q, rows, cols, rank, &mut p);
        effective_rank = orthonormalize_columns(&mut p, rows, rank, eps)?;
        // R = B^T * P  (cols x rank)
        matmul_at_b(matrix, &p, rows, cols, rank, &mut r);
        q.copy_from_slice(&r);
        let q_rank = orthonormalize_columns(&mut q, cols, rank, eps)?;
        effective_rank = effective_rank.min(q_rank);
    }

    validate_finite(&p, "dion factor P")?;
    validate_finite(&r, "dion factor R")?;
    validate_finite(&q, "dion factor Q")?;

    Ok(DionFactorization { p, r, q, rows, cols, rank, effective_rank })
}

/// Generate a deterministic orthonormal right-basis matrix `Q` (`cols x rank`, row-major)
/// from `seed` and `salt`.
pub fn init_orthonormal_basis(
    cols: usize,
    rank: usize,
    seed: u64,
    salt: u64,
    eps: f32,
) -> Result<Vec<f32>, DionError> {
    if cols == 0 {
        return Err(DionError::ZeroDimension { rows: cols, cols });
    }
    if rank == 0 {
        return Err(DionError::InvalidRank { rank });
    }
    if rank > cols {
        return Err(DionError::RankExceedsDimension { rank, rows: cols, cols });
    }
    let mut rng = SplitMix64::new(seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut q = vec![0.0_f32; cols * rank];
    for val in &mut q {
        *val = rng.next_gaussian_f32();
    }
    let eff = orthonormalize_columns(&mut q, cols, rank, eps)?;
    if eff < rank {
        // Fallback to deterministic canonical columns if an extreme seed degenerates.
        q.fill(0.0);
        for j in 0..rank {
            q[j * rank + j] = 1.0;
        }
    }
    Ok(q)
}

/// Dion low-rank orthonormalized momentum optimizer.
///
/// Register 2D parameter shapes with [`Dion::register_matrix_shape`] before calling
/// [`Optimizer::step`] or [`Dion::try_step`], or invoke [`Dion::step_matrix_2d`] directly
/// on explicit `(rows, cols)` matrices. Unregistered or 1D parameters fall back cleanly
/// to decoupled AdamW.
#[derive(Debug, Clone)]
pub struct Dion {
    config: DionConfig,
    param_shapes: HashMap<usize, (usize, usize)>,
    momentum_buffers: Vec<Option<Vec<f32>>>,
    q_buffers: Vec<Option<Vec<f32>>>,
    adam_m: Vec<Option<Vec<f32>>>,
    adam_v: Vec<Option<Vec<f32>>>,
    adam_steps: Vec<u64>,
    step_count: u64,
    last_error: Option<DionError>,
}

impl Dion {
    /// Create a new Dion optimizer after validating `config`.
    pub fn new(config: DionConfig) -> Result<Self, DionError> {
        config.validate()?;
        Ok(Self {
            config,
            param_shapes: HashMap::new(),
            momentum_buffers: Vec::new(),
            q_buffers: Vec::new(),
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            adam_steps: Vec::new(),
            step_count: 0,
            last_error: None,
        })
    }

    /// Return the current configuration.
    #[must_use]
    pub fn config(&self) -> &DionConfig {
        &self.config
    }

    /// Return total completed optimizer steps.
    #[must_use]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Return the last validation or runtime error captured by [`Optimizer::step`] or [`Optimizer::set_lr`].
    #[must_use]
    pub fn last_error(&self) -> Option<&DionError> {
        self.last_error.as_ref()
    }

    /// Register a 2D matrix shape `(rows, cols)` for parameter index `param_idx`.
    ///
    /// Fails closed if either dimension is zero, `rows * cols` overflows, or
    /// `config.rank > min(rows, cols)` when `rows > 1 && cols > 1`.
    pub fn register_matrix_shape(
        &mut self,
        param_idx: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), DionError> {
        if rows == 0 || cols == 0 {
            return Err(DionError::ZeroDimension { rows, cols });
        }
        if rows.checked_mul(cols).is_none() {
            return Err(DionError::ShapeMismatch {
                expected: usize::MAX,
                actual: 0,
                context: "register_matrix_shape overflow",
            });
        }
        if rows > 1 && cols > 1 && self.config.rank > rows.min(cols) {
            return Err(DionError::RankExceedsDimension { rank: self.config.rank, rows, cols });
        }
        self.param_shapes.insert(param_idx, (rows, cols));
        Ok(())
    }

    /// Look up the registered 2D shape for `param_idx`, if any.
    #[must_use]
    pub fn matrix_shape(&self, param_idx: usize) -> Option<(usize, usize)> {
        self.param_shapes.get(&param_idx).copied()
    }

    /// Perform an explicit 2D Dion update on a row-major weight matrix and gradient.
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
    ) -> Result<(), DionError> {
        let expected = self.validate_step_2d_inputs(param_idx, weights, grad, rows, cols)?;
        let b = self.build_buffer_b(param_idx, grad, expected)?;
        let decay_factor = 1.0 - self.config.lr * self.config.weight_decay;

        let b_norm_sq: f64 = b.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        if !b_norm_sq.is_finite() {
            return Err(DionError::NonFiniteOutput {
                context: "dion buffer norm",
                index: 0,
                value: b_norm_sq as f32,
            });
        }
        if b_norm_sq == 0.0 {
            return self.apply_zero_grad_decay(param_idx, weights, expected, decay_factor);
        }

        let fact = self.factorize_with_fallback(param_idx, &b, rows, cols)?;

        // Error-feedback momentum: M_t = B_t - (1 - mu) * P R^T
        let pr_t = fact.reconstruct();
        let one_minus_mu = 1.0 - self.config.momentum;
        let next_m: Vec<f32> = (0..expected).map(|k| b[k] - one_minus_mu * pr_t[k]).collect();
        validate_finite(&next_m, "dion error-feedback momentum")?;

        // Orthonormalized weight update: W_t = (1 - lr * wd) * W_{t-1} - lr * scale * P Q^T
        let update = fact.orthonormal_update();
        let dim_scale =
            if self.config.use_dim_scaling { (rows as f32 / cols as f32).sqrt() } else { 1.0 };
        let step_scale = self.config.lr * dim_scale;
        let next_weights: Vec<f32> =
            (0..expected).map(|k| weights[k] * decay_factor - step_scale * update[k]).collect();
        validate_finite(&next_weights, "dion updated weights")?;

        self.ensure_buffer_slot(param_idx);
        weights.copy_from_slice(&next_weights);
        self.momentum_buffers[param_idx] = Some(next_m);
        self.q_buffers[param_idx] = Some(fact.q);
        Ok(())
    }

    fn validate_step_2d_inputs(
        &self,
        param_idx: usize,
        weights: &[f32],
        grad: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<usize, DionError> {
        self.config.validate()?;
        if rows == 0 || cols == 0 {
            return Err(DionError::ZeroDimension { rows, cols });
        }
        let rank = self.config.rank;
        if rank > rows.min(cols) {
            return Err(DionError::RankExceedsDimension { rank, rows, cols });
        }
        let expected = rows.checked_mul(cols).ok_or(DionError::ShapeMismatch {
            expected: usize::MAX,
            actual: weights.len(),
            context: "step_matrix_2d dimensions overflow",
        })?;
        if weights.len() != expected {
            return Err(DionError::ShapeMismatch {
                expected,
                actual: weights.len(),
                context: "step_matrix_2d weights",
            });
        }
        if grad.len() != expected {
            return Err(DionError::ShapeMismatch {
                expected,
                actual: grad.len(),
                context: "step_matrix_2d grad",
            });
        }
        validate_finite(weights, "weights")?;
        validate_finite(grad, "grad")?;
        self.validate_existing_buffers(param_idx, expected, cols * rank)?;
        Ok(expected)
    }

    fn validate_existing_buffers(
        &self,
        param_idx: usize,
        expected: usize,
        expected_q: usize,
    ) -> Result<(), DionError> {
        if let Some(Some(existing)) = self.momentum_buffers.get(param_idx) {
            if existing.len() != expected {
                return Err(DionError::ShapeMismatch {
                    expected,
                    actual: existing.len(),
                    context: "dion momentum buffer",
                });
            }
        }
        if let Some(Some(existing_q)) = self.q_buffers.get(param_idx) {
            if existing_q.len() != expected_q {
                return Err(DionError::ShapeMismatch {
                    expected: expected_q,
                    actual: existing_q.len(),
                    context: "dion Q basis buffer",
                });
            }
        }
        Ok(())
    }

    fn build_buffer_b(
        &self,
        param_idx: usize,
        grad: &[f32],
        expected: usize,
    ) -> Result<Vec<f32>, DionError> {
        let b = if let Some(Some(prev_m)) = self.momentum_buffers.get(param_idx) {
            (0..expected).map(|k| prev_m[k] + grad[k]).collect()
        } else {
            grad.to_vec()
        };
        validate_finite(&b, "dion buffer B")?;
        Ok(b)
    }

    fn ensure_buffer_slot(&mut self, param_idx: usize) {
        if self.momentum_buffers.len() <= param_idx {
            self.momentum_buffers.resize(param_idx + 1, None);
            self.q_buffers.resize(param_idx + 1, None);
        }
    }

    fn apply_zero_grad_decay(
        &mut self,
        param_idx: usize,
        weights: &mut [f32],
        expected: usize,
        decay_factor: f32,
    ) -> Result<(), DionError> {
        let next_weights: Vec<f32> = weights.iter().map(|&w| w * decay_factor).collect();
        validate_finite(&next_weights, "dion updated weights")?;
        self.ensure_buffer_slot(param_idx);
        weights.copy_from_slice(&next_weights);
        self.momentum_buffers[param_idx] = Some(vec![0.0_f32; expected]);
        Ok(())
    }

    fn factorize_with_fallback(
        &self,
        param_idx: usize,
        b: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<DionFactorization, DionError> {
        let rank = self.config.rank;
        let q_init = if let Some(Some(prev_q)) = self.q_buffers.get(param_idx) {
            prev_q.clone()
        } else {
            init_orthonormal_basis(cols, rank, self.config.seed, param_idx as u64, self.config.eps)?
        };
        let fact = low_rank_orthonormalize(
            b,
            rows,
            cols,
            &q_init,
            rank,
            self.config.power_iters,
            self.config.eps,
        )?;
        if fact.effective_rank > 0 {
            return Ok(fact);
        }
        // If warm-started Q was orthogonal to a rotated B, re-seed deterministically once.
        let fresh_salt = (param_idx as u64)
            .wrapping_add(self.step_count.wrapping_add(1).wrapping_mul(0x517C_C1B7_2722_0A95));
        let fresh_q =
            init_orthonormal_basis(cols, rank, self.config.seed, fresh_salt, self.config.eps)?;
        low_rank_orthonormalize(
            b,
            rows,
            cols,
            &fresh_q,
            rank,
            self.config.power_iters,
            self.config.eps,
        )
    }

    /// Perform a fallible optimization step over `params`.
    ///
    /// Validates all parameters and gradients before mutating any weights or state.
    pub fn try_step(&mut self, params: &mut [Tensor]) -> Result<(), DionError> {
        let mut refs: Vec<&mut Tensor> = params.iter_mut().collect();
        self.try_step_refs(&mut refs)
    }

    /// Perform a fallible optimization step over referenced parameters.
    pub fn try_step_refs(&mut self, params: &mut [&mut Tensor]) -> Result<(), DionError> {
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

    fn validate_batch(&self, params: &[&mut Tensor]) -> Result<(), DionError> {
        for (i, param) in params.iter().enumerate() {
            self.validate_single_param(i, param)?;
        }
        Ok(())
    }

    fn validate_single_param(&self, i: usize, param: &Tensor) -> Result<(), DionError> {
        let grad_cell = param.grad_cell();
        let grad_borrow = grad_cell.borrow();
        let Some(grad) = grad_borrow.as_ref() else {
            return Ok(());
        };
        let data = param.data();
        if data.len() != grad.len() {
            return Err(DionError::ShapeMismatch {
                expected: data.len(),
                actual: grad.len(),
                context: "parameter and gradient length",
            });
        }
        if data.is_empty() {
            return Err(DionError::ZeroDimension { rows: 0, cols: 0 });
        }
        validate_array1_finite(data, "weights")?;
        validate_array1_finite(grad, "grad")?;
        if let Some(&(rows, cols)) = self.param_shapes.get(&i) {
            self.validate_registered_shape(data.len(), rows, cols)?;
        }
        Ok(())
    }

    fn validate_registered_shape(
        &self,
        actual_len: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), DionError> {
        let expected = rows.checked_mul(cols).ok_or(DionError::ShapeMismatch {
            expected: usize::MAX,
            actual: actual_len,
            context: "registered shape overflow",
        })?;
        if expected != actual_len {
            return Err(DionError::ShapeMismatch {
                expected,
                actual: actual_len,
                context: "registered 2D matrix shape",
            });
        }
        if rows > 1 && cols > 1 && self.config.rank > rows.min(cols) {
            return Err(DionError::RankExceedsDimension { rank: self.config.rank, rows, cols });
        }
        Ok(())
    }

    fn step_adamw_1d(
        &mut self,
        param_idx: usize,
        weights: &mut [f32],
        grad: &[f32],
    ) -> Result<(), DionError> {
        let n = weights.len();
        if n == 0 {
            return Err(DionError::ZeroDimension { rows: 0, cols: 0 });
        }
        if grad.len() != n {
            return Err(DionError::ShapeMismatch {
                expected: n,
                actual: grad.len(),
                context: "dion 1d fallback grad",
            });
        }
        validate_finite(weights, "dion 1d fallback weights")?;
        validate_finite(grad, "dion 1d fallback grad")?;

        if let Some(Some(existing)) = self.adam_m.get(param_idx) {
            if existing.len() != n {
                return Err(DionError::ShapeMismatch {
                    expected: n,
                    actual: existing.len(),
                    context: "dion 1d fallback first moment",
                });
            }
        }
        if let Some(Some(existing)) = self.adam_v.get(param_idx) {
            if existing.len() != n {
                return Err(DionError::ShapeMismatch {
                    expected: n,
                    actual: existing.len(),
                    context: "dion 1d fallback second moment",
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
            let update = lr_t * m_k / (v_k.sqrt() + self.config.adam_eps);
            next_m[k] = m_k;
            next_v[k] = v_k;
            next_w[k] = weights[k] * decay_factor - update;
        }

        validate_finite(&next_m, "dion 1d fallback first moment")?;
        validate_finite(&next_v, "dion 1d fallback second moment")?;
        validate_finite(&next_w, "dion 1d fallback updated weights")?;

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

impl Optimizer for Dion {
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
            self.last_error = Some(DionError::InvalidHyperparameter {
                name: "lr",
                value: lr,
                reason: "must be finite and > 0.0",
            });
        }
    }
}

/// Deterministic SplitMix64 PRNG for reproducible right-basis initialization.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit_f64(&mut self) -> f64 {
        // 53-bit uniform in [0, 1)
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn next_gaussian_f32(&mut self) -> f32 {
        let u1 = (self.next_unit_f64() + 1e-12).min(1.0);
        let u2 = self.next_unit_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        (radius * theta.cos()) as f32
    }
}

fn validate_finite(slice: &[f32], context: &'static str) -> Result<(), DionError> {
    for (index, &value) in slice.iter().enumerate() {
        if !value.is_finite() {
            return Err(DionError::NonFiniteInput { context, index, value });
        }
    }
    Ok(())
}

fn validate_array1_finite(arr: &Array1<f32>, context: &'static str) -> Result<(), DionError> {
    for (index, &value) in arr.iter().enumerate() {
        if !value.is_finite() {
            return Err(DionError::NonFiniteInput { context, index, value });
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

/// Compute `out = A * B` where `A` is `m x k`, `B` is `k x n`, `out` is `m x n` (row-major).
fn matmul_a_b(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let out_row = &mut out[i * n..(i + 1) * n];
        for j in 0..n {
            let mut sum = 0.0_f64;
            for p in 0..k {
                sum += f64::from(a_row[p]) * f64::from(b[p * n + j]);
            }
            out_row[j] = sum as f32;
        }
    }
}

/// Compute `out = A^T * B` where `A` is `m x k`, `B` is `m x n`, `out` is `k x n` (row-major).
fn matmul_at_b(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    for i in 0..k {
        let out_row = &mut out[i * n..(i + 1) * n];
        for j in 0..n {
            let mut sum = 0.0_f64;
            for p in 0..m {
                sum += f64::from(a[p * k + i]) * f64::from(b[p * n + j]);
            }
            out_row[j] = sum as f32;
        }
    }
}

/// Compute `A * B^T` where `A` is `m x r` and `B` is `n x r` (returns `m x n` row-major).
fn matmul_a_bt(a: &[f32], b: &[f32], m: usize, n: usize, r: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for i in 0..m {
        let a_row = &a[i * r..(i + 1) * r];
        for j in 0..n {
            let b_row = &b[j * r..(j + 1) * r];
            let mut sum = 0.0_f64;
            for k in 0..r {
                sum += f64::from(a_row[k]) * f64::from(b_row[k]);
            }
            out[i * n + j] = sum as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    /// Compute `||X^T X - I_r||_F` for a `rows x r` row-major matrix.
    fn column_orthonormality_error(x: &[f32], rows: usize, r: usize) -> f32 {
        let mut gram = vec![0.0_f32; r * r];
        matmul_at_b(x, x, rows, r, r, &mut gram);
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

    fn frob_diff(a: &[f32], b: &[f32]) -> f32 {
        let sq: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum();
        sq.sqrt() as f32
    }

    #[test]
    fn test_dion_low_rank_orthonormality_and_exact_rank_reconstruction() {
        // Construct an exact rank-2 matrix B = U * V^T of size 6x5
        let rows = 6;
        let cols = 5;
        let true_rank = 2;
        let u: Vec<f32> =
            (0..(rows * true_rank)).map(|i| ((i as f32) * 0.61 + 0.2).sin()).collect();
        let v: Vec<f32> =
            (0..(cols * true_rank)).map(|i| ((i as f32) * 0.93 - 0.3).cos() * 2.0).collect();
        let b = matmul_a_bt(&u, &v, rows, cols, true_rank);

        let q0 = init_orthonormal_basis(cols, true_rank, 123, 0, 1e-7).expect("init Q0");
        let fact = low_rank_orthonormalize(&b, rows, cols, &q0, true_rank, 1, 1e-7)
            .expect("factorization succeeds");

        assert_eq!(fact.effective_rank, true_rank);
        let err_p = column_orthonormality_error(&fact.p, rows, true_rank);
        let err_q = column_orthonormality_error(&fact.q, cols, true_rank);
        assert!(err_p < 1e-5, "||P^T P - I||_F too large: {err_p}");
        assert!(err_q < 1e-5, "||Q^T Q - I||_F too large: {err_q}");

        // Exact rank-2 matrix must be reconstructed to machine precision by P R^T
        let recon = fact.reconstruct();
        let recon_err = frob_diff(&b, &recon);
        assert!(recon_err < 1e-4, "low-rank reconstruction error too large: {recon_err}");
    }

    #[test]
    fn test_dion_full_rank_reconstruction_tall_and_wide() {
        for (rows, cols) in [(5, 3), (3, 5), (4, 4)] {
            let r = rows.min(cols);
            let b: Vec<f32> =
                (0..(rows * cols)).map(|k| ((k as f32) * 0.47 + 0.3).sin() * 2.5).collect();
            let q0 = init_orthonormal_basis(cols, r, 7, 1, 1e-7).expect("init Q0");
            let fact = low_rank_orthonormalize(&b, rows, cols, &q0, r, 1, 1e-7)
                .expect("full-rank factorization");
            assert_eq!(fact.effective_rank, r);
            assert!(column_orthonormality_error(&fact.p, rows, r) < 1e-5);
            assert!(column_orthonormality_error(&fact.q, cols, r) < 1e-5);
            assert!(
                frob_diff(&b, &fact.reconstruct()) < 1e-4,
                "full-rank reconstruction failed for ({rows}, {cols})"
            );
        }
    }

    #[test]
    fn test_dion_deterministic_seed_reproducibility() {
        let rows = 6;
        let cols = 4;
        let grad: Vec<f32> = (0..(rows * cols)).map(|i| ((i as f32) * 0.31).sin()).collect();

        let cfg = DionConfig::new(0.02, 2).with_seed(999).with_weight_decay(0.01);
        let mut opt_a = Dion::new(cfg).expect("opt_a");
        let mut opt_b = Dion::new(cfg).expect("opt_b");

        let mut w_a = vec![1.0_f32; rows * cols];
        let mut w_b = vec![1.0_f32; rows * cols];

        for _ in 0..5 {
            opt_a.step_matrix_2d(0, &mut w_a, &grad, rows, cols).expect("step a");
            opt_b.step_matrix_2d(0, &mut w_b, &grad, rows, cols).expect("step b");
        }

        assert_eq!(w_a, w_b, "identical seeds must produce bit-identical weights");
    }

    #[test]
    fn test_dion_quadratic_convergence() {
        // Minimize f(W, b) = 0.5 * ||W - W*||_F^2 + 0.5 * ||b - b*||_2^2
        let rows = 4;
        let cols = 4;
        let w_target: Vec<f32> = (0..(rows * cols)).map(|i| (i as f32) * 0.3 - 2.0).collect();
        let b_target: Vec<f32> = vec![1.5, -1.0, 2.0, -0.5];

        let mut params = vec![
            Tensor::from_vec(vec![0.0; rows * cols], true),
            Tensor::from_vec(vec![0.0; rows], true),
        ];

        let cfg = DionConfig::new(0.03, 2).with_momentum(0.9).with_weight_decay(0.0).with_seed(77);
        let mut opt = Dion::new(cfg).expect("valid config");
        opt.register_matrix_shape(0, rows, cols).expect("valid shape");

        let init_loss_w: f32 = w_target.iter().map(|x| 0.5 * x * x).sum();
        let init_loss_b: f32 = b_target.iter().map(|x| 0.5 * x * x).sum();

        for _ in 0..160 {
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
            "Dion 2D weights did not converge: final={final_loss_w}, init={init_loss_w}"
        );
        assert!(
            final_loss_b < 0.05 * init_loss_b,
            "Dion 1D fallback bias did not converge: final={final_loss_b}, init={init_loss_b}"
        );
        assert_eq!(opt.step_count(), 160);
    }

    #[test]
    fn test_dion_zero_grad_applies_only_decoupled_weight_decay() {
        let cfg = DionConfig::new(0.1, 2).with_weight_decay(0.2);
        let mut opt = Dion::new(cfg).expect("valid config");
        let mut weights = vec![2.0, -4.0, 6.0, -8.0];
        let grad = vec![0.0; 4];

        opt.step_matrix_2d(0, &mut weights, &grad, 2, 2).expect("zero grad step");
        // factor = 1 - 0.1 * 0.2 = 0.98
        let expected = [1.96_f32, -3.92, 5.88, -7.84];
        for (&got, &exp) in weights.iter().zip(expected.iter()) {
            assert_abs_diff_eq!(got, exp, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_dion_refuses_invalid_config_rank_and_non_finite_inputs() {
        // Invalid hyperparams
        assert!(Dion::new(DionConfig::new(0.0, 2)).is_err());
        assert!(Dion::new(DionConfig::new(-0.01, 2)).is_err());
        assert!(Dion::new(DionConfig::new(f32::NAN, 2)).is_err());
        assert!(Dion::new(DionConfig::new(f32::INFINITY, 2)).is_err());
        assert!(Dion::new(DionConfig::new(0.01, 0)).is_err());
        assert!(Dion::new(DionConfig::new(0.01, 2).with_momentum(1.0)).is_err());
        assert!(Dion::new(DionConfig::new(0.01, 2).with_momentum(-0.1)).is_err());
        assert!(Dion::new(DionConfig::new(0.01, 2).with_power_iters(0)).is_err());
        assert!(Dion::new(DionConfig::new(0.01, 2).with_weight_decay(-0.01)).is_err());
        assert!(Dion::new(DionConfig::new(0.01, 2).with_eps(0.0)).is_err());
        assert!(Dion::new(DionConfig::new(0.01, 2).with_adamw_fallback(1.0, 0.999, 1e-8)).is_err());

        // Rank > min(rows, cols) refused
        let mut opt = Dion::new(DionConfig::new(0.01, 4)).expect("valid config");
        let original = vec![1.0_f32; 6];
        let mut weights = original.clone();
        assert!(matches!(
            opt.step_matrix_2d(0, &mut weights, &[0.1; 6], 2, 3),
            Err(DionError::RankExceedsDimension { rank: 4, rows: 2, cols: 3 })
        ));
        assert_eq!(weights, original);

        // Non-finite gradient leaves weights untouched
        let mut opt2 = Dion::new(DionConfig::new(0.01, 2)).expect("valid config");
        let bad_grad = vec![0.1, 0.2, f32::NAN, 0.4, 0.5, 0.6];
        assert!(matches!(
            opt2.step_matrix_2d(0, &mut weights, &bad_grad, 2, 3),
            Err(DionError::NonFiniteInput { context: "grad", index: 2, .. })
        ));
        assert_eq!(weights, original);

        let inf_grad = vec![0.1, 0.2, 0.3, f32::NEG_INFINITY, 0.5, 0.6];
        assert!(matches!(
            opt2.step_matrix_2d(0, &mut weights, &inf_grad, 2, 3),
            Err(DionError::NonFiniteInput { context: "grad", index: 3, .. })
        ));
        assert_eq!(weights, original);

        // Zero dims & shape mismatch
        assert!(matches!(
            opt2.step_matrix_2d(0, &mut weights, &[0.1; 6], 0, 6),
            Err(DionError::ZeroDimension { rows: 0, cols: 6 })
        ));
        assert!(matches!(
            opt2.step_matrix_2d(0, &mut weights, &[0.1; 5], 2, 3),
            Err(DionError::ShapeMismatch { expected: 6, actual: 5, .. })
        ));

        // Optimizer::set_lr fails closed on NaN/non-positive
        opt2.set_lr(f32::NAN);
        assert_abs_diff_eq!(opt2.lr(), 0.01, epsilon = 1e-7);
        assert!(opt2.last_error().is_some());
    }
}
