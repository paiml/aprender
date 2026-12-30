//! Orthonormal basis initialization, scale-relative Modified Gram-Schmidt QR, and
//! `ColumnNormalize(R)` with rank-collapse replenishment for Dion (arXiv:2504.05295).

use super::hybrid_util::{self as hu, HybridError};
use thiserror::Error;

/// Errors returned by `Dion` configuration validation, factorization, and optimization steps.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum DionError {
    /// A floating-point hyperparameter is non-finite or outside its valid domain.
    #[error("invalid Dion hyperparameter `{name}` = {value}: {reason}")]
    InvalidHyperparameter { name: &'static str, value: f32, reason: &'static str },
    /// Low-rank target `rank` must be at least 1.
    #[error("invalid Dion rank {rank}: must be >= 1")]
    InvalidRank { rank: usize },
    /// Power iteration count must be at least 1.
    #[error("invalid Dion power_iters {power_iters}: must be >= 1")]
    InvalidPowerIters { power_iters: usize },
    /// A 2D matrix dimension is zero.
    #[error("invalid matrix dimensions ({rows}, {cols}): dimensions must be > 0")]
    ZeroDimension { rows: usize, cols: usize },
    /// Requested rank exceeds `min(rows, cols)`.
    #[error("Dion rank {rank} exceeds min(rows={rows}, cols={cols})")]
    RankExceedsDimension { rank: usize, rows: usize, cols: usize },
    /// Slice or buffer length does not match expected matrix/tensor dimensions.
    #[error("shape mismatch in {context}: expected {expected} elements, got {actual}")]
    ShapeMismatch { expected: usize, actual: usize, context: &'static str },
    /// Input weights, gradients, or basis contain NaN or Inf.
    #[error("non-finite value in {context} at index {index}: {value}")]
    NonFiniteInput { context: &'static str, index: usize, value: f32 },
    /// Computed factorization or updated weights became non-finite.
    #[error("non-finite value produced in {context} at index {index}: {value}")]
    NonFiniteOutput { context: &'static str, index: usize, value: f32 },
}

impl From<HybridError> for DionError {
    fn from(err: HybridError) -> Self {
        use HybridError as H;
        match err {
            H::InvalidHyperparameter(name, value, reason) => {
                Self::InvalidHyperparameter { name, value, reason }
            }
            H::ZeroDimension(rows, cols) => Self::ZeroDimension { rows, cols },
            H::ShapeMismatch(expected, actual, context) => {
                Self::ShapeMismatch { expected, actual, context }
            }
            H::NonFiniteInput(context, index, value) => {
                Self::NonFiniteInput { context, index, value }
            }
            H::NonFiniteOutput(context, index, value) => {
                Self::NonFiniteOutput { context, index, value }
            }
        }
    }
}

/// Two-pass Modified Gram-Schmidt column orthonormalization with scale-relative threshold.
///
/// Uses `rel_eps = eps * ||mat||_F` and `f64` inner products / normalization so neither
/// small gradients (`||mat||_F << eps`) nor large finite matrices suffer cutoff or overflow.
pub fn orthonormalize_columns(
    mat: &mut [f32],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<usize, DionError> {
    let exp = hu::checked_matrix_len(rows, cols, mat.len(), "orthonormalize_columns overflow")?;
    if cols > rows {
        return Err(DionError::RankExceedsDimension { rank: cols, rows, cols });
    }
    hu::check_positive("eps", eps)?;
    if mat.len() != exp {
        return Err(HybridError::ShapeMismatch(exp, mat.len(), "orthonormalize_columns").into());
    }
    hu::validate_finite_input(mat, "orthonormalize_columns input")?;
    let frob = mat.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
    if frob == 0.0 {
        return Ok(0);
    }
    for v in mat.iter_mut() {
        *v = (f64::from(*v) / frob) as f32;
    }
    let rel_eps = f64::from(eps);
    let mut active = Vec::with_capacity(cols);
    for j in 0..cols {
        ortho_col(mat, rows, cols, j, &active);
        ortho_col(mat, rows, cols, j, &active);
        if norm_or_zero_col(mat, rows, cols, j, rel_eps) {
            active.push(j);
        }
    }
    hu::validate_finite_output(mat, "orthonormalize_columns output")?;
    Ok(active.len())
}

fn ortho_col(mat: &mut [f32], rows: usize, cols: usize, j: usize, active: &[usize]) {
    for &k in active {
        let dot: f64 =
            (0..rows).map(|i| f64::from(mat[i * cols + k]) * f64::from(mat[i * cols + j])).sum();
        for i in 0..rows {
            let idx = i * cols + j;
            mat[idx] = (f64::from(mat[idx]) - dot * f64::from(mat[i * cols + k])) as f32;
        }
    }
}

fn norm_or_zero_col(mat: &mut [f32], rows: usize, cols: usize, j: usize, eps: f64) -> bool {
    let norm = (0..rows).map(|i| f64::from(mat[i * cols + j]).powi(2)).sum::<f64>().sqrt();
    let ok = norm.is_finite() && norm > eps;
    for i in 0..rows {
        mat[i * cols + j] = if ok { (f64::from(mat[i * cols + j]) / norm) as f32 } else { 0.0 };
    }
    ok
}

/// Apply Dion Algorithm 1 `ColumnNormalize(R)` independently per column and replenish any
/// collapsed columns (`norm <= rel_eps`) with deterministic unit vectors orthogonal to active
/// columns. Returns the list of collapsed column indices so callers can zero `P`/`R` columns.
pub(crate) fn column_normalize_and_replenish(
    r_scaled: &[f32],
    q: &mut [f32],
    cols: usize,
    rank: usize,
    rel_eps: f64,
    seed: u64,
    salt: u64,
) -> Vec<usize> {
    q.copy_from_slice(r_scaled);
    let (mut active, mut collapsed) = (Vec::with_capacity(rank), Vec::new());
    for j in 0..rank {
        if norm_or_zero_col(q, cols, rank, j, rel_eps) {
            active.push(j);
        } else {
            collapsed.push(j);
        }
    }
    if !collapsed.is_empty() {
        let mut rng = SplitMix64(seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for &j in &collapsed {
            (0..cols).for_each(|i| q[i * rank + j] = rng.next_gaussian_f32());
            ortho_col(q, cols, rank, j, &active);
            ortho_col(q, cols, rank, j, &active);
            if !norm_or_zero_col(q, cols, rank, j, 1e-12) {
                (0..cols).for_each(|i| q[i * rank + j] = if i == j % cols { 1.0 } else { 0.0 });
            }
            active.push(j);
        }
    }
    collapsed
}

/// Generate a deterministic orthonormal right-basis `Q` (`cols x rank`, row-major).
pub fn init_orthonormal_basis(
    cols: usize,
    rank: usize,
    seed: u64,
    salt: u64,
    eps: f32,
) -> Result<Vec<f32>, DionError> {
    if cols == 0 {
        return Err(DionError::ZeroDimension { rows: 0, cols: 0 });
    }
    if rank == 0 {
        return Err(DionError::InvalidRank { rank });
    }
    if rank > cols {
        return Err(DionError::RankExceedsDimension { rank, rows: cols, cols });
    }
    hu::check_positive("eps", eps)?;
    let len = hu::checked_matrix_len(cols, rank, 0, "init_orthonormal_basis overflow")?;
    let mut rng = SplitMix64(seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut q: Vec<f32> = (0..len).map(|_| rng.next_gaussian_f32()).collect();
    if orthonormalize_columns(&mut q, cols, rank, eps)? < rank {
        q.fill(0.0);
        (0..rank).for_each(|j| q[j * rank + j] = 1.0);
    }
    Ok(q)
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_unit_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn next_gaussian_f32(&mut self) -> f32 {
        let (u1, u2) = (1.0 - self.next_unit_f64(), self.next_unit_f64());
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

#[cfg(test)]
#[path = "dion_basis_tests.rs"]
mod tests;
