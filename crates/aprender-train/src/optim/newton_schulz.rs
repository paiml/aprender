//! Quintic Newton-Schulz orthogonalization kernel for the Muon optimizer.
//!
//! References:
//! - Keller Jordan et al. (2024), "Muon: An optimizer for hidden layers in neural networks"
//! - Moonshot AI (2025), "Muon is Scalable for LLM Training" (arXiv:2502.16982)

use super::hybrid_util::{
    check_positive, checked_matrix_len, validate_finite_input, validate_finite_output, HybridError,
};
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

/// Errors returned by `Muon` configuration validation and optimization steps.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum MuonError {
    /// A floating-point hyperparameter is non-finite or outside its valid domain.
    #[error("invalid Muon hyperparameter `{name}` = {value}: {reason}")]
    InvalidHyperparameter { name: &'static str, value: f32, reason: &'static str },
    /// Newton-Schulz iteration count must be at least 1.
    #[error("invalid Newton-Schulz step count {ns_steps}: must be >= 1")]
    InvalidStepCount { ns_steps: usize },
    /// A 2D matrix dimension is zero.
    #[error("invalid matrix dimensions ({rows}, {cols}): dimensions must be > 0")]
    ZeroDimension { rows: usize, cols: usize },
    /// Slice or buffer length does not match expected matrix/tensor dimensions.
    #[error("shape mismatch in {context}: expected {expected} elements, got {actual}")]
    ShapeMismatch { expected: usize, actual: usize, context: &'static str },
    /// Input weights or gradients contain NaN or Inf.
    #[error("non-finite value in {context} at index {index}: {value}")]
    NonFiniteInput { context: &'static str, index: usize, value: f32 },
    /// Computed update or updated weights became non-finite.
    #[error("non-finite value produced in {context} at index {index}: {value}")]
    NonFiniteOutput { context: &'static str, index: usize, value: f32 },
}

impl From<HybridError> for MuonError {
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

/// Compute Moonshot AI per-parameter RMS scaling factor `0.2 * sqrt(max(rows, cols))`.
pub fn rms_scale(rows: usize, cols: usize) -> Result<f32, MuonError> {
    if rows == 0 || cols == 0 {
        return Err(MuonError::ZeroDimension { rows, cols });
    }
    Ok((f64::from(MUON_RMS_SCALE_COEFF) * (rows.max(cols) as f64).sqrt()) as f32)
}

/// Perform 5-step quintic Newton-Schulz orthogonalization on a row-major 2D matrix.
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
    if steps == 0 {
        return Err(MuonError::InvalidStepCount { ns_steps: steps });
    }
    check_positive("ns_eps", eps)?;
    let expected =
        checked_matrix_len(rows, cols, matrix.len(), "newton_schulz dimensions overflow")?;
    if matrix.len() != expected {
        return Err(MuonError::ShapeMismatch {
            expected,
            actual: matrix.len(),
            context: "newton_schulz matrix",
        });
    }
    validate_finite_input(matrix, "newton_schulz input")?;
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
    let denom = frob_norm + f64::from(eps);
    let transposed = rows > cols;
    let (r, c) = if transposed { (cols, rows) } else { (rows, cols) };
    let mut x = scale_and_orient(matrix, rows, cols, denom, transposed);
    let (mut gram, mut gram_sq, mut poly) = (vec![0.0; r * r], vec![0.0; r * r], vec![0.0; r * r]);
    let mut next_x = vec![0.0_f32; expected];
    for _ in 0..steps {
        matmul_a_bt(&x, r, c, &mut gram);
        matmul_square(&gram, r, &mut gram_sq);
        for k in 0..(r * r) {
            poly[k] = MUON_NS_COEFF_B * gram[k] + MUON_NS_COEFF_C * gram_sq[k];
        }
        matmul_add_scaled(&poly, &x, r, c, MUON_NS_COEFF_A, &mut next_x);
        std::mem::swap(&mut x, &mut next_x);
    }
    validate_finite_output(&x, "newton_schulz output")?;
    Ok(if transposed { transpose_copy(&x, cols, rows) } else { x })
}

fn scale_and_orient(m: &[f32], rows: usize, cols: usize, denom: f64, transposed: bool) -> Vec<f32> {
    if !transposed {
        return m.iter().map(|&v| (f64::from(v) / denom) as f32).collect();
    }
    let mut x = vec![0.0_f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            x[j * rows + i] = (f64::from(m[i * cols + j]) / denom) as f32;
        }
    }
    x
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

pub(crate) fn matmul_a_bt(a: &[f32], r: usize, c: usize, out: &mut [f32]) {
    for i in 0..r {
        let row_i = &a[i * c..(i + 1) * c];
        for j in i..r {
            let row_j = &a[j * c..(j + 1) * c];
            let s: f64 = row_i.iter().zip(row_j).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
            out[i * r + j] = s as f32;
            out[j * r + i] = s as f32;
        }
    }
}

fn matmul_square(a: &[f32], r: usize, out: &mut [f32]) {
    for i in 0..r {
        for j in i..r {
            let s: f64 = (0..r).map(|k| f64::from(a[i * r + k]) * f64::from(a[k * r + j])).sum();
            out[i * r + j] = s as f32;
            out[j * r + i] = s as f32;
        }
    }
}

fn matmul_add_scaled(b: &[f32], x: &[f32], r: usize, c: usize, scale: f32, out: &mut [f32]) {
    for i in 0..r {
        let (b_row, x_row) = (&b[i * r..(i + 1) * r], &x[i * c..(i + 1) * c]);
        let out_row = &mut out[i * c..(i + 1) * c];
        for j in 0..c {
            let dot: f64 = (0..r).map(|k| f64::from(b_row[k]) * f64::from(x[k * c + j])).sum();
            out_row[j] = (f64::from(scale) * f64::from(x_row[j]) + dot) as f32;
        }
    }
}

#[cfg(test)]
#[path = "newton_schulz_tests.rs"]
mod tests;
