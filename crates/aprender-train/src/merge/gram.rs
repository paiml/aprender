//! Symmetric positive semi-definite Gram matrix `G = X^T X` for RegMean merging.

use super::MergeError;

const SYMMETRY_TOL: f32 = 1e-4;
const CAUCHY_SCHWARZ_TOL: f64 = 1e-5;
const PSD_PIVOT_TOL: f64 = 1e-5;

/// Row-major `d x d` symmetric positive semi-definite Gram matrix `G = X^T X`.
#[derive(Clone, Debug)]
pub struct GramMatrix {
    dim: usize,
    data: Vec<f32>,
}

impl GramMatrix {
    /// Construct, symmetrize, and validate a `dim x dim` symmetric PSD Gram matrix.
    pub fn new(dim: usize, mut data: Vec<f32>) -> Result<Self, MergeError> {
        validate_shape_and_finiteness(dim, &data)?;
        symmetrize_and_check_cs(dim, &mut data)?;
        verify_psd(dim, &data)?;
        Ok(Self { dim, data })
    }

    /// Matrix dimension `d`.
    pub fn dim(&self) -> usize {
        self.dim
    }
    /// Row-major entries of length `dim * dim`.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Compute `G = X^T X` from activation rows `samples[i]` of uniform width `d`.
    pub fn from_activations(samples: &[&[f32]]) -> Result<Self, MergeError> {
        if samples.is_empty() || samples[0].is_empty() {
            return Err(MergeError::InvalidConfig("Activations must be non-empty".into()));
        }
        let dim = samples[0].len();
        let total = dim
            .checked_mul(dim)
            .ok_or_else(|| MergeError::InvalidConfig(format!("Gram dim {dim} overflows")))?;
        let mut acc = vec![0.0f64; total];
        for (r, row) in samples.iter().enumerate() {
            accumulate_row(&mut acc, row, dim, r)?;
        }
        let mut data = Vec::with_capacity(total);
        for v in acc {
            let f = v as f32;
            if !f.is_finite() {
                return Err(MergeError::InvalidConfig("Gram accumulation overflow".into()));
            }
            data.push(f);
        }
        Self::new(dim, data)
    }

    /// Re-validate dimension, finiteness, symmetry, Cauchy-Schwarz, and PSD property.
    pub fn validate(&self) -> Result<(), MergeError> {
        Self::new(self.dim, self.data.clone()).map(|_| ())
    }
}

fn accumulate_row(acc: &mut [f64], row: &[f32], dim: usize, r: usize) -> Result<(), MergeError> {
    if row.len() != dim {
        return Err(MergeError::ShapeMismatch(format!("row {r} len {} != {dim}", row.len())));
    }
    if row.iter().any(|v| !v.is_finite()) {
        return Err(MergeError::InvalidConfig(format!("Non-finite activation at row {r}")));
    }
    for i in 0..dim {
        let xi = f64::from(row[i]);
        for j in i..dim {
            let prod = xi * f64::from(row[j]);
            acc[i * dim + j] += prod;
            if j != i {
                acc[j * dim + i] += prod;
            }
        }
    }
    Ok(())
}

fn validate_shape_and_finiteness(dim: usize, data: &[f32]) -> Result<(), MergeError> {
    let expected = dim
        .checked_mul(dim)
        .filter(|&e| e > 0)
        .ok_or_else(|| MergeError::InvalidConfig(format!("Invalid Gram dim {dim}")))?;
    if data.len() != expected {
        return Err(MergeError::ShapeMismatch(format!(
            "Gram expected {expected} entries ({dim}x{dim}), got {}",
            data.len()
        )));
    }
    if let Some(idx) = data.iter().position(|v| !v.is_finite()) {
        return Err(MergeError::InvalidConfig(format!("Non-finite Gram entry at {idx}")));
    }
    Ok(())
}

fn symmetrize_and_check_cs(dim: usize, data: &mut [f32]) -> Result<(), MergeError> {
    for i in 0..dim {
        let d_ii = data[i * dim + i];
        if d_ii < 0.0 {
            return Err(MergeError::InvalidConfig(format!("Negative Gram diagonal ({i}, {i})")));
        }
        for j in (i + 1)..dim {
            let (a, b) = (data[i * dim + j], data[j * dim + i]);
            if (a - b).abs() > SYMMETRY_TOL * (1.0 + a.abs().max(b.abs())) {
                return Err(MergeError::InvalidConfig(format!("Asymmetric Gram at ({i}, {j})")));
            }
            let sym = (0.5 * (f64::from(a) + f64::from(b))) as f32;
            data[i * dim + j] = sym;
            data[j * dim + i] = sym;
            let bound = f64::from(d_ii) * f64::from(data[j * dim + j]) * (1.0 + CAUCHY_SCHWARZ_TOL);
            if f64::from(sym) * f64::from(sym) > bound {
                return Err(MergeError::InvalidConfig(format!("Cauchy-Schwarz failed ({i}, {j})")));
            }
        }
    }
    Ok(())
}

/// Complete-pivoting Cholesky PSD check; rejects any indefinite matrix while
/// permitting rank-deficient PSD matrices.
fn verify_psd(dim: usize, data: &[f32]) -> Result<(), MergeError> {
    let mut a: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
    let max_diag = (0..dim).map(|i| a[i * dim + i]).fold(0.0f64, f64::max);
    if max_diag == 0.0 {
        return Ok(());
    }
    let tol = PSD_PIVOT_TOL * max_diag;
    for k in 0..dim {
        let pivot_idx = find_psd_pivot(&a, dim, k, tol)?;
        if a[pivot_idx * dim + pivot_idx] <= tol {
            return verify_remaining_zero(&a, dim, k, tol);
        }
        if pivot_idx != k {
            swap_sym_rows_cols(&mut a, dim, k, pivot_idx);
        }
        let piv = a[k * dim + k];
        for i in (k + 1)..dim {
            let aik = a[i * dim + k];
            for j in i..dim {
                let v = a[i * dim + j] - (aik * a[j * dim + k]) / piv;
                a[i * dim + j] = v;
                a[j * dim + i] = v;
            }
        }
    }
    Ok(())
}

fn find_psd_pivot(a: &[f64], dim: usize, k: usize, tol: f64) -> Result<usize, MergeError> {
    let (mut best_idx, mut best_val) = (k, a[k * dim + k]);
    for i in k..dim {
        let d = a[i * dim + i];
        if !d.is_finite() || d < -tol {
            return Err(MergeError::InvalidConfig("Gram matrix is indefinite (not PSD)".into()));
        }
        if d > best_val {
            best_val = d;
            best_idx = i;
        }
    }
    Ok(best_idx)
}

fn verify_remaining_zero(a: &[f64], dim: usize, k: usize, tol: f64) -> Result<(), MergeError> {
    for i in k..dim {
        for j in i..dim {
            let abs_val = a[i * dim + j].abs();
            if abs_val.is_nan() || abs_val > tol {
                return Err(MergeError::InvalidConfig(
                    "Gram matrix is indefinite (not PSD)".into(),
                ));
            }
        }
    }
    Ok(())
}

fn swap_sym_rows_cols(a: &mut [f64], dim: usize, i: usize, j: usize) {
    for c in 0..dim {
        a.swap(i * dim + c, j * dim + c);
    }
    for r in 0..dim {
        a.swap(r * dim + i, r * dim + j);
    }
}

#[cfg(test)]
#[path = "gram_tests.rs"]
mod tests;
