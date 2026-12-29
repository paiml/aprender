//! RegMean (Regression Mean) closed-form Gram-matrix model merging
//!
//! Reference: Jin et al., "Dataless Knowledge Fusion by Merging Weights of Language Models"
//! (ICLR 2023, arXiv:2212.09849).
//!
//! For each linear layer with input activation Gram matrices `G_k = X_k^T X_k` (`d x d`,
//! symmetric positive semi-definite), RegMean computes the closed-form least-squares merge:
//!
//! ```text
//! G_tilde_k = alpha * G_k + (1 - alpha) * diag(G_k)
//! W*        = (sum_k G_tilde_k)^(-1) (sum_k G_tilde_k W_k)
//! ```
//!
//! Parameters without an associated Gram matrix (e.g., biases or normalization scales)
//! are merged by arithmetic averaging across models.

use super::{MergeError, Model};
use crate::autograd::Tensor;
use ndarray::Array1;
use std::collections::HashMap;

/// Relative symmetry tolerance for Gram matrix validation.
const SYMMETRY_TOL: f32 = 1e-4;

/// Tolerance for negative diagonal entries in PSD Gram matrices.
const NEG_DIAG_TOL: f32 = -1e-6;

/// Relative pivot threshold below which a linear system is rejected as singular.
const SINGULAR_PIVOT_TOL: f64 = 1e-10;

/// Absolute scale threshold below which a Gram sum is rejected as zero/singular.
const ZERO_MATRIX_TOL: f64 = 1e-12;

/// Row-major `d x d` symmetric positive semi-definite Gram matrix `G = X^T X`.
#[derive(Clone, Debug)]
pub struct GramMatrix {
    /// Dimension `d` of the `d x d` matrix.
    pub dim: usize,
    /// Row-major entries of length `dim * dim`.
    pub data: Vec<f32>,
}

impl GramMatrix {
    /// Construct and validate a row-major `dim x dim` symmetric PSD Gram matrix.
    pub fn new(dim: usize, data: Vec<f32>) -> Result<Self, MergeError> {
        let gram = Self { dim, data };
        gram.validate()?;
        Ok(gram)
    }

    /// Compute `G = X^T X` from activation rows `samples[i]` of uniform width `d`.
    pub fn from_activations(samples: &[&[f32]]) -> Result<Self, MergeError> {
        if samples.is_empty() {
            return Err(MergeError::InvalidConfig(
                "Cannot compute Gram matrix from empty activation slice".to_string(),
            ));
        }

        let dim = samples[0].len();
        if dim == 0 {
            return Err(MergeError::InvalidConfig(
                "Cannot compute Gram matrix from zero-dimensional activations".to_string(),
            ));
        }

        let total = dim.checked_mul(dim).ok_or_else(|| {
            MergeError::InvalidConfig(format!("Gram matrix dimension {dim} overflows usize"))
        })?;
        let mut acc = vec![0.0f64; total];

        for (row_idx, row) in samples.iter().enumerate() {
            validate_activation_row(row_idx, row, dim)?;
            accumulate_outer_product(&mut acc, row, dim);
        }

        let data: Vec<f32> = acc
            .into_iter()
            .map(|v| {
                let f = v as f32;
                if !f.is_finite() {
                    return Err(MergeError::InvalidConfig(
                        "Gram matrix accumulation overflowed to non-finite value".to_string(),
                    ));
                }
                Ok(f)
            })
            .collect::<Result<Vec<_>, _>>()?;

        Self::new(dim, data)
    }

    /// Validate dimension, length, finiteness, symmetry, and non-negative diagonal.
    pub fn validate(&self) -> Result<(), MergeError> {
        if self.dim == 0 {
            return Err(MergeError::InvalidConfig("Gram matrix dimension must be > 0".to_string()));
        }

        let expected = self.dim.checked_mul(self.dim).ok_or_else(|| {
            MergeError::InvalidConfig(format!("Gram matrix dimension {} overflows usize", self.dim))
        })?;

        if self.data.len() != expected {
            return Err(MergeError::ShapeMismatch(format!(
                "Gram matrix expected {} entries ({}x{}), got {}",
                expected,
                self.dim,
                self.dim,
                self.data.len()
            )));
        }

        if let Some(idx) = self.data.iter().position(|v| !v.is_finite()) {
            return Err(MergeError::InvalidConfig(format!(
                "Gram matrix contains non-finite value at index {idx}"
            )));
        }

        validate_gram_symmetry(&self.data, self.dim)
    }
}

/// Per-model map from parameter name to its input activation Gram matrix.
pub type ModelGrams = HashMap<String, GramMatrix>;

/// Configuration for RegMean model merging.
#[derive(Clone, Debug)]
pub struct RegMeanConfig {
    /// Non-diagonal scaling factor `alpha` in `(0.0, 1.0]`.
    ///
    /// Scales off-diagonal entries of each Gram matrix while preserving the diagonal:
    /// `G_tilde = alpha * G + (1 - alpha) * diag(G)`.
    /// Values `< 1.0` apply Tikhonov-style diagonal shrinkage (typical: `0.9`);
    /// `1.0` computes the exact unregularized RegMean solution.
    pub alpha: f32,
}

impl Default for RegMeanConfig {
    fn default() -> Self {
        Self { alpha: 0.9 }
    }
}

impl RegMeanConfig {
    /// Create a validated RegMean configuration.
    pub fn new(alpha: f32) -> Result<Self, MergeError> {
        let cfg = Self { alpha };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all configuration hyperparameters.
    pub fn validate(&self) -> Result<(), MergeError> {
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha > 1.0 {
            return Err(MergeError::InvalidConfig(format!(
                "RegMean alpha must be finite and in (0.0, 1.0], got {}",
                self.alpha
            )));
        }
        Ok(())
    }
}

/// RegMean merge: closed-form Gram-matrix weighted merge for linear layers.
///
/// For each parameter present in `grams`, weights are treated as a row-major
/// `(d, out_dim)` matrix where `d = gram.dim` and `tensor.len() == d * out_dim`,
/// solving `(sum_k G_tilde_k) W* = sum_k G_tilde_k W_k`. Parameters without Gram
/// matrices are merged by simple averaging.
///
/// # Arguments
/// * `models` - Non-empty slice of models with identical architectures
/// * `grams` - Per-model Gram matrix maps (must have `grams.len() == models.len()`)
/// * `config` - RegMean configuration (`alpha` in `(0.0, 1.0]`)
///
/// # Errors
/// Fails closed on empty models, mismatched lengths/keys/shapes, invalid or
/// asymmetric Gram matrices, singular Gram sums, or non-finite values.
pub fn regmean_merge(
    models: &[Model],
    grams: &[ModelGrams],
    config: &RegMeanConfig,
) -> Result<Model, MergeError> {
    config.validate()?;

    if models.is_empty() {
        return Err(MergeError::InsufficientModels { min: 1, got: 0 });
    }

    if grams.len() != models.len() {
        return Err(MergeError::InvalidConfig(format!(
            "Expected {} Gram maps to match models, got {}",
            models.len(),
            grams.len()
        )));
    }

    let param_names = validate_models_exact(models)?;
    validate_grams_exact(models, grams)?;

    let alpha = f64::from(config.alpha);
    let mut merged = HashMap::with_capacity(param_names.len());

    for name in &param_names {
        if grams[0].contains_key(name) {
            let tensor = regmean_merge_param(models, grams, name, alpha)?;
            merged.insert(name.clone(), tensor);
        } else {
            let tensor = average_param(models, name)?;
            merged.insert(name.clone(), tensor);
        }
    }

    Ok(merged)
}

/// Validate all models have identical key sets, shapes, and finite values.
fn validate_models_exact(models: &[Model]) -> Result<Vec<String>, MergeError> {
    let reference = &models[0];
    let mut param_names: Vec<String> = reference.keys().cloned().collect();
    param_names.sort();

    for (idx, model) in models.iter().enumerate() {
        if model.len() != reference.len() {
            return Err(MergeError::IncompatibleArchitectures(format!(
                "Model {idx} has {} parameters, expected {}",
                model.len(),
                reference.len()
            )));
        }
        for name in &param_names {
            let ref_tensor = reference.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!(
                    "Reference model missing parameter: {name}"
                ))
            })?;
            let tensor = model.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!(
                    "Model {idx} missing parameter: {name}"
                ))
            })?;
            if tensor.len() != ref_tensor.len() {
                return Err(MergeError::ShapeMismatch(format!(
                    "{} (model 0: {}, model {}: {})",
                    name,
                    ref_tensor.len(),
                    idx,
                    tensor.len()
                )));
            }
            if tensor.data().iter().any(|v| !v.is_finite()) {
                return Err(MergeError::InvalidConfig(format!(
                    "Non-finite value (NaN/Inf) in model {idx} parameter {name}"
                )));
            }
        }
    }

    Ok(param_names)
}

/// Validate all Gram maps share identical keys, exist in the models, are valid
/// symmetric PSD matrices, and have dimensions dividing the corresponding tensor length.
fn validate_grams_exact(models: &[Model], grams: &[ModelGrams]) -> Result<(), MergeError> {
    let ref_model = &models[0];
    let ref_grams = &grams[0];

    for (name, ref_gram) in ref_grams {
        let tensor = ref_model.get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!(
                "Gram matrix provided for unknown parameter: {name}"
            ))
        })?;
        ref_gram.validate()?;
        if tensor.len() == 0 || tensor.len() % ref_gram.dim != 0 {
            return Err(MergeError::ShapeMismatch(format!(
                "Parameter {name} length {} is not a positive multiple of Gram dim {}",
                tensor.len(),
                ref_gram.dim
            )));
        }
    }

    for (idx, gram_map) in grams.iter().enumerate().skip(1) {
        if gram_map.len() != ref_grams.len() {
            return Err(MergeError::IncompatibleArchitectures(format!(
                "Model {idx} Gram map has {} entries, expected {}",
                gram_map.len(),
                ref_grams.len()
            )));
        }
        for (name, ref_gram) in ref_grams {
            let gram = gram_map.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!(
                    "Model {idx} missing Gram matrix for parameter: {name}"
                ))
            })?;
            gram.validate()?;
            if gram.dim != ref_gram.dim {
                return Err(MergeError::ShapeMismatch(format!(
                    "Gram matrix for {name} has dim {} in model {idx}, expected {}",
                    gram.dim, ref_gram.dim
                )));
            }
        }
    }

    Ok(())
}

/// Compute closed-form RegMean merge for a single parameter with Gram matrices.
fn regmean_merge_param(
    models: &[Model],
    grams: &[ModelGrams],
    name: &str,
    alpha: f64,
) -> Result<Tensor, MergeError> {
    let first_gram = grams[0].get(name).ok_or_else(|| {
        MergeError::IncompatibleArchitectures(format!("Missing Gram matrix for {name}"))
    })?;
    let first_tensor = models[0].get(name).ok_or_else(|| {
        MergeError::IncompatibleArchitectures(format!("Missing parameter {name}"))
    })?;

    let d = first_gram.dim;
    let total_len = first_tensor.len();
    let out_dim = total_len / d;

    let mut sum_g = vec![0.0f64; d * d];
    let mut sum_gw = vec![0.0f64; d * out_dim];

    for (model, gram_map) in models.iter().zip(grams.iter()) {
        let gram = gram_map.get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("Missing Gram matrix for {name}"))
        })?;
        let w = model
            .get(name)
            .ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!("Missing parameter {name}"))
            })?
            .data();

        for i in 0..d {
            let g_row_off = i * d;
            let gw_row_off = i * out_dim;
            for j in 0..d {
                let raw_g = f64::from(gram.data[g_row_off + j]);
                let g_ij = if i == j { raw_g } else { alpha * raw_g };
                sum_g[g_row_off + j] += g_ij;

                let w_row_off = j * out_dim;
                for c in 0..out_dim {
                    sum_gw[gw_row_off + c] += g_ij * f64::from(w[w_row_off + c]);
                }
            }
        }
    }

    let solved = solve_linear_system(d, out_dim, &sum_g, &sum_gw, name)?;
    let mut out = Array1::zeros(total_len);
    for (idx, val) in solved.into_iter().enumerate() {
        let f = val as f32;
        if !f.is_finite() {
            return Err(MergeError::InvalidConfig(format!(
                "Non-finite merged weight produced for parameter {name}"
            )));
        }
        out[idx] = f;
    }

    Ok(Tensor::new(out, false))
}

/// Arithmetic mean across models for parameters without Gram matrices.
fn average_param(models: &[Model], name: &str) -> Result<Tensor, MergeError> {
    let first = models[0].get(name).ok_or_else(|| {
        MergeError::IncompatibleArchitectures(format!("Missing parameter {name}"))
    })?;
    let n = first.len();
    let mut acc = vec![0.0f64; n];

    for model in models {
        let data = model
            .get(name)
            .ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!("Missing parameter {name}"))
            })?
            .data();
        for (slot, &val) in acc.iter_mut().zip(data.iter()) {
            *slot += f64::from(val);
        }
    }

    let denom = models.len() as f64;
    let mut out = Array1::zeros(n);
    for (i, sum) in acc.into_iter().enumerate() {
        let mean = (sum / denom) as f32;
        if !mean.is_finite() {
            return Err(MergeError::InvalidConfig(format!(
                "Non-finite averaged weight produced for parameter {name}"
            )));
        }
        out[i] = mean;
    }

    Ok(Tensor::new(out, false))
}

/// Solve `A X = B` for row-major `d x d` matrix `A` and `d x m` right-hand side `B`
/// using Gaussian elimination with partial pivoting in `f64`.
///
/// Fails closed if `A` is zero, singular, or produces non-finite entries.
fn solve_linear_system(
    d: usize,
    m: usize,
    a: &[f64],
    b: &[f64],
    param_name: &str,
) -> Result<Vec<f64>, MergeError> {
    let matrix_scale = validate_matrix_scale(a, param_name)?;
    let pivot_tol = SINGULAR_PIVOT_TOL * matrix_scale;
    let mut lu = a.to_vec();
    let mut rhs = b.to_vec();

    // Forward elimination with partial pivoting.
    for col in 0..d {
        let (pivot_row, max_abs) = find_pivot_row(&lu, d, col);
        if !max_abs.is_finite() || max_abs <= pivot_tol {
            return Err(MergeError::InvalidConfig(format!(
                "Gram matrix sum for parameter {param_name} is singular or ill-conditioned at column {col}"
            )));
        }
        if pivot_row != col {
            swap_system_rows(&mut lu, &mut rhs, d, m, col, pivot_row);
        }
        eliminate_column(&mut lu, &mut rhs, d, m, col);
    }

    back_substitute(&lu, &rhs, d, m, pivot_tol, param_name)
}

fn back_substitute(
    lu: &[f64],
    rhs: &[f64],
    d: usize,
    m: usize,
    pivot_tol: f64,
    param_name: &str,
) -> Result<Vec<f64>, MergeError> {
    let mut sol = vec![0.0f64; d * m];
    for i in (0..d).rev() {
        let diag = lu[i * d + i];
        if !diag.is_finite() || diag.abs() <= pivot_tol {
            return Err(MergeError::InvalidConfig(format!(
                "Gram matrix sum for parameter {param_name} is singular during back-substitution"
            )));
        }
        for c in 0..m {
            let mut sum = rhs[i * m + c];
            for j in (i + 1)..d {
                sum -= lu[i * d + j] * sol[j * m + c];
            }
            let x = sum / diag;
            if !x.is_finite() {
                return Err(MergeError::InvalidConfig(format!(
                    "Non-finite solution encountered for parameter {param_name}"
                )));
            }
            sol[i * m + c] = x;
        }
    }
    Ok(sol)
}

fn validate_activation_row(row_idx: usize, row: &[f32], dim: usize) -> Result<(), MergeError> {
    if row.len() != dim {
        return Err(MergeError::ShapeMismatch(format!(
            "activation row {row_idx} has length {}, expected {dim}",
            row.len()
        )));
    }
    if row.iter().any(|v| !v.is_finite()) {
        return Err(MergeError::InvalidConfig(format!(
            "Non-finite activation value at row {row_idx}"
        )));
    }
    Ok(())
}

fn accumulate_outer_product(acc: &mut [f64], row: &[f32], dim: usize) {
    for i in 0..dim {
        let xi = f64::from(row[i]);
        let row_offset = i * dim;
        for j in i..dim {
            let prod = xi * f64::from(row[j]);
            acc[row_offset + j] += prod;
            if j != i {
                acc[j * dim + i] += prod;
            }
        }
    }
}

fn validate_gram_symmetry(data: &[f32], dim: usize) -> Result<(), MergeError> {
    for i in 0..dim {
        let diag = data[i * dim + i];
        if diag < NEG_DIAG_TOL {
            return Err(MergeError::InvalidConfig(format!(
                "Gram matrix diagonal entry ({i}, {i}) = {diag} is negative"
            )));
        }
        for j in (i + 1)..dim {
            let a = data[i * dim + j];
            let b = data[j * dim + i];
            let scale = 1.0 + a.abs().max(b.abs());
            if (a - b).abs() > SYMMETRY_TOL * scale {
                return Err(MergeError::InvalidConfig(format!(
                    "Gram matrix is not symmetric at ({i}, {j}): {a} vs {b}"
                )));
            }
        }
    }
    Ok(())
}

fn validate_matrix_scale(a: &[f64], param_name: &str) -> Result<f64, MergeError> {
    let mut matrix_scale = 0.0f64;
    for &v in a {
        if !v.is_finite() {
            return Err(MergeError::InvalidConfig(format!(
                "Non-finite entry in Gram sum for parameter {param_name}"
            )));
        }
        matrix_scale = matrix_scale.max(v.abs());
    }
    if matrix_scale <= ZERO_MATRIX_TOL {
        return Err(MergeError::InvalidConfig(format!(
            "Gram matrix sum for parameter {param_name} is zero or singular"
        )));
    }
    Ok(matrix_scale)
}

fn find_pivot_row(lu: &[f64], d: usize, col: usize) -> (usize, f64) {
    let mut pivot_row = col;
    let mut max_abs = lu[col * d + col].abs();
    for row in (col + 1)..d {
        let val = lu[row * d + col].abs();
        if val > max_abs {
            max_abs = val;
            pivot_row = row;
        }
    }
    (pivot_row, max_abs)
}

fn swap_system_rows(
    lu: &mut [f64],
    rhs: &mut [f64],
    d: usize,
    m: usize,
    col: usize,
    pivot_row: usize,
) {
    for j in col..d {
        lu.swap(col * d + j, pivot_row * d + j);
    }
    for c in 0..m {
        rhs.swap(col * m + c, pivot_row * m + c);
    }
}

fn eliminate_column(lu: &mut [f64], rhs: &mut [f64], d: usize, m: usize, col: usize) {
    let pivot = lu[col * d + col];
    for row in (col + 1)..d {
        let factor = lu[row * d + col] / pivot;
        lu[row * d + col] = 0.0;
        for j in (col + 1)..d {
            lu[row * d + j] -= factor * lu[col * d + j];
        }
        for c in 0..m {
            rhs[row * m + c] -= factor * rhs[col * m + c];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_model(entries: &[(&str, Vec<f32>)]) -> Model {
        let mut model = HashMap::new();
        for (name, vals) in entries {
            model.insert((*name).to_string(), Tensor::from_vec(vals.clone(), false));
        }
        model
    }

    /// Solve ordinary least squares `w = (X^T X)^(-1) X^T y` for synthetic tests.
    fn fit_ols(samples: &[&[f32]], targets: &[f32]) -> (Vec<f32>, GramMatrix) {
        let gram = GramMatrix::from_activations(samples).expect("valid activations");
        let d = gram.dim;
        let mut xty = vec![0.0f64; d];
        for (row, &y) in samples.iter().zip(targets.iter()) {
            for j in 0..d {
                xty[j] += f64::from(row[j]) * f64::from(y);
            }
        }
        let g64: Vec<f64> = gram.data.iter().map(|&v| f64::from(v)).collect();
        let w64 = solve_linear_system(d, 1, &g64, &xty, "ols").expect("invertible test Gram");
        let w32: Vec<f32> = w64.into_iter().map(|v| v as f32).collect();
        (w32, gram)
    }

    #[test]
    fn test_regmean_config_and_gram_validation() {
        assert!(RegMeanConfig::new(0.9).is_ok());
        assert!(RegMeanConfig::new(1.0).is_ok());
        assert!(RegMeanConfig::new(1e-4).is_ok());
        assert!(RegMeanConfig::new(0.0).is_err());
        assert!(RegMeanConfig::new(-0.5).is_err());
        assert!(RegMeanConfig::new(1.1).is_err());
        assert!(RegMeanConfig::new(f32::NAN).is_err());
        assert!(RegMeanConfig::new(f32::INFINITY).is_err());

        // Invalid Gram matrices
        assert!(GramMatrix::new(0, vec![]).is_err());
        assert!(GramMatrix::new(2, vec![1.0, 0.0, 0.0]).is_err());
        assert!(GramMatrix::new(2, vec![1.0, 2.0, 0.0, 1.0]).is_err()); // asymmetric
        assert!(GramMatrix::new(2, vec![-1.0, 0.0, 0.0, 1.0]).is_err()); // negative diagonal
        assert!(GramMatrix::new(2, vec![f32::NAN, 0.0, 0.0, 1.0]).is_err());
    }

    #[test]
    fn test_regmean_exact_closed_form_multi_domain_linear_regression() {
        // True linear function y = x . w_true + noise on two strongly anisotropic domains.
        // Domain 1 has high variance on feature 0 and tiny variance on feature 1.
        // Domain 2 has tiny variance on feature 0 and high variance on feature 1.
        let w_true = [2.5f32, -1.5, 0.75];

        let x1_rows: Vec<[f32; 3]> = vec![
            [4.0, 0.1, 0.2],
            [-3.5, 0.2, -0.1],
            [2.0, -0.1, 0.3],
            [-5.0, 0.05, 0.4],
            [3.0, 0.15, -0.2],
        ];
        let noise1 = [0.2f32, -0.3, 0.1, 0.25, -0.15];

        let x2_rows: Vec<[f32; 3]> = vec![
            [0.1, 5.0, -0.2],
            [-0.2, -4.0, 0.3],
            [0.15, 3.5, 1.5],
            [-0.1, -2.5, -2.0],
            [0.05, 4.5, 2.5],
        ];
        let noise2 = [-0.25f32, 0.2, -0.1, 0.15, 0.05];

        let x1_refs: Vec<&[f32]> = x1_rows.iter().map(|r| r.as_slice()).collect();
        let x2_refs: Vec<&[f32]> = x2_rows.iter().map(|r| r.as_slice()).collect();

        let y1: Vec<f32> = x1_rows
            .iter()
            .zip(noise1.iter())
            .map(|(r, &e)| r[0] * w_true[0] + r[1] * w_true[1] + r[2] * w_true[2] + e)
            .collect();
        let y2: Vec<f32> = x2_rows
            .iter()
            .zip(noise2.iter())
            .map(|(r, &e)| r[0] * w_true[0] + r[1] * w_true[1] + r[2] * w_true[2] + e)
            .collect();

        let (w1, g1) = fit_ols(&x1_refs, &y1);
        let (w2, g2) = fit_ols(&x2_refs, &y2);

        // Compute joint OLS directly over combined dataset [X1; X2].
        let mut x_joint: Vec<&[f32]> = Vec::new();
        x_joint.extend_from_slice(&x1_refs);
        x_joint.extend_from_slice(&x2_refs);
        let mut y_joint = Vec::new();
        y_joint.extend_from_slice(&y1);
        y_joint.extend_from_slice(&y2);
        let (w_joint, _) = fit_ols(&x_joint, &y_joint);

        let m1 = make_model(&[("linear.weight", w1.clone()), ("linear.bias", vec![1.0])]);
        let m2 = make_model(&[("linear.weight", w2.clone()), ("linear.bias", vec![3.0])]);

        let mut grams1 = HashMap::new();
        grams1.insert("linear.weight".to_string(), g1);
        let mut grams2 = HashMap::new();
        grams2.insert("linear.weight".to_string(), g2);

        let cfg = RegMeanConfig::new(1.0).expect("valid config");
        let merged = regmean_merge(&[m1, m2], &[grams1, grams2], &cfg).expect("merge ok");

        let w_merged = merged["linear.weight"].data();
        for i in 0..3 {
            assert!(
                (w_merged[i] - w_joint[i]).abs() < 1e-4,
                "RegMean must exactly recover joint OLS at index {i}: merged={}, joint={}",
                w_merged[i],
                w_joint[i]
            );
        }

        // Verify naive averaging is strictly worse than RegMean vs joint OLS.
        let regmean_err: f32 =
            (0..3).map(|i| (w_merged[i] - w_joint[i]).powi(2)).sum::<f32>().sqrt();
        let naive_err: f32 =
            (0..3).map(|i| (0.5 * (w1[i] + w2[i]) - w_joint[i]).powi(2)).sum::<f32>().sqrt();
        assert!(
            regmean_err < naive_err * 0.01,
            "RegMean error {regmean_err} should be much smaller than naive average error {naive_err}"
        );

        // Non-Gram bias parameter should be averaged: (1.0 + 3.0) / 2 = 2.0
        assert!((merged["linear.bias"].data()[0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_regmean_multi_output_linear_layer() {
        // W in R^{2 x 2}, G1 = diag(10, 1), G2 = diag(1, 10).
        // Closed-form: row 0 -> (10*W1[0] + 1*W2[0])/11, row 1 -> (1*W1[1] + 10*W2[1])/11.
        let m1 = make_model(&[("fc", vec![11.0, 22.0, 0.0, 0.0])]);
        let m2 = make_model(&[("fc", vec![0.0, 0.0, 33.0, 44.0])]);

        let mut g1 = HashMap::new();
        g1.insert("fc".to_string(), GramMatrix::new(2, vec![10.0, 0.0, 0.0, 1.0]).expect("gram"));
        let mut g2 = HashMap::new();
        g2.insert("fc".to_string(), GramMatrix::new(2, vec![1.0, 0.0, 0.0, 10.0]).expect("gram"));

        let cfg = RegMeanConfig::new(1.0).expect("valid config");
        let merged = regmean_merge(&[m1, m2], &[g1, g2], &cfg).expect("merge ok");
        let w = merged["fc"].data();

        assert!((w[0] - 10.0).abs() < 1e-5);
        assert!((w[1] - 20.0).abs() < 1e-5);
        assert!((w[2] - 30.0).abs() < 1e-5);
        assert!((w[3] - 40.0).abs() < 1e-5);
    }

    #[test]
    fn test_regmean_alpha_regularizes_rank_deficient_off_diagonals() {
        // Rank-1 Gram matrix [[1, 1], [1, 1]] is singular at alpha = 1.0,
        // but becomes strictly positive definite at alpha = 0.8 ([[1, 0.8], [0.8, 1]]).
        let m1 = make_model(&[("w", vec![2.0, 4.0])]);
        let m2 = make_model(&[("w", vec![6.0, 8.0])]);

        let rank1 = GramMatrix::new(2, vec![1.0, 1.0, 1.0, 1.0]).expect("valid PSD gram");
        let mut g1 = HashMap::new();
        g1.insert("w".to_string(), rank1.clone());
        let mut g2 = HashMap::new();
        g2.insert("w".to_string(), rank1);

        let exact_cfg = RegMeanConfig::new(1.0).expect("valid config");
        assert!(
            matches!(
                regmean_merge(&[m1.clone(), m2.clone()], &[g1.clone(), g2.clone()], &exact_cfg),
                Err(MergeError::InvalidConfig(_))
            ),
            "singular Gram sum at alpha=1.0 must fail closed"
        );

        let reg_cfg = RegMeanConfig::new(0.8).expect("valid config");
        let merged = regmean_merge(&[m1, m2], &[g1, g2], &reg_cfg).expect("regularized merge ok");
        let w = merged["w"].data();
        assert!((w[0] - 4.0).abs() < 1e-5);
        assert!((w[1] - 6.0).abs() < 1e-5);
    }

    #[test]
    fn test_regmean_rejects_invalid_inputs() {
        let m1 = make_model(&[("w", vec![1.0, 2.0])]);
        let g_eye = GramMatrix::new(2, vec![1.0, 0.0, 0.0, 1.0]).expect("valid gram");
        let mut gm = HashMap::new();
        gm.insert("w".to_string(), g_eye);
        let cfg = RegMeanConfig::default();

        // Empty models
        assert!(matches!(
            regmean_merge(&[], &[], &cfg),
            Err(MergeError::InsufficientModels { min: 1, got: 0 })
        ));

        // Mismatched grams length
        assert!(matches!(
            regmean_merge(&[m1.clone()], &[], &cfg),
            Err(MergeError::InvalidConfig(_))
        ));

        // Non-finite model weight
        let nan_model = make_model(&[("w", vec![f32::NAN, 1.0])]);
        assert!(matches!(
            regmean_merge(&[nan_model], &[gm.clone()], &cfg),
            Err(MergeError::InvalidConfig(_))
        ));

        // Zero Gram matrix (singular)
        let mut gm_zero = HashMap::new();
        gm_zero
            .insert("w".to_string(), GramMatrix::new(2, vec![0.0, 0.0, 0.0, 0.0]).expect("gram"));
        assert!(matches!(
            regmean_merge(&[m1.clone()], &[gm_zero], &cfg),
            Err(MergeError::InvalidConfig(_))
        ));

        // Dimension mismatch (3x3 Gram for length-2 tensor)
        let mut gm_bad_dim = HashMap::new();
        gm_bad_dim.insert(
            "w".to_string(),
            GramMatrix::new(3, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).expect("gram"),
        );
        assert!(matches!(
            regmean_merge(&[m1], &[gm_bad_dim], &cfg),
            Err(MergeError::ShapeMismatch(_))
        ));
    }
}
