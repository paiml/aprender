//! RegMean closed-form Gram-matrix model merging (Jin et al., arXiv:2212.09849).
//! Flat 1D tensors with a Gram matrix are row-major `(d_in, d_out)` (`d_in = gram.dim()`).
//! Transpose `(out_dim, in_dim)` weights (e.g., PyTorch linear layers) before merging.

use super::common::validate_models_exact;
use super::{GramMatrix, MergeError, Model};
use crate::autograd::Tensor;
use ndarray::Array1;
use std::collections::HashMap;

const SINGULAR_PIVOT_TOL: f64 = 1e-10;

/// Per-model map from parameter name to its input activation Gram matrix.
pub type ModelGrams = HashMap<String, GramMatrix>;

/// Configuration for RegMean model merging.
#[derive(Clone, Debug)]
pub struct RegMeanConfig {
    /// Non-diagonal scaling factor `alpha` in `[0.0, 1.0]` (`0.0` = diagonal baseline).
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
        if !self.alpha.is_finite() || !(0.0..=1.0).contains(&self.alpha) {
            return Err(MergeError::InvalidConfig(format!(
                "RegMean alpha invalid: {}",
                self.alpha
            )));
        }
        Ok(())
    }
}

/// RegMean merge: closed-form Cholesky solve `(sum_k G_tilde_k) W* = sum_k G_tilde_k W_k`.
pub fn regmean_merge(
    models: &[Model],
    grams: &[ModelGrams],
    config: &RegMeanConfig,
) -> Result<Model, MergeError> {
    config.validate()?;
    let param_names = validate_models_exact(models, None)?;
    if grams.len() != models.len() {
        return Err(MergeError::InvalidConfig("Gram map count must match models".into()));
    }
    validate_grams_exact(models, grams)?;
    let alpha = f64::from(config.alpha);
    let mut merged = HashMap::with_capacity(param_names.len());
    for name in &param_names {
        let t = if grams[0].contains_key(name) {
            regmean_merge_param(models, grams, name, alpha)?
        } else {
            average_param(models, name)?
        };
        merged.insert(name.clone(), t);
    }
    Ok(merged)
}

fn validate_grams_exact(models: &[Model], grams: &[ModelGrams]) -> Result<(), MergeError> {
    let ref_g = &grams[0];
    let mut keys: Vec<&String> = ref_g.keys().collect();
    keys.sort();
    for (idx, gm) in grams.iter().enumerate() {
        if gm.len() != ref_g.len() {
            return Err(MergeError::IncompatibleArchitectures(format!("Model {idx} Gram count")));
        }
        for &name in &keys {
            check_gram(&models[0], ref_g, gm, name)?;
        }
    }
    Ok(())
}

fn check_gram(m0: &Model, rg: &ModelGrams, gm: &ModelGrams, k: &str) -> Result<(), MergeError> {
    let Some(g) = gm.get(k) else {
        return Err(MergeError::IncompatibleArchitectures(format!("Missing Gram: {k}")));
    };
    g.validate()?;
    let Some(t) = m0.get(k) else {
        return Err(MergeError::IncompatibleArchitectures(format!("Unknown Gram: {k}")));
    };
    if g.dim() != rg[k].dim() || t.len() == 0 || t.len() % g.dim() != 0 {
        return Err(MergeError::ShapeMismatch(format!("Gram dim mismatch for {k}")));
    }
    Ok(())
}

fn regmean_merge_param(
    models: &[Model],
    grams: &[ModelGrams],
    name: &str,
    alpha: f64,
) -> Result<Tensor, MergeError> {
    let (d, len) = (grams[0][name].dim(), models[0][name].len());
    let (mut sum_g, mut sum_gw) = (vec![0.0f64; d * d], vec![0.0f64; len]);
    for (model, gm) in models.iter().zip(grams.iter()) {
        add_gram(&mut sum_g, &mut sum_gw, gm[name].data(), model[name].data(), d, alpha);
    }
    to_finite_tensor(cholesky_solve(d, &sum_g, &sum_gw)?, name)
}

fn add_gram(sg: &mut [f64], sgw: &mut [f64], g: &[f32], w: &Array1<f32>, d: usize, alpha: f64) {
    let m = w.len() / d;
    for i in 0..d {
        for j in 0..d {
            let g_ij = f64::from(g[i * d + j]) * if i == j { 1.0 } else { alpha };
            sg[i * d + j] += g_ij;
            for c in 0..m {
                sgw[i * m + c] += g_ij * f64::from(w[j * m + c]);
            }
        }
    }
}

fn average_param(models: &[Model], name: &str) -> Result<Tensor, MergeError> {
    let (mut acc, inv) = (vec![0.0f64; models[0][name].len()], 1.0 / models.len() as f64);
    for model in models {
        for (slot, &val) in acc.iter_mut().zip(model[name].data().iter()) {
            *slot += f64::from(val);
        }
    }
    to_finite_tensor(acc.into_iter().map(|s| s * inv).collect(), name)
}

fn to_finite_tensor(vals: Vec<f64>, name: &str) -> Result<Tensor, MergeError> {
    let mut out = Array1::zeros(vals.len());
    for (i, v) in vals.into_iter().enumerate() {
        out[i] = v as f32;
        if !out[i].is_finite() {
            return Err(MergeError::InvalidConfig(format!("Non-finite output for {name}")));
        }
    }
    Ok(Tensor::new(out, false))
}

/// Solve SPD linear system `A X = B` (`d x d`, `d x m`) via Cholesky `A = L L^T`.
pub(crate) fn cholesky_solve(d: usize, a: &[f64], b: &[f64]) -> Result<Vec<f64>, MergeError> {
    if a.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return Err(MergeError::InvalidConfig("Non-finite Gram linear system".into()));
    }
    let max_diag = (0..d).map(|i| a[i * d + i]).fold(0.0f64, f64::max);
    if max_diag <= f64::MIN_POSITIVE {
        return Err(MergeError::InvalidConfig("Gram sum is zero or singular".into()));
    }
    let tol = SINGULAR_PIVOT_TOL * max_diag;
    let mut l = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..i {
            let dot: f64 = (0..j).map(|k| l[i * d + k] * l[j * d + k]).sum();
            l[i * d + j] = (0.5 * (a[i * d + j] + a[j * d + i]) - dot) / l[j * d + j];
        }
        let diag = a[i * d + i] - (0..i).map(|k| l[i * d + k] * l[i * d + k]).sum::<f64>();
        if !diag.is_finite() || diag <= tol {
            return Err(MergeError::InvalidConfig("Gram sum is not SPD".into()));
        }
        l[i * d + i] = diag.sqrt();
    }
    cholesky_subst(&l, b, d)
}

fn cholesky_subst(l: &[f64], b: &[f64], d: usize) -> Result<Vec<f64>, MergeError> {
    let m = b.len() / d;
    let (mut y, mut x) = (vec![0.0f64; d * m], vec![0.0f64; d * m]);
    for i in 0..d {
        for c in 0..m {
            let s = b[i * m + c] - (0..i).map(|k| l[i * d + k] * y[k * m + c]).sum::<f64>();
            y[i * m + c] = s / l[i * d + i];
        }
    }
    for i in (0..d).rev() {
        for c in 0..m {
            let s = y[i * m + c] - ((i + 1)..d).map(|k| l[k * d + i] * x[k * m + c]).sum::<f64>();
            x[i * m + c] = s / l[i * d + i];
            if !x[i * m + c].is_finite() {
                return Err(MergeError::InvalidConfig("Non-finite Cholesky solution".into()));
            }
        }
    }
    Ok(x)
}

#[cfg(test)]
#[path = "regmean_tests.rs"]
mod tests;
