//! Shared deterministic PRNG and exact model validation helpers for model merging.

use super::{MergeError, Model};
use std::f64::consts::TAU;

/// Deterministic SplitMix64 PRNG with uniform and Box-Muller Gaussian sampling
/// (zero external dependencies).
#[derive(Clone, Debug)]
pub(crate) struct SplitMix64 {
    state: u64,
    spare_normal: Option<f64>,
}

impl SplitMix64 {
    /// Initialize PRNG from a 64-bit seed.
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed, spare_normal: None }
    }

    /// Generate the next pseudo-random `u64`.
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0.0, 1.0)` using the top 24 bits of precision.
    pub(crate) fn next_f32(&mut self) -> f32 {
        let bits = self.next_u64() >> 40;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Uniform `f64` in `[0.0, 1.0)` using the top 53 bits of IEEE-754 mantissa precision.
    pub(crate) fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal `N(0, 1)` sample via Box-Muller transform.
    pub(crate) fn next_normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare_normal = Some(radius * theta.sin());
        radius * theta.cos()
    }
}

/// Validate that `models` (and optional `base`) are non-empty, contain at least one
/// parameter, share identical key sets and tensor shapes, and have exclusively finite
/// entries. Returns parameter names sorted lexicographically for deterministic ordering.
pub(crate) fn validate_models_exact(
    models: &[Model],
    base: Option<&Model>,
) -> Result<Vec<String>, MergeError> {
    if models.is_empty() {
        return Err(MergeError::InsufficientModels { min: 1, got: 0 });
    }

    let reference = base.unwrap_or(&models[0]);
    if reference.is_empty() {
        return Err(MergeError::InvalidConfig(
            "Models must contain at least one parameter".to_string(),
        ));
    }

    let mut param_names: Vec<String> = reference.keys().cloned().collect();
    param_names.sort();

    if let Some(base_model) = base {
        validate_finite_tensors(base_model, &param_names, "base")?;
    }

    for (idx, model) in models.iter().enumerate() {
        validate_against_reference(reference, model, &param_names, &format!("model {idx}"))?;
    }

    Ok(param_names)
}

fn validate_finite_tensors(
    model: &Model,
    param_names: &[String],
    label: &str,
) -> Result<(), MergeError> {
    for name in param_names {
        let tensor = model.get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("{label} missing parameter: {name}"))
        })?;
        if tensor.data().iter().any(|v| !v.is_finite()) {
            return Err(MergeError::InvalidConfig(format!(
                "Non-finite value (NaN/Inf) in {label} parameter {name}"
            )));
        }
    }
    Ok(())
}

fn validate_against_reference(
    reference: &Model,
    candidate: &Model,
    param_names: &[String],
    label: &str,
) -> Result<(), MergeError> {
    if candidate.len() != reference.len() {
        return Err(MergeError::IncompatibleArchitectures(format!(
            "{label} has {} parameters, expected {}",
            candidate.len(),
            reference.len()
        )));
    }
    for name in param_names {
        let ref_tensor = reference.get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("Reference missing parameter: {name}"))
        })?;
        let tensor = candidate.get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("{label} missing parameter: {name}"))
        })?;
        if tensor.len() != ref_tensor.len() {
            return Err(MergeError::ShapeMismatch(format!(
                "{} (reference: {}, {}: {})",
                name,
                ref_tensor.len(),
                label,
                tensor.len()
            )));
        }
        if tensor.data().iter().any(|v| !v.is_finite()) {
            return Err(MergeError::InvalidConfig(format!(
                "Non-finite value (NaN/Inf) in {label} parameter {name}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "common_tests.rs"]
mod tests;
