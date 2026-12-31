//! DELLA (Drop and rEscaLe via sampLing with mAgnitude) merge algorithm
//! (Deep et al., arXiv:2406.11617). Magprune ranks flat 1D tensor deltas
//! tensor-wide rather than per row of 2D weight matrices.

use super::common::{validate_models_exact, SplitMix64};
use super::{MergeError, Model};
use crate::autograd::Tensor;
use ndarray::Array1;
use std::collections::HashMap;

/// Configuration for DELLA model merging.
#[derive(Clone, Debug)]
pub struct DellaConfig {
    /// Base drop probability `p` in `[0.0, 1.0)`.
    pub drop_rate: f32,
    /// Window width `epsilon` in `[0.0, 1.0]` with `[p - eps/2, p + eps/2] ⊂ [0.0, 1.0)`.
    pub epsilon: f32,
    /// Scaling factor `lambda > 0.0` applied to the fused task vector.
    pub lambda: f32,
    /// Deterministic PRNG seed for magnitude-based sampling.
    pub seed: u64,
}

impl Default for DellaConfig {
    fn default() -> Self {
        Self { drop_rate: 0.5, epsilon: 0.2, lambda: 1.0, seed: 42 }
    }
}

impl DellaConfig {
    /// Create a validated DELLA configuration with `lambda = 1.0`.
    pub fn new(drop_rate: f32, epsilon: f32, seed: u64) -> Result<Self, MergeError> {
        let cfg = Self { drop_rate, epsilon, lambda: 1.0, seed };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Set the task-vector scaling factor `lambda > 0.0`.
    pub fn with_lambda(mut self, lambda: f32) -> Result<Self, MergeError> {
        self.lambda = lambda;
        self.validate()?;
        Ok(self)
    }

    /// Set the deterministic PRNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate hyperparameters, including `[p - eps/2, p + eps/2] ⊂ [0.0, 1.0)`.
    pub fn validate(&self) -> Result<(), MergeError> {
        if !self.drop_rate.is_finite() || !(0.0..1.0).contains(&self.drop_rate) {
            return Err(MergeError::InvalidConfig(format!("invalid drop_rate {}", self.drop_rate)));
        }
        if !self.epsilon.is_finite() || !(0.0..=1.0).contains(&self.epsilon) {
            return Err(MergeError::InvalidConfig(format!("invalid epsilon {}", self.epsilon)));
        }
        let p_min = f64::from(self.drop_rate) - 0.5 * f64::from(self.epsilon);
        let p_max = f64::from(self.drop_rate) + 0.5 * f64::from(self.epsilon);
        if p_min < 0.0 || p_max >= 1.0 {
            return Err(MergeError::InvalidConfig(format!(
                "DELLA window [{p_min}, {p_max}] must lie inside [0.0, 1.0)"
            )));
        }
        if !self.lambda.is_finite() || self.lambda <= 0.0 {
            return Err(MergeError::InvalidConfig(format!("invalid lambda {}", self.lambda)));
        }
        Ok(())
    }
}

/// DELLA merge: magnitude-based drop-and-rescale followed by sign election and fusion.
pub fn della_merge(
    models: &[Model],
    base: &Model,
    config: &DellaConfig,
) -> Result<Model, MergeError> {
    config.validate()?;
    let param_names = validate_models_exact(models, Some(base))?;
    let mut rng = SplitMix64::new(config.seed);

    let mut pruned_deltas: Vec<HashMap<String, Array1<f32>>> = Vec::with_capacity(models.len());
    for model in models {
        let mut model_pruned = HashMap::with_capacity(param_names.len());
        for name in &param_names {
            let delta = get_tensor(model, name)?.data() - get_tensor(base, name)?.data();
            if delta.iter().any(|v| !v.is_finite()) {
                return Err(MergeError::InvalidConfig(format!("Non-finite delta for {name}")));
            }
            model_pruned.insert(
                name.clone(),
                magprune_array(&delta, config.drop_rate, config.epsilon, &mut rng)?,
            );
        }
        pruned_deltas.push(model_pruned);
    }

    let mut merged = HashMap::with_capacity(param_names.len());
    for name in &param_names {
        let refs: Vec<&Array1<f32>> = pruned_deltas
            .iter()
            .map(|p| {
                p.get(name)
                    .ok_or_else(|| MergeError::IncompatibleArchitectures(format!("Missing {name}")))
            })
            .collect::<Result<_, _>>()?;
        let merged_data = get_tensor(base, name)?.data() + &elect_and_fuse(&refs, config.lambda)?;
        if merged_data.iter().any(|v| !v.is_finite()) {
            return Err(MergeError::InvalidConfig(format!("Non-finite merged parameter {name}")));
        }
        merged.insert(name.clone(), Tensor::new(merged_data, false));
    }
    Ok(merged)
}

fn get_tensor<'a>(model: &'a Model, name: &str) -> Result<&'a Tensor, MergeError> {
    model
        .get(name)
        .ok_or_else(|| MergeError::IncompatibleArchitectures(format!("Missing parameter: {name}")))
}

fn magprune_array(
    delta: &Array1<f32>,
    drop_rate: f32,
    epsilon: f32,
    rng: &mut SplitMix64,
) -> Result<Array1<f32>, MergeError> {
    let n = delta.len();
    if n == 0 {
        return Ok(Array1::zeros(0));
    }
    let mut ranked: Vec<(usize, f32)> =
        delta.iter().enumerate().map(|(i, &v)| (i, v.abs())).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let (p_min, p_max) = (
        f64::from(drop_rate) - 0.5 * f64::from(epsilon),
        f64::from(drop_rate) + 0.5 * f64::from(epsilon),
    );
    let mut drop_probs = vec![f64::from(drop_rate); n];
    if n > 1 {
        let denom = (n - 1) as f64;
        for (rank, &(orig_idx, _)) in ranked.iter().enumerate() {
            drop_probs[orig_idx] = p_min + (rank as f64 / denom) * (p_max - p_min);
        }
    }
    let mut out = Array1::zeros(n);
    for (i, &p_i) in drop_probs.iter().enumerate() {
        if rng.next_f64() >= p_i {
            let rescaled = (f64::from(delta[i]) / (1.0 - p_i)) as f32;
            if !rescaled.is_finite() {
                return Err(MergeError::InvalidConfig("Non-finite rescaled delta in DELLA".into()));
            }
            out[i] = rescaled;
        }
    }
    Ok(out)
}

fn elect_and_fuse(deltas: &[&Array1<f32>], lambda: f32) -> Result<Array1<f32>, MergeError> {
    let n = deltas.first().map_or(0, |a| a.len());
    let mut fused = Array1::zeros(n);
    for i in 0..n {
        let total: f64 = deltas.iter().map(|a| f64::from(a[i])).sum();
        if total != 0.0 {
            fused[i] = fuse_coordinate(deltas, i, total > 0.0, lambda)?;
        }
    }
    Ok(fused)
}

fn fuse_coordinate(
    deltas: &[&Array1<f32>],
    idx: usize,
    positive: bool,
    lambda: f32,
) -> Result<f32, MergeError> {
    let (mut sum, mut count) = (0.0f64, 0usize);
    for arr in deltas {
        let v = arr[idx];
        if (positive && v > 0.0) || (!positive && v < 0.0) {
            sum += f64::from(v);
            count += 1;
        }
    }
    let val = if count == 0 { 0.0 } else { ((sum / count as f64) * f64::from(lambda)) as f32 };
    if !val.is_finite() {
        return Err(MergeError::InvalidConfig("Non-finite DELLA fusion".into()));
    }
    Ok(val)
}

#[cfg(test)]
#[path = "della_tests.rs"]
mod tests;
