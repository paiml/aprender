//! DELLA (Drop and rEscaLe via sampLing with mAgnitude) merge algorithm
//!
//! Reference: Deep et al., "DELLA-Merging: Reducing Interference in Model Merging
//! through Magnitude-Based Sampling" (arXiv:2406.11617).
//!
//! DELLA improves upon DARE by assigning drop probabilities inversely proportional
//! to parameter delta magnitudes:
//! 1. **Task Vectors**: Compute deltas `Δ_k = θ_k - θ_base` for each model.
//! 2. **Magprune**: Rank parameters within each tensor by `|Δ|`, assign linearly-spaced
//!    drop probabilities `p_i ∈ [p - ε/2, p + ε/2]` (higher drop probability for smaller
//!    magnitudes, clamped strictly inside `[0.0, 1.0)`), drop deterministically, and
//!    rescale survivors by `1 / (1 - p_i)`.
//! 3. **Elect & Fuse**: Elect consensus sign per parameter by sum of rescaled deltas,
//!    average same-sign non-zero survivors, scale by `lambda`, and add back to `base`.

use super::{MergeError, Model};
use crate::autograd::Tensor;
use ndarray::Array1;
use std::collections::HashMap;

/// Upper clamp for per-parameter drop probability so `1.0 - p_i` is strictly positive.
const MAX_DROP_PROB: f32 = 1.0 - 1e-6;

/// Configuration for DELLA model merging.
#[derive(Clone, Debug)]
pub struct DellaConfig {
    /// Base drop probability `p` in `[0.0, 1.0)`.
    /// Higher values prune more delta parameters on average.
    pub drop_rate: f32,

    /// Probability window width `epsilon` in `[0.0, 1.0]` spanning
    /// `[drop_rate - epsilon / 2, drop_rate + epsilon / 2]`.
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

    /// Validate all configuration hyperparameters.
    pub fn validate(&self) -> Result<(), MergeError> {
        if !self.drop_rate.is_finite() || !(0.0..1.0).contains(&self.drop_rate) {
            return Err(MergeError::InvalidConfig(format!(
                "DELLA drop_rate must be finite and in [0.0, 1.0), got {}",
                self.drop_rate
            )));
        }
        if !self.epsilon.is_finite() || !(0.0..=1.0).contains(&self.epsilon) {
            return Err(MergeError::InvalidConfig(format!(
                "DELLA epsilon must be finite and in [0.0, 1.0], got {}",
                self.epsilon
            )));
        }
        if !self.lambda.is_finite() || self.lambda <= 0.0 {
            return Err(MergeError::InvalidConfig(format!(
                "DELLA lambda must be finite and > 0.0, got {}",
                self.lambda
            )));
        }
        Ok(())
    }
}

/// Deterministic SplitMix64 PRNG (zero external dependencies).
#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0.0, 1.0)`.
    fn next_f32(&mut self) -> f32 {
        let bits = self.next_u64() >> 40;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

/// DELLA merge: magnitude-based drop-and-rescale followed by sign election and fusion.
///
/// # Arguments
/// * `models` - Non-empty slice of fine-tuned models to merge
/// * `base` - Pre-fine-tuning base checkpoint
/// * `config` - DELLA hyperparameters and deterministic seed
///
/// # Errors
/// Fails closed on empty model lists, invalid configuration, mismatched parameter
/// keys or shapes, or any non-finite (`NaN`/`Inf`) tensor entries.
pub fn della_merge(
    models: &[Model],
    base: &Model,
    config: &DellaConfig,
) -> Result<Model, MergeError> {
    config.validate()?;

    if models.is_empty() {
        return Err(MergeError::InsufficientModels { min: 1, got: 0 });
    }

    validate_finite_model(base, "base")?;
    let param_names = sorted_param_names(base);
    validate_models_against_base(models, base, &param_names)?;

    let mut rng = SplitMix64::new(config.seed);
    let mut pruned_deltas: Vec<HashMap<String, Array1<f32>>> = Vec::with_capacity(models.len());

    for model in models {
        let mut model_pruned = HashMap::with_capacity(param_names.len());
        for &name in &param_names {
            let base_tensor = base.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!(
                    "Base model missing parameter: {name}"
                ))
            })?;
            let model_tensor = model.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!("Model missing parameter: {name}"))
            })?;

            let delta = model_tensor.data() - base_tensor.data();
            let pruned = magprune_array(&delta, config.drop_rate, config.epsilon, &mut rng)?;
            model_pruned.insert(name.clone(), pruned);
        }
        pruned_deltas.push(model_pruned);
    }

    let mut merged = HashMap::with_capacity(param_names.len());
    for &name in &param_names {
        let base_tensor = base.get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("Base model missing parameter: {name}"))
        })?;
        let mut refs: Vec<&Array1<f32>> = Vec::with_capacity(pruned_deltas.len());
        for pruned in &pruned_deltas {
            let arr = pruned.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!(
                    "Missing pruned delta for parameter: {name}"
                ))
            })?;
            refs.push(arr);
        }

        let fused_delta = elect_and_fuse(&refs, config.lambda)?;
        let merged_data = base_tensor.data() + &fused_delta;
        if merged_data.iter().any(|v| !v.is_finite()) {
            return Err(MergeError::InvalidConfig(format!(
                "Non-finite value produced while merging parameter {name}"
            )));
        }
        merged.insert(name.clone(), Tensor::new(merged_data, false));
    }

    Ok(merged)
}

/// Return parameter names sorted lexicographically for deterministic PRNG consumption.
fn sorted_param_names(model: &Model) -> Vec<&String> {
    let mut names: Vec<&String> = model.keys().collect();
    names.sort();
    names
}

/// Verify all values in a model are finite.
fn validate_finite_model(model: &Model, label: &str) -> Result<(), MergeError> {
    for (name, tensor) in model {
        if tensor.data().iter().any(|v| !v.is_finite()) {
            return Err(MergeError::InvalidConfig(format!(
                "Non-finite value (NaN/Inf) in {label} parameter {name}"
            )));
        }
    }
    Ok(())
}

/// Validate exact key-set equality, matching shapes, and finiteness for all models.
fn validate_models_against_base(
    models: &[Model],
    base: &Model,
    param_names: &[&String],
) -> Result<(), MergeError> {
    for (idx, model) in models.iter().enumerate() {
        if model.len() != base.len() {
            return Err(MergeError::IncompatibleArchitectures(format!(
                "Model {idx} has {} parameters, expected {} to match base",
                model.len(),
                base.len()
            )));
        }
        for &name in param_names {
            let base_tensor = base.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!(
                    "Base model missing parameter: {name}"
                ))
            })?;
            let model_tensor = model.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!(
                    "Model {idx} missing parameter: {name}"
                ))
            })?;
            if model_tensor.len() != base_tensor.len() {
                return Err(MergeError::ShapeMismatch(format!(
                    "{} (base: {}, model {}: {})",
                    name,
                    base_tensor.len(),
                    idx,
                    model_tensor.len()
                )));
            }
            if model_tensor.data().iter().any(|v| !v.is_finite()) {
                return Err(MergeError::InvalidConfig(format!(
                    "Non-finite value (NaN/Inf) in model {idx} parameter {name}"
                )));
            }
        }
    }
    Ok(())
}

/// Rank elements by `|delta|` descending, assign linearly spaced drop probabilities
/// `p_i ∈ [drop_rate - epsilon/2, drop_rate + epsilon/2]` (clamped strictly in `[0, 1)`),
/// drop deterministically, and rescale survivors by `1 / (1 - p_i)`.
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

    // Sort indices by |delta| descending, breaking ties deterministically by index.
    let mut ranked: Vec<(usize, f32)> =
        delta.iter().enumerate().map(|(i, &v)| (i, v.abs())).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let p_min = drop_rate - 0.5 * epsilon;
    let p_max = drop_rate + 0.5 * epsilon;

    // Assign per-index drop probabilities: rank 0 (largest |delta|) gets p_min,
    // rank n-1 (smallest |delta|) gets p_max.
    let mut drop_probs = vec![0.0f32; n];
    if n == 1 {
        drop_probs[ranked[0].0] = drop_rate.clamp(0.0, MAX_DROP_PROB);
    } else {
        let denom = (n - 1) as f32;
        for (rank, &(orig_idx, _)) in ranked.iter().enumerate() {
            let frac = rank as f32 / denom;
            let p_i = (p_min + frac * (p_max - p_min)).clamp(0.0, MAX_DROP_PROB);
            drop_probs[orig_idx] = p_i;
        }
    }

    let mut out = Array1::zeros(n);
    for i in 0..n {
        let p_i = drop_probs[i];
        let u = rng.next_f32();
        if u >= p_i {
            let keep_prob = 1.0 - p_i;
            let rescaled = delta[i] / keep_prob;
            if !rescaled.is_finite() {
                return Err(MergeError::InvalidConfig(
                    "Non-finite rescaled delta encountered in DELLA magprune".to_string(),
                ));
            }
            out[i] = rescaled;
        }
    }

    Ok(out)
}

/// Elect consensus sign per coordinate via sum of rescaled deltas and average
/// agreeing non-zero survivors, scaled by `lambda`.
fn elect_and_fuse(deltas: &[&Array1<f32>], lambda: f32) -> Result<Array1<f32>, MergeError> {
    if deltas.is_empty() {
        return Ok(Array1::zeros(0));
    }

    let n = deltas[0].len();
    let mut fused = Array1::zeros(n);

    for i in 0..n {
        let total_sum: f64 = deltas.iter().map(|arr| f64::from(arr[i])).sum();
        if total_sum != 0.0 {
            fused[i] = fuse_coordinate(deltas, i, total_sum > 0.0, lambda)?;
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
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for arr in deltas {
        let v = arr[idx];
        let agrees = if positive { v > 0.0 } else { v < 0.0 };
        if agrees {
            sum += f64::from(v);
            count += 1;
        }
    }
    if count == 0 {
        return Ok(0.0);
    }
    let val = (sum / count as f64) as f32 * lambda;
    if !val.is_finite() {
        return Err(MergeError::InvalidConfig("Non-finite value in DELLA fusion".to_string()));
    }
    Ok(val)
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

    #[test]
    fn test_della_config_validation() {
        assert!(DellaConfig::new(0.5, 0.2, 42).is_ok());
        assert!(DellaConfig::new(0.0, 0.0, 0).is_ok());
        assert!(DellaConfig::new(0.99, 0.1, 7).is_ok());

        // Invalid drop_rate
        assert!(DellaConfig::new(-0.01, 0.1, 1).is_err());
        assert!(DellaConfig::new(1.0, 0.1, 1).is_err());
        assert!(DellaConfig::new(1.5, 0.1, 1).is_err());
        assert!(DellaConfig::new(f32::NAN, 0.1, 1).is_err());
        assert!(DellaConfig::new(f32::INFINITY, 0.1, 1).is_err());

        // Invalid epsilon
        assert!(DellaConfig::new(0.5, -0.1, 1).is_err());
        assert!(DellaConfig::new(0.5, 1.1, 1).is_err());
        assert!(DellaConfig::new(0.5, f32::NAN, 1).is_err());
        assert!(DellaConfig::new(0.5, f32::INFINITY, 1).is_err());

        // Invalid lambda
        let valid = DellaConfig::new(0.5, 0.2, 1).expect("valid config");
        assert!(valid.clone().with_lambda(0.0).is_err());
        assert!(valid.clone().with_lambda(-1.0).is_err());
        assert!(valid.clone().with_lambda(f32::NAN).is_err());
        assert!(valid.with_lambda(f32::INFINITY).is_err());
    }

    #[test]
    fn test_della_determinism_by_seed() {
        let base = make_model(&[("w1", vec![0.0; 16]), ("w2", vec![1.0; 8])]);
        let m1 = make_model(&[
            ("w1", (1..=16).map(|i| i as f32 * 0.5).collect()),
            ("w2", (1..=8).map(|i| 1.0 + i as f32 * 0.25).collect()),
        ]);
        let m2 = make_model(&[
            ("w1", (1..=16).map(|i| -(i as f32) * 0.3 + 2.0).collect()),
            ("w2", (1..=8).map(|i| 1.0 + (9 - i) as f32 * 0.2).collect()),
        ]);

        let cfg_a = DellaConfig::new(0.5, 0.4, 12345).expect("valid config");
        let cfg_b = DellaConfig::new(0.5, 0.4, 12345).expect("valid config");
        let cfg_diff = DellaConfig::new(0.5, 0.4, 99999).expect("valid config");

        let r1 = della_merge(&[m1.clone(), m2.clone()], &base, &cfg_a).expect("merge ok");
        let r2 = della_merge(&[m1.clone(), m2.clone()], &base, &cfg_b).expect("merge ok");
        let r3 = della_merge(&[m1, m2], &base, &cfg_diff).expect("merge ok");

        for key in ["w1", "w2"] {
            assert_eq!(r1[key].data(), r2[key].data(), "identical seed must match bit-for-bit");
        }
        assert_ne!(r1["w1"].data(), r3["w1"].data(), "different seeds should diverge");
    }

    #[test]
    fn test_della_high_magnitude_preservation_bias() {
        // Construct a single-model delta where the top half has large magnitudes
        // and the bottom half has small magnitudes. Over many seeds, large-magnitude
        // entries must survive significantly more often than small-magnitude entries.
        let n = 100;
        let base = make_model(&[("w", vec![0.0; n])]);
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            if i < n / 2 {
                vals.push(10.0 + i as f32);
            } else {
                vals.push(0.01 * (i - n / 2 + 1) as f32);
            }
        }
        let model = make_model(&[("w", vals)]);

        let mut high_kept = 0usize;
        let mut low_kept = 0usize;
        let trials = 200u64;

        for seed in 0..trials {
            let cfg = DellaConfig::new(0.5, 0.8, seed).expect("valid config");
            let merged = della_merge(&[model.clone()], &base, &cfg).expect("merge ok");
            let data = merged["w"].data();
            for i in 0..n / 2 {
                if data[i] != 0.0 {
                    high_kept += 1;
                }
            }
            for i in n / 2..n {
                if data[i] != 0.0 {
                    low_kept += 1;
                }
            }
        }

        let high_rate = high_kept as f64 / ((n / 2) as f64 * trials as f64);
        let low_rate = low_kept as f64 / ((n / 2) as f64 * trials as f64);
        assert!(
            high_rate > low_rate + 0.25,
            "expected strong high-magnitude survival bias: high_rate={high_rate:.3}, low_rate={low_rate:.3}"
        );
    }

    #[test]
    fn test_della_zero_drop_recovers_sign_elected_mean() {
        let base = make_model(&[("w", vec![1.0, 2.0, 3.0])]);
        let m1 = make_model(&[("w", vec![3.0, 4.0, 1.0])]); // delta: [+2, +2, -2]
        let m2 = make_model(&[("w", vec![5.0, 1.0, 2.0])]); // delta: [+4, -1, -1]

        let cfg = DellaConfig::new(0.0, 0.0, 7).expect("valid config");
        let merged = della_merge(&[m1, m2], &base, &cfg).expect("merge ok");
        let w = merged["w"].data();

        // idx 0: +2, +4 -> elected +, mean +3 -> 1 + 3 = 4
        assert!((w[0] - 4.0).abs() < 1e-6);
        // idx 1: +2, -1 -> sum +1 > 0 -> elected +, positive only (+2) -> 2 + 2 = 4
        assert!((w[1] - 4.0).abs() < 1e-6);
        // idx 2: -2, -1 -> elected -, mean -1.5 -> 3 - 1.5 = 1.5
        assert!((w[2] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn test_della_rejects_invalid_inputs() {
        let base = make_model(&[("w", vec![0.0, 0.0])]);
        let good = make_model(&[("w", vec![1.0, 2.0])]);
        let cfg = DellaConfig::default();

        // Empty models
        assert!(matches!(
            della_merge(&[], &base, &cfg),
            Err(MergeError::InsufficientModels { min: 1, got: 0 })
        ));

        // NaN in model
        let nan_model = make_model(&[("w", vec![f32::NAN, 1.0])]);
        assert!(matches!(
            della_merge(&[nan_model], &base, &cfg),
            Err(MergeError::InvalidConfig(_))
        ));

        // Inf in base
        let inf_base = make_model(&[("w", vec![f32::INFINITY, 0.0])]);
        assert!(matches!(
            della_merge(&[good.clone()], &inf_base, &cfg),
            Err(MergeError::InvalidConfig(_))
        ));

        // Shape mismatch
        let bad_shape = make_model(&[("w", vec![1.0, 2.0, 3.0])]);
        assert!(matches!(
            della_merge(&[bad_shape], &base, &cfg),
            Err(MergeError::ShapeMismatch(_))
        ));

        // Key mismatch (extra key)
        let extra_key = make_model(&[("w", vec![1.0, 2.0]), ("extra", vec![0.0])]);
        assert!(matches!(
            della_merge(&[extra_key], &base, &cfg),
            Err(MergeError::IncompatibleArchitectures(_))
        ));
    }
}
