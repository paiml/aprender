//! NEFTune (Noisy Embeddings Improve Instruction Finetuning)
//!
//! During training, NEFTune adds scaled uniform random noise to token embeddings:
//! `E' = E + U(-mag, +mag)` where `mag = alpha / sqrt(seq_len * hidden_dim)`.
//! During evaluation (or when disabled / `alpha == 0`), embeddings pass through unchanged.
//!
//! Reference: Jain, N., Chiang, P., Wen, Y., et al. (2023).
//! "NEFTune: Noisy Embeddings Improve Instruction Finetuning." ICLR 2024.

use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// Default NEFTune noise scale `alpha` from Jain et al. (2023).
pub const DEFAULT_NEFTUNE_ALPHA: f32 = 5.0;

/// Configuration for NEFTune uniform embedding noise.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NeftuneConfig {
    /// Noise magnitude hyperparameter `alpha` (default: `5.0`, must be finite and `>= 0.0`).
    pub alpha: f32,
    /// Whether NEFTune noise injection is active during training.
    pub enabled: bool,
}

impl Default for NeftuneConfig {
    fn default() -> Self {
        Self { alpha: DEFAULT_NEFTUNE_ALPHA, enabled: true }
    }
}

impl NeftuneConfig {
    /// Create an enabled NEFTune configuration with the given `alpha`.
    pub fn new(alpha: f32) -> Self {
        Self { alpha, enabled: true }
    }

    /// Create a disabled NEFTune configuration.
    pub fn disabled() -> Self {
        Self { alpha: DEFAULT_NEFTUNE_ALPHA, enabled: false }
    }

    /// Toggle whether NEFTune is enabled.
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Validate that `alpha` is finite and non-negative.
    pub fn validate(&self) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(Error::ConfigError(format!(
                "NEFTune alpha must be finite and >= 0.0, got {}",
                self.alpha
            )));
        }
        Ok(())
    }

    /// Compute the uniform noise half-width `mag = alpha / sqrt(seq_len * hidden_dim)`.
    pub fn noise_scale(&self, seq_len: usize, hidden_dim: usize) -> Result<f32> {
        self.validate()?;
        let total = validate_embedding_dims(seq_len, hidden_dim)?;
        let denom = (total as f32).sqrt();
        Ok(self.alpha / denom)
    }
}

/// NEFTune embedding noise injector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Neftune {
    config: NeftuneConfig,
}

impl Neftune {
    /// Create a validated [`Neftune`] instance.
    pub fn new(config: NeftuneConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Return the underlying [`NeftuneConfig`].
    pub fn config(&self) -> &NeftuneConfig {
        &self.config
    }

    /// Return a new vector with NEFTune noise applied when `training && enabled && alpha > 0`.
    ///
    /// Refuses zero dimensions, shape mismatches, and non-finite input embeddings.
    pub fn apply(
        &self,
        embeddings: &[f32],
        seq_len: usize,
        hidden_dim: usize,
        training: bool,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let mut out = embeddings.to_vec();
        self.apply_in_place(&mut out, seq_len, hidden_dim, training, seed)?;
        Ok(out)
    }

    /// Apply NEFTune noise in place when `training && enabled && alpha > 0`.
    ///
    /// Exact no-op when `!training || !self.config.enabled || self.config.alpha == 0.0`.
    /// Input dimensions and finiteness are always validated regardless of mode.
    pub fn apply_in_place(
        &self,
        embeddings: &mut [f32],
        seq_len: usize,
        hidden_dim: usize,
        training: bool,
        seed: u64,
    ) -> Result<()> {
        self.config.validate()?;
        let expected = validate_embedding_dims(seq_len, hidden_dim)?;
        if embeddings.len() != expected {
            return Err(Error::ShapeMismatch {
                expected: vec![seq_len, hidden_dim],
                got: vec![embeddings.len()],
            });
        }
        if embeddings.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidParameter(
                "NEFTune input embeddings contain non-finite values".to_string(),
            ));
        }

        if !training || !self.config.enabled || self.config.alpha == 0.0 {
            return Ok(());
        }

        let mag = self.config.alpha / (expected as f32).sqrt();
        let mut rng = SplitMix64::new(seed);
        for val in embeddings.iter_mut() {
            *val += rng.next_uniform_symmetric_f32() * mag;
        }
        Ok(())
    }
}

fn validate_embedding_dims(seq_len: usize, hidden_dim: usize) -> Result<usize> {
    if seq_len == 0 {
        return Err(Error::InvalidParameter("NEFTune seq_len must be > 0".to_string()));
    }
    if hidden_dim == 0 {
        return Err(Error::InvalidParameter("NEFTune hidden_dim must be > 0".to_string()));
    }
    seq_len.checked_mul(hidden_dim).ok_or_else(|| {
        Error::InvalidParameter(format!(
            "NEFTune seq_len * hidden_dim overflowed: {seq_len} * {hidden_dim}"
        ))
    })
}

/// Deterministic pure-Rust SplitMix64 PRNG for zero-dependency uniform noise generation.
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

    /// Sample uniformly from `[-1.0, 1.0)`.
    fn next_uniform_symmetric_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let unit = (bits as f32) * (1.0 / 16_777_216.0);
        2.0 * unit - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config_is_valid() {
        let cfg = NeftuneConfig::default();
        assert!(cfg.validate().is_ok());
        assert!((cfg.alpha - 5.0).abs() < f32::EPSILON);
        assert!(cfg.enabled);
    }

    #[test]
    fn test_config_validation_rejects_invalid_alpha() {
        for alpha in [-0.1, -5.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let cfg = NeftuneConfig::new(alpha);
            assert!(cfg.validate().is_err(), "expected error for alpha={alpha}");
            assert!(Neftune::new(cfg).is_err());
        }
        assert!(NeftuneConfig::new(0.0).validate().is_ok());
    }

    #[test]
    fn test_noise_bound_strictly_respected() {
        let alpha = 5.0;
        let seq_len = 16;
        let hidden_dim = 64;
        let mag = alpha / ((seq_len * hidden_dim) as f32).sqrt();

        let neftune = Neftune::new(NeftuneConfig::new(alpha)).expect("valid");
        let input = vec![0.25_f32; seq_len * hidden_dim];
        let output = neftune.apply(&input, seq_len, hidden_dim, true, 12345).expect("apply");

        let mut max_delta = 0.0_f32;
        for (&orig, &noisy) in input.iter().zip(output.iter()) {
            let delta = (noisy - orig).abs();
            assert!(delta <= mag + 1e-6, "noise magnitude {delta} exceeded bound {mag}");
            max_delta = max_delta.max(delta);
        }
        assert!(max_delta > 0.5 * mag, "expected non-trivial noise up to bound {mag}");
    }

    #[test]
    fn test_deterministic_repeatability_by_seed() {
        let neftune = Neftune::new(NeftuneConfig::default()).expect("valid");
        let input = vec![1.0_f32; 8 * 16];

        let out_a = neftune.apply(&input, 8, 16, true, 99).expect("run a");
        let out_b = neftune.apply(&input, 8, 16, true, 99).expect("run b");
        let out_c = neftune.apply(&input, 8, 16, true, 100).expect("run c");

        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&out_a), bits(&out_b));
        assert_ne!(bits(&out_a), bits(&out_c));
    }

    #[test]
    fn test_eval_disabled_and_zero_alpha_are_exact_noop() {
        let input: Vec<f32> = (0..32).map(|i| (i as f32) * 0.125 - 1.5).collect();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

        // Eval mode (training = false)
        let active = Neftune::new(NeftuneConfig::new(5.0)).expect("valid");
        let eval_out = active.apply(&input, 4, 8, false, 42).expect("eval");
        assert_eq!(bits(&eval_out), bits(&input));

        // Disabled config
        let disabled = Neftune::new(NeftuneConfig::disabled()).expect("valid");
        let disabled_out = disabled.apply(&input, 4, 8, true, 42).expect("disabled");
        assert_eq!(bits(&disabled_out), bits(&input));

        // Alpha == 0.0
        let zero = Neftune::new(NeftuneConfig::new(0.0)).expect("valid");
        let zero_out = zero.apply(&input, 4, 8, true, 42).expect("zero alpha");
        assert_eq!(bits(&zero_out), bits(&input));
    }

    #[test]
    fn test_empirical_variance_matches_uniform_theory() {
        let alpha = 5.0;
        let seq_len = 128;
        let hidden_dim = 128;
        let n = seq_len * hidden_dim;
        let mag = alpha / (n as f32).sqrt();
        let expected_var = (mag * mag) / 3.0;

        let neftune = Neftune::new(NeftuneConfig::new(alpha)).expect("valid");
        let zeros = vec![0.0_f32; n];
        let noise = neftune.apply(&zeros, seq_len, hidden_dim, true, 777).expect("apply");

        let mean = noise.iter().map(|&x| f64::from(x)).sum::<f64>() / (n as f64);
        let var = noise
            .iter()
            .map(|&x| {
                let d = f64::from(x) - mean;
                d * d
            })
            .sum::<f64>()
            / (n as f64);

        assert!(mean.abs() < 0.05 * f64::from(mag), "mean {mean} too far from 0");
        let rel_err = (var - f64::from(expected_var)).abs() / f64::from(expected_var);
        assert!(
            rel_err < 0.05,
            "empirical variance {var} diverged from theoretical {expected_var} (rel_err={rel_err})"
        );
    }

    #[test]
    fn test_refuses_invalid_shapes_and_non_finite_embeddings() {
        let neftune = Neftune::new(NeftuneConfig::default()).expect("valid");

        assert!(neftune.apply(&[], 0, 8, true, 1).is_err());
        assert!(neftune.apply(&[], 8, 0, true, 1).is_err());
        assert!(neftune.apply(&[0.0; 10], 4, 4, true, 1).is_err());

        let mut bad = vec![0.0_f32; 16];
        bad[7] = f32::NAN;
        assert!(neftune.apply(&bad, 4, 4, true, 1).is_err());
        // Must still refuse non-finite inputs in eval mode
        assert!(neftune.apply(&bad, 4, 4, false, 1).is_err());

        bad[7] = f32::INFINITY;
        assert!(neftune.apply(&bad, 4, 4, true, 1).is_err());
    }
}
