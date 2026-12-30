//! NEFTune (Noisy Embeddings Improve Instruction Finetuning).
//!
//! Adds uniform random noise scaled by `alpha / sqrt(seq_len * hidden_dim)` to input token
//! embeddings during training only, and acts as an exact identity no-op in eval mode or
//! when `alpha == 0.0`.
//!
//! Reference: Jain et al. (2023). "NEFTune: Noisy Embeddings Improve Instruction
//! Finetuning." ICLR 2024 (arXiv:2310.05914).

use serde::{Deserialize, Serialize};

/// Default NEFTune noise scale `alpha` from Jain et al. (2023).
pub const DEFAULT_NEFTUNE_ALPHA: f32 = 5.0;

/// Errors returned by [`NeftuneConfig`] and [`NeftuneNoise`] operations.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum NeftuneError {
    /// Noise scale `alpha` is negative or non-finite.
    #[error("invalid NEFTune alpha: {alpha} (must be finite and >= 0.0)")]
    InvalidAlpha { alpha: f32 },
    /// Embedding buffer length does not match `seq_len * hidden_dim` (or dimension is zero).
    #[error("invalid embedding shape ({seq_len} x {hidden_dim}) for length {len}")]
    InvalidShape { seq_len: usize, hidden_dim: usize, len: usize },
}

#[derive(Deserialize)]
struct RawNeftuneConfig {
    alpha: f32,
    seed: u64,
}

/// Validated NEFTune configuration (`alpha >= 0.0` finite, deterministic `seed`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawNeftuneConfig")]
pub struct NeftuneConfig {
    alpha: f32,
    seed: u64,
}

impl TryFrom<RawNeftuneConfig> for NeftuneConfig {
    type Error = NeftuneError;

    fn try_from(raw: RawNeftuneConfig) -> Result<Self, Self::Error> {
        Self::new(raw.alpha, raw.seed)
    }
}

impl NeftuneConfig {
    /// Creates a validated NEFTune configuration. `alpha == 0.0` disables noise.
    pub fn new(alpha: f32, seed: u64) -> Result<Self, NeftuneError> {
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(NeftuneError::InvalidAlpha { alpha });
        }
        Ok(Self { alpha, seed })
    }

    /// Creates a validated NEFTune configuration with [`DEFAULT_NEFTUNE_ALPHA`] (`5.0`).
    pub fn with_default_alpha(seed: u64) -> Result<Self, NeftuneError> {
        Self::new(DEFAULT_NEFTUNE_ALPHA, seed)
    }

    /// Configured noise scale `alpha`.
    #[must_use]
    pub const fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Deterministic PRNG seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Computes uniform noise half-width `alpha / sqrt(seq_len * hidden_dim)`.
    pub fn noise_scale(&self, seq_len: usize, hidden_dim: usize) -> Result<f32, NeftuneError> {
        let total = seq_len.checked_mul(hidden_dim).unwrap_or(0);
        if total == 0 {
            return Err(NeftuneError::InvalidShape { seq_len, hidden_dim, len: 0 });
        }
        Ok(self.alpha / (total as f32).sqrt())
    }
}

/// Deterministic NEFTune embedding-noise injector (pure Rust, zero external RNG crates).
#[derive(Debug, Clone)]
pub struct NeftuneNoise {
    config: NeftuneConfig,
    state: u64,
}

impl NeftuneNoise {
    /// Creates a new deterministic [`NeftuneNoise`] injector from a validated config.
    #[must_use]
    pub const fn new(config: NeftuneConfig) -> Self {
        let init = if config.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { config.seed };
        Self { config, state: init }
    }

    /// Returns the underlying configuration.
    #[must_use]
    pub const fn config(&self) -> &NeftuneConfig {
        &self.config
    }

    /// Generates the next uniform sample in `[-1.0, 1.0]` using SplitMix64.
    fn next_unit_signed(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Map top 24 bits to [0, 1], then linearly to [-1, 1].
        let u01 = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        u01 * 2.0 - 1.0
    }

    /// Adds `U(-scale, +scale)` in place when `training && alpha > 0.0`.
    ///
    /// Exact no-op (and does not advance PRNG state) when `!training` or `alpha == 0.0`.
    pub fn apply_in_place(
        &mut self,
        embeddings: &mut [f32],
        seq_len: usize,
        hidden_dim: usize,
        training: bool,
    ) -> Result<(), NeftuneError> {
        let expected = seq_len.checked_mul(hidden_dim).unwrap_or(0);
        if expected == 0 || embeddings.len() != expected {
            return Err(NeftuneError::InvalidShape { seq_len, hidden_dim, len: embeddings.len() });
        }
        if !training || self.config.alpha == 0.0 {
            return Ok(());
        }
        let scale = self.config.noise_scale(seq_len, hidden_dim)?;
        for val in embeddings.iter_mut() {
            *val += self.next_unit_signed() * scale;
        }
        Ok(())
    }

    /// Returns a copy of `embeddings` with NEFTune noise applied when `training && alpha > 0.0`.
    pub fn apply(
        &mut self,
        embeddings: &[f32],
        seq_len: usize,
        hidden_dim: usize,
        training: bool,
    ) -> Result<Vec<f32>, NeftuneError> {
        let mut out = embeddings.to_vec();
        self.apply_in_place(&mut out, seq_len, hidden_dim, training)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_neftune_rejects_invalid_config_and_shapes() {
        assert!(matches!(NeftuneConfig::new(-0.1, 42), Err(NeftuneError::InvalidAlpha { .. })));
        assert!(matches!(NeftuneConfig::new(f32::NAN, 42), Err(NeftuneError::InvalidAlpha { .. })));
        assert!(matches!(
            NeftuneConfig::new(f32::INFINITY, 42),
            Err(NeftuneError::InvalidAlpha { .. })
        ));
        assert!(serde_json::from_str::<NeftuneConfig>(r#"{"alpha":-1.0,"seed":1}"#).is_err());

        let cfg = NeftuneConfig::with_default_alpha(7).expect("valid config");
        let mut neft = NeftuneNoise::new(cfg);
        assert!(matches!(
            neft.apply(&[0.0; 6], 2, 4, true),
            Err(NeftuneError::InvalidShape { .. })
        ));
        assert!(matches!(neft.apply(&[], 0, 4, true), Err(NeftuneError::InvalidShape { .. })));
    }

    #[test]
    fn test_neftune_eval_and_zero_alpha_are_exact_noops() {
        let base = vec![1.25f32, -0.5, 3.0, 0.0, -2.25, 0.75, 4.0, -1.0];
        let cfg = NeftuneConfig::new(5.0, 123).expect("valid");
        let mut neft = NeftuneNoise::new(cfg);

        let eval_out = neft.apply(&base, 2, 4, false).expect("eval noop");
        assert_eq!(eval_out, base, "eval mode must be an exact no-op");

        let zero_cfg = NeftuneConfig::new(0.0, 123).expect("zero alpha valid");
        let mut zero_neft = NeftuneNoise::new(zero_cfg);
        let zero_out = zero_neft.apply(&base, 2, 4, true).expect("zero alpha noop");
        assert_eq!(zero_out, base, "alpha == 0.0 must be an exact no-op");
    }

    #[test]
    fn test_neftune_training_noise_scale_bounds_and_determinism() {
        let (seq_len, hidden_dim) = (16usize, 64usize);
        let alpha = 5.0f32;
        let expected_scale = alpha / ((seq_len * hidden_dim) as f32).sqrt(); // 5 / 32 = 0.15625
        let cfg = NeftuneConfig::new(alpha, 999).expect("valid");
        assert!(
            (cfg.noise_scale(seq_len, hidden_dim).expect("scale") - expected_scale).abs() < 1e-6
        );

        let zeros = vec![0.0f32; seq_len * hidden_dim];
        let mut n1 = NeftuneNoise::new(cfg);
        let mut n2 = NeftuneNoise::new(cfg);
        let out1 = n1.apply(&zeros, seq_len, hidden_dim, true).expect("apply 1");
        let out2 = n2.apply(&zeros, seq_len, hidden_dim, true).expect("apply 2");
        assert_eq!(out1, out2, "same seed must produce bit-identical noise");

        let max_abs = out1.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_abs > 0.5 * expected_scale, "noise should span range, got max_abs={max_abs}");
        assert!(
            max_abs <= expected_scale + 1e-6,
            "noise exceeded scale {expected_scale}: max_abs={max_abs}"
        );
    }
}
