//! NEFTune (Noisy Embeddings Improve Instruction Finetuning)
//!
//! Adds `U(-mag, +mag)` noise during training where `mag = alpha / sqrt(seq_len * hidden_dim)`
//! (Jain et al., 2023, ICLR 2024). Exact no-op during eval, when disabled, or when `alpha == 0`.

use super::prng::SplitMix64;
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// Default NEFTune noise scale `alpha` from Jain et al. (2023).
pub const DEFAULT_NEFTUNE_ALPHA: f32 = 5.0;

/// Configuration for NEFTune uniform embedding noise.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NeftuneConfig {
    /// Noise magnitude `alpha` (default: `5.0`, finite and `>= 0.0`).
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
    /// Create an enabled configuration with the given `alpha`.
    pub fn new(alpha: f32) -> Self {
        Self { alpha, enabled: true }
    }
    /// Create a disabled configuration.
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
    /// Compute per-sequence `mag = alpha / sqrt(seq_len * hidden_dim)` in `f64` precision.
    pub fn noise_scale(&self, seq_len: usize, hidden_dim: usize) -> Result<f32> {
        self.validate()?;
        let (per_seq, _) = validate_dims(1, seq_len, hidden_dim)?;
        Ok((f64::from(self.alpha) / (per_seq as f64).sqrt()) as f32)
    }
}

#[derive(Deserialize)]
struct NeftuneRaw {
    config: NeftuneConfig,
}

/// NEFTune embedding noise injector.
/// Vary `seed` across training steps (e.g. `base_seed.wrapping_add(step)`) for stochastic noise.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "NeftuneRaw")]
pub struct Neftune {
    config: NeftuneConfig,
}

impl TryFrom<NeftuneRaw> for Neftune {
    type Error = Error;
    fn try_from(raw: NeftuneRaw) -> Result<Self> {
        Self::new(raw.config)
    }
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
    /// Apply NEFTune to `[seq, dim]`. For batched inputs use [`Self::apply_batched`].
    pub fn apply(
        &self,
        x: &[f32],
        seq: usize,
        dim: usize,
        train: bool,
        seed: u64,
    ) -> Result<Vec<f32>> {
        self.apply_batched(x, 1, seq, dim, train, seed)
    }
    /// Apply NEFTune in place to `[seq, dim]`.
    pub fn apply_in_place(
        &self,
        x: &mut [f32],
        seq: usize,
        dim: usize,
        train: bool,
        seed: u64,
    ) -> Result<()> {
        self.apply_batched_in_place(x, 1, seq, dim, train, seed)
    }
    /// Apply NEFTune to `[batch, seq, dim]`, scaling by per-sequence `L * d`.
    pub fn apply_batched(
        &self,
        x: &[f32],
        b: usize,
        s: usize,
        d: usize,
        train: bool,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let mut out = x.to_vec();
        self.apply_batched_in_place(&mut out, b, s, d, train, seed)?;
        Ok(out)
    }
    /// Apply NEFTune in place to `[batch, seq, dim]` using per-sequence `L * d`.
    pub fn apply_batched_in_place(
        &self,
        x: &mut [f32],
        b: usize,
        s: usize,
        d: usize,
        train: bool,
        seed: u64,
    ) -> Result<()> {
        self.config.validate()?;
        let (per_seq, expected) = validate_dims(b, s, d)?;
        if x.len() != expected {
            return Err(Error::ShapeMismatch { expected: vec![b, s, d], got: vec![x.len()] });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidParameter("NEFTune embeddings contain non-finite".into()));
        }
        if !train || !self.config.enabled || self.config.alpha == 0.0 {
            return Ok(());
        }
        let mag = (f64::from(self.config.alpha) / (per_seq as f64).sqrt()) as f32;
        let mut rng = SplitMix64::new(seed);
        for val in x.iter_mut() {
            *val += rng.next_uniform_symmetric_f32() * mag;
        }
        Ok(())
    }
}

fn validate_dims(batch: usize, seq_len: usize, hidden: usize) -> Result<(usize, usize)> {
    if batch == 0 || seq_len == 0 || hidden == 0 {
        return Err(Error::InvalidParameter("NEFTune dimensions must be > 0".into()));
    }
    let per_seq = seq_len
        .checked_mul(hidden)
        .ok_or_else(|| Error::InvalidParameter("NEFTune seq_len * hidden_dim overflow".into()))?;
    let total = batch
        .checked_mul(per_seq)
        .ok_or_else(|| Error::InvalidParameter("NEFTune batch * per_seq overflow".into()))?;
    Ok((per_seq, total))
}

#[cfg(test)]
#[path = "neftune_tests.rs"]
mod tests;
