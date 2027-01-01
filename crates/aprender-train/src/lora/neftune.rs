//! NEFTune (Noisy Embeddings for Instruction Fine-Tuning, Jain et al., 2023).
//!
//! Adds i.i.d. uniform noise `U(-alpha / sqrt(L * d), +alpha / sqrt(L * d))` to token
//! embeddings during training only, while acting as an exact no-op in eval mode or
//! when `alpha == 0.0`.

use std::fmt;

/// Default NEFTune noise scale `alpha` from Jain et al. (2023).
pub const DEFAULT_NEFTUNE_ALPHA: f32 = 5.0;

/// Validation error for [`NEFTuneConfig`] and [`NEFTune::apply`].
#[derive(Debug, Clone, PartialEq)]
pub enum NEFTuneError {
    /// `alpha` must be finite and non-negative.
    InvalidAlpha(f32),
    /// `seq_len` and `hidden_dim` must both be non-zero.
    ZeroDimension { seq_len: usize, hidden_dim: usize },
    /// `seq_len * hidden_dim` overflowed `usize`.
    ShapeOverflow { seq_len: usize, hidden_dim: usize },
    /// Input embedding slice length did not equal `seq_len * hidden_dim`.
    ShapeMismatch { expected: usize, actual: usize },
    /// Positive `alpha` underflowed `alpha / sqrt(seq_len * hidden_dim)` to `0.0` in `f32`.
    UnderflowedBound { alpha: f32, seq_len: usize, hidden_dim: usize },
}

impl fmt::Display for NEFTuneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAlpha(v) => write!(f, "NEFTune alpha must be finite and >= 0, got {v}"),
            Self::ZeroDimension { seq_len, hidden_dim } => {
                write!(f, "NEFTune dimensions must be > 0, got {seq_len}x{hidden_dim}")
            }
            Self::ShapeOverflow { seq_len, hidden_dim } => {
                write!(f, "NEFTune shape overflow: {seq_len} * {hidden_dim}")
            }
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "NEFTune embedding length mismatch: expected {expected}, got {actual}")
            }
            Self::UnderflowedBound { alpha, seq_len, hidden_dim } => {
                write!(f, "NEFTune bound underflowed f32 to 0 for alpha={alpha} on {seq_len}x{hidden_dim}")
            }
        }
    }
}

impl std::error::Error for NEFTuneError {}

/// Configuration for [`NEFTune`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NEFTuneConfig {
    alpha: f32,
    seed: u64,
}

impl Default for NEFTuneConfig {
    fn default() -> Self {
        Self { alpha: DEFAULT_NEFTUNE_ALPHA, seed: 42 }
    }
}

impl NEFTuneConfig {
    /// Construct and validate a NEFTune configuration (fail-closed on non-finite or `< 0`).
    pub fn new(alpha: f32, seed: u64) -> Result<Self, NEFTuneError> {
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(NEFTuneError::InvalidAlpha(alpha));
        }
        let alpha = if alpha == 0.0 { 0.0 } else { alpha };
        Ok(Self { alpha, seed })
    }

    /// Configured noise scale `alpha`.
    #[must_use]
    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Configured PRNG seed.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Compute the uniform half-width `alpha / sqrt(seq_len * hidden_dim)`.
    pub fn noise_bound(&self, seq_len: usize, hidden_dim: usize) -> Result<f32, NEFTuneError> {
        let total = checked_elements(seq_len, hidden_dim)?;
        let bound = (f64::from(self.alpha) / (total as f64).sqrt()) as f32;
        if self.alpha > 0.0 && bound == 0.0 {
            return Err(NEFTuneError::UnderflowedBound { alpha: self.alpha, seq_len, hidden_dim });
        }
        Ok(bound)
    }
}

fn checked_elements(seq_len: usize, hidden_dim: usize) -> Result<usize, NEFTuneError> {
    if seq_len == 0 || hidden_dim == 0 {
        return Err(NEFTuneError::ZeroDimension { seq_len, hidden_dim });
    }
    seq_len.checked_mul(hidden_dim).ok_or(NEFTuneError::ShapeOverflow { seq_len, hidden_dim })
}

/// Deterministic NEFTune embedding perturbation module.
#[derive(Debug, Clone)]
pub struct NEFTune {
    config: NEFTuneConfig,
    training: bool,
    state: u64,
}

impl NEFTune {
    /// Create a new NEFTune module in training mode seeded from `config.seed()`.
    #[must_use]
    pub fn new(config: NEFTuneConfig) -> Self {
        Self { config, training: true, state: config.seed() }
    }

    /// Toggle training vs eval mode. Eval mode is an exact no-op.
    pub fn set_training(&mut self, training: bool) {
        self.training = training;
    }

    /// Whether noise injection is active.
    #[must_use]
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Borrow the underlying configuration.
    #[must_use]
    pub fn config(&self) -> &NEFTuneConfig {
        &self.config
    }

    /// Apply NEFTune noise to flattened `[seq_len, hidden_dim]` embeddings.
    pub fn apply(
        &mut self,
        embeddings: &[f32],
        seq_len: usize,
        hidden_dim: usize,
    ) -> Result<Vec<f32>, NEFTuneError> {
        let expected = checked_elements(seq_len, hidden_dim)?;
        if embeddings.len() != expected {
            return Err(NEFTuneError::ShapeMismatch { expected, actual: embeddings.len() });
        }
        if !self.training || self.config.alpha == 0.0 {
            return Ok(embeddings.to_vec());
        }
        let bound = self.config.noise_bound(seq_len, hidden_dim)?;
        let mut out = Vec::with_capacity(expected);
        for &x in embeddings {
            let u = self.next_unit_uniform();
            out.push(x + u * bound);
        }
        Ok(out)
    }

    /// SplitMix64 step mapped to `[-1.0, 1.0]` using the top 53 bits.
    fn next_unit_uniform(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let unit = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        (2.0 * unit - 1.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_alpha_and_shapes() {
        for bad in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(NEFTuneConfig::new(bad, 7), Err(NEFTuneError::InvalidAlpha(_))));
        }
        let cfg = NEFTuneConfig::default();
        assert!(matches!(cfg.noise_bound(0, 8), Err(NEFTuneError::ZeroDimension { .. })));
        assert!(matches!(cfg.noise_bound(8, 0), Err(NEFTuneError::ZeroDimension { .. })));
        assert!(matches!(cfg.noise_bound(usize::MAX, 2), Err(NEFTuneError::ShapeOverflow { .. })));

        let mut nef = NEFTune::new(cfg);
        assert!(matches!(
            nef.apply(&[1.0, 2.0], 2, 2),
            Err(NEFTuneError::ShapeMismatch { expected: 4, actual: 2 })
        ));
        let neg_zero = NEFTuneConfig::new(-0.0, 7).expect("normalizes -0.0");
        assert!(neg_zero.alpha().is_sign_positive());
        let tiny = NEFTuneConfig::new(f32::from_bits(1), 7).expect("subnormal alpha");
        assert!(matches!(tiny.noise_bound(2, 2), Err(NEFTuneError::UnderflowedBound { .. })));
        let mut tiny_nef = NEFTune::new(tiny);
        assert!(matches!(
            tiny_nef.apply(&[0.0; 4], 2, 2),
            Err(NEFTuneError::UnderflowedBound { .. })
        ));
    }

    #[test]
    fn eval_mode_and_zero_alpha_are_exact_noops() {
        let input = vec![1.0, -2.5, 0.25, 4.0];
        let mut nef = NEFTune::new(NEFTuneConfig::new(5.0, 99).expect("valid"));
        nef.set_training(false);
        assert!(!nef.is_training());
        let eval_out = nef.apply(&input, 2, 2).expect("valid");
        assert_eq!(eval_out, input);

        // Eval call must not advance RNG state vs a fresh instance with the same seed.
        nef.set_training(true);
        let after_eval = nef.apply(&input, 2, 2).expect("valid");
        let mut fresh = NEFTune::new(NEFTuneConfig::new(5.0, 99).expect("valid"));
        let fresh_out = fresh.apply(&input, 2, 2).expect("valid");
        assert_eq!(after_eval, fresh_out);

        let mut zero_nef = NEFTune::new(NEFTuneConfig::new(0.0, 99).expect("valid"));
        assert_eq!(zero_nef.apply(&input, 2, 2).expect("valid"), input);
    }

    #[test]
    fn noise_respects_exact_bound_reproducibility_and_variance() {
        let seq_len = 64;
        let hidden_dim = 128;
        let n = seq_len * hidden_dim;
        let input = vec![0.0; n];
        let cfg = NEFTuneConfig::new(5.0, 1234).expect("valid");
        let bound = cfg.noise_bound(seq_len, hidden_dim).expect("valid");
        let expected_bound = 5.0 / (n as f32).sqrt();
        assert!((bound - expected_bound).abs() < 1e-7);

        let mut a = NEFTune::new(cfg);
        let mut b = NEFTune::new(cfg);
        let out_a = a.apply(&input, seq_len, hidden_dim).expect("valid");
        let out_b = b.apply(&input, seq_len, hidden_dim).expect("valid");
        assert_eq!(out_a, out_b);

        let out_next = a.apply(&input, seq_len, hidden_dim).expect("valid");
        assert_ne!(out_a, out_next);

        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for &v in &out_a {
            assert!(v.abs() <= bound + 1e-7, "|{v}| exceeded bound {bound}");
            sum += f64::from(v);
            sum_sq += f64::from(v) * f64::from(v);
        }
        let mean = sum / (n as f64);
        let var = sum_sq / (n as f64) - mean * mean;
        let expected_var = (f64::from(bound) * f64::from(bound)) / 3.0;
        assert!(mean.abs() < f64::from(bound) * 0.05, "mean {mean} too far from 0");
        assert!(
            (var - expected_var).abs() < expected_var * 0.1,
            "var {var} too far from bound^2/3 ({expected_var})"
        );
    }
}
