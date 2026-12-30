//! Rank-Stabilized LoRA (rsLoRA) adapter scaling helper.
//!
//! Supports standard LoRA (`alpha / r`) and Rank-Stabilized LoRA (`alpha / sqrt(r)`) scaling
//! with fail-closed construction and serde validation (Kalajdzievski, 2023, arXiv:2312.03732).

use super::LoRAScaling;
use serde::{Deserialize, Serialize};

/// Errors returned by [`RsLoraScale`] validation and scaling computation.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LoraScaleError {
    /// LoRA rank is zero.
    #[error("invalid LoRA rank: {rank} (must be > 0)")]
    InvalidRank { rank: usize },
    /// LoRA `alpha` is non-finite or `<= 0.0`.
    #[error("invalid LoRA alpha: {alpha} (must be finite and > 0.0)")]
    InvalidAlpha { alpha: f64 },
    /// Computed scaling factor overflowed, underflowed to zero, or was non-finite.
    #[error("computed LoRA scale {value} is not finite and positive")]
    ScaleOutOfRange { value: f64 },
}

#[derive(Deserialize)]
struct RawRsLoraScale {
    rank: usize,
    alpha: f64,
    rank_stabilized: bool,
}

/// Validated LoRA adapter scaling configuration (standard `alpha / r` or rsLoRA `alpha / sqrt(r)`).
///
/// Fields are encapsulated so every instance guarantees `rank > 0` and finite `alpha > 0.0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawRsLoraScale")]
pub struct RsLoraScale {
    rank: usize,
    alpha: f64,
    rank_stabilized: bool,
}

impl TryFrom<RawRsLoraScale> for RsLoraScale {
    type Error = LoraScaleError;

    fn try_from(raw: RawRsLoraScale) -> Result<Self, Self::Error> {
        if raw.rank_stabilized {
            Self::rank_stabilized(raw.rank, raw.alpha)
        } else {
            Self::standard(raw.rank, raw.alpha)
        }
    }
}

impl From<RsLoraScale> for LoRAScaling {
    fn from(scale: RsLoraScale) -> Self {
        scale.scaling_mode()
    }
}

impl RsLoraScale {
    /// Constructs a validated standard LoRA scaling (`alpha / rank`).
    pub fn standard(rank: usize, alpha: f64) -> Result<Self, LoraScaleError> {
        validate_params(rank, alpha)?;
        Ok(Self { rank, alpha, rank_stabilized: false })
    }

    /// Constructs a validated Rank-Stabilized LoRA scaling (`alpha / sqrt(rank)`).
    pub fn rank_stabilized(rank: usize, alpha: f64) -> Result<Self, LoraScaleError> {
        validate_params(rank, alpha)?;
        Ok(Self { rank, alpha, rank_stabilized: true })
    }

    /// Returns the configured rank `r` (`> 0`).
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Returns the configured scaling hyperparameter `alpha` (finite, `> 0.0`).
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Returns `true` for rank-stabilized (`alpha / sqrt(r)`), `false` for standard (`alpha / r`).
    #[must_use]
    pub const fn is_rank_stabilized(&self) -> bool {
        self.rank_stabilized
    }

    /// Returns the corresponding [`LoRAScaling`] mode for [`super::LoRALayer`].
    #[must_use]
    pub const fn scaling_mode(&self) -> LoRAScaling {
        if self.rank_stabilized {
            LoRAScaling::RsLoRA
        } else {
            LoRAScaling::Standard
        }
    }

    /// Computes the scalar multiplier as `f64`, failing closed on overflow or underflow to zero.
    pub fn factor(&self) -> Result<f64, LoraScaleError> {
        validate_params(self.rank, self.alpha)?;
        let denom = if self.rank_stabilized { (self.rank as f64).sqrt() } else { self.rank as f64 };
        let value = self.alpha / denom;
        if !value.is_finite() || value <= 0.0 {
            return Err(LoraScaleError::ScaleOutOfRange { value });
        }
        Ok(value)
    }

    /// Computes the scalar multiplier as `f32`, failing closed on `f32` underflow or overflow.
    pub fn factor_f32(&self) -> Result<f32, LoraScaleError> {
        let value = self.factor()? as f32;
        if !value.is_finite() || value <= 0.0 {
            return Err(LoraScaleError::ScaleOutOfRange { value: f64::from(value) });
        }
        Ok(value)
    }
}

fn validate_params(rank: usize, alpha: f64) -> Result<(), LoraScaleError> {
    if rank == 0 {
        return Err(LoraScaleError::InvalidRank { rank });
    }
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(LoraScaleError::InvalidAlpha { alpha });
    }
    Ok(())
}
