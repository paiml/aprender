//! Model-Free SuffixDecoding Speculative Drafter
//!
//! Implements model-free speculative drafting using a bounded sliding-window
//! token history and rolling-hash suffix index, requiring zero draft-model
//! forward passes and zero additional VRAM.

use serde::{Deserialize, Serialize};

use crate::speculative::SpeculativeError;

/// Configuration for the model-free suffix drafter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuffixDrafterConfig {
    /// Maximum suffix length matched against history (default: `32`).
    pub max_pattern_len: usize,
    /// Hard cap on drafted tokens per step (default: `16`).
    pub max_spec_tokens: usize,
    /// Sliding window cap ensuring bounded memory on infinite streams (default: `16_384`).
    pub max_history_tokens: usize,
    /// Minimum suffix length required to propose a draft (default: `2`).
    pub min_match_len: usize,
    /// Minimum occurrence count required for a suffix match (default: `1`).
    pub min_frequency: usize,
    /// Scales proposed draft length proportional to matched suffix length:
    /// `min(max_spec_tokens, ceil(match_len * spec_factor))` (default: `1.0`).
    pub spec_factor: f32,
}

impl Default for SuffixDrafterConfig {
    fn default() -> Self {
        Self {
            max_pattern_len: 32,
            max_spec_tokens: 16,
            max_history_tokens: 16_384,
            min_match_len: 2,
            min_frequency: 1,
            spec_factor: 1.0,
        }
    }
}

impl SuffixDrafterConfig {
    /// Validate all configuration invariants, returning an error on invalid or inert values.
    pub fn validate(&self) -> Result<(), SpeculativeError> {
        if self.max_pattern_len == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "max_pattern_len must be > 0".to_string(),
            ));
        }
        if self.max_spec_tokens == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "max_spec_tokens must be > 0".to_string(),
            ));
        }
        if self.max_history_tokens == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "max_history_tokens must be > 0".to_string(),
            ));
        }
        if self.min_match_len == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "min_match_len must be > 0".to_string(),
            ));
        }
        if self.min_match_len > self.max_pattern_len {
            return Err(SpeculativeError::InvalidConfig(format!(
                "min_match_len ({}) must be <= max_pattern_len ({})",
                self.min_match_len, self.max_pattern_len
            )));
        }
        if self.max_history_tokens <= self.min_match_len {
            return Err(SpeculativeError::InvalidConfig(format!(
                "max_history_tokens ({}) must be > min_match_len ({})",
                self.max_history_tokens, self.min_match_len
            )));
        }
        if self.min_frequency == 0 {
            return Err(SpeculativeError::InvalidConfig(
                "min_frequency must be > 0".to_string(),
            ));
        }
        if !self.spec_factor.is_finite() || self.spec_factor <= 0.0 {
            return Err(SpeculativeError::InvalidConfig(format!(
                "spec_factor ({}) must be finite and > 0.0",
                self.spec_factor
            )));
        }
        Ok(())
    }
}

/// Compute deterministic greedy argmax over a logit slice.
///
/// Ties are broken deterministically in favor of the lowest token ID.
/// Returns an error if `logits` is empty or contains only `NaN` values.
pub fn greedy_argmax(logits: &[f32]) -> Result<u32, SpeculativeError> {
    if logits.is_empty() {
        return Err(SpeculativeError::TargetModelError(
            "empty logits slice".to_string(),
        ));
    }

    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;

    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() {
            continue;
        }
        if best_idx.is_none() || val > best_val {
            best_val = val;
            best_idx = Some(idx);
        }
    }

    let idx = best_idx
        .ok_or_else(|| SpeculativeError::TargetModelError("all logits are NaN".to_string()))?;
    u32::try_from(idx).map_err(|_| {
        SpeculativeError::TargetModelError("vocabulary index exceeds u32::MAX".to_string())
    })
}

#[cfg(test)]
#[path = "speculative_suffix_tests.rs"]
mod tests;
