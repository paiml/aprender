//! Lexicographic hard binary veto for verifiable RL rewards (SRL-01b, Refs #9394).
use crate::error::{AprenderError, Result};

/// Verifier verdict paired with a bounded shaped reward in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifiableOutcome {
    /// Hard binary verifier verdict; `false` vetoes the reward to exact `0.0`.
    pub verified: bool,
    /// Bounded shaped reward in `[0.0, 1.0]`, applied only when `verified == true`.
    pub shaped_reward: f64,
}

impl VerifiableOutcome {
    /// Return the veto-gated reward in `[0.0, 1.0]`, failing closed on non-finite or out-of-range scores.
    pub fn effective_reward(&self) -> Result<f64> {
        let r = self.shaped_reward;
        if !r.is_finite() || !(0.0..=1.0).contains(&r) {
            return Err(AprenderError::FormatError {
                message: format!("shaped_reward must be finite in [0.0, 1.0], got {r}"),
            });
        }
        Ok(if self.verified { r } else { 0.0 })
    }
}

/// Apply the hard binary veto across a non-empty batch of [`VerifiableOutcome`]s.
pub fn apply_binary_veto(outcomes: &[VerifiableOutcome]) -> Result<Vec<f64>> {
    if outcomes.is_empty() {
        return Err(AprenderError::FormatError {
            message: "outcomes must be non-empty".into(),
        });
    }
    outcomes
        .iter()
        .map(VerifiableOutcome::effective_reward)
        .collect()
}

#[cfg(test)]
#[path = "rl_veto_tests.rs"]
mod tests;
