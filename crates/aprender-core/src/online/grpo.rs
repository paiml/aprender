//! Group Relative Policy Optimization (GRPO) loss (SRL-01a, Refs #9394 / #8016).
use crate::error::{AprenderError, Result};

/// Hyperparameters for [`GrpoLoss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrpoConfig {
    pub clip_eps: f64,
    pub kl_coeff: f64,
    pub std_eps: f64,
}
impl Default for GrpoConfig {
    fn default() -> Self {
        Self {
            clip_eps: 0.2,
            kl_coeff: 0.04,
            std_eps: 1e-8,
        }
    }
}
/// Fail-closed Group Relative Policy Optimization loss calculator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrpoLoss {
    config: GrpoConfig,
}
fn err(msg: &str) -> AprenderError {
    AprenderError::FormatError {
        message: msg.into(),
    }
}
impl GrpoLoss {
    /// Construct a validated [`GrpoLoss`], failing closed on invalid hyperparameters.
    pub fn new(config: GrpoConfig) -> Result<Self> {
        let ok = config.clip_eps.is_finite()
            && config.clip_eps > 0.0
            && config.clip_eps < 1.0
            && config.kl_coeff.is_finite()
            && config.kl_coeff >= 0.0
            && config.std_eps.is_finite()
            && config.std_eps > 0.0;
        ok.then_some(Self { config })
            .ok_or_else(|| err("invalid GrpoConfig hyperparameters"))
    }
    /// Compute group-relative advantages `A_i = (r_i - mean(r)) / (std(r) + std_eps)`.
    pub fn group_advantages(&self, rewards: &[f64]) -> Result<Vec<f64>> {
        if rewards.is_empty() || !rewards.iter().all(|r| r.is_finite()) {
            return Err(err("rewards must be non-empty and finite"));
        }
        if rewards.iter().all(|&r| r == rewards[0]) {
            return Ok(vec![0.0; rewards.len()]);
        }
        let n = rewards.len() as f64;
        let mean = rewards.iter().sum::<f64>() / n;
        let var = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
        if !(mean.is_finite() && var.is_finite()) {
            return Err(err("reward statistics overflowed f64"));
        }
        let denom = var.sqrt() + self.config.std_eps;
        Ok(rewards.iter().map(|r| (r - mean) / denom).collect())
    }
    /// Compute mean clipped GRPO loss with KL penalty over one prompt group.
    pub fn compute_loss(
        &self,
        logprobs: &[f64],
        old_logprobs: &[f64],
        ref_logprobs: &[f64],
        rewards: &[f64],
    ) -> Result<f64> {
        let n = rewards.len();
        let all = [logprobs, old_logprobs, ref_logprobs];
        if n == 0
            || !all
                .iter()
                .all(|s| s.len() == n && s.iter().all(|v| v.is_finite()))
        {
            return Err(err("slices must be non-empty, equal length, and finite"));
        }
        let adv = self.group_advantages(rewards)?;
        let (lo, hi) = (1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps);
        let mut total = 0.0;
        for i in 0..n {
            let ratio = (logprobs[i] - old_logprobs[i]).exp();
            if !ratio.is_finite() {
                return Err(err("policy ratio overflowed f64"));
            }
            let surr = (ratio * adv[i]).min(ratio.clamp(lo, hi) * adv[i]);
            total += -surr + self.config.kl_coeff * (logprobs[i] - ref_logprobs[i]);
        }
        let loss = total / n as f64;
        loss.is_finite()
            .then_some(loss)
            .ok_or_else(|| err("GRPO loss overflowed f64"))
    }
}
#[cfg(test)]
#[path = "grpo_tests.rs"]
mod tests;
