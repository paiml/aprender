//! Group Relative Policy Optimization (GRPO) & Reasoning RLVR Objectives
//! (Vanilla GRPO, Dr. GRPO, DAPO, CISPO, GSPO, RLOO).

use crate::error::{AprenderError, Result};

/// Reasoning RLVR policy-gradient variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GrpoVariant {
    /// Vanilla GRPO (Shao et al., 2024).
    #[default]
    Vanilla,
    /// Dr. GRPO (Liu et al., 2025): removes length bias and std division.
    DrGrpo,
    /// DAPO (Yu et al., 2025): asymmetric Clip-Higher, dynamic sampling, token mean.
    Dapo,
    /// CISPO (MiniMax-M1, 2025): clips detached IS weight; preserves fork-token grads.
    Cispo,
    /// GSPO (Zheng et al., 2025): sequence-level geometric-mean ratio clipping.
    Gspo,
    /// RLOO (Ahmadian et al., 2024): REINFORCE Leave-One-Out critic-free baseline.
    Rloo,
}

/// Hyperparameters for [`GrpoLoss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrpoConfig {
    /// Lower clipping epsilon (`eps_low` in `(0.0, 1.0)`).
    pub clip_eps: f64,
    /// Optional upper clipping epsilon (`eps_high >= 0.0`) for asymmetric Clip-Higher.
    pub clip_eps_high: Option<f64>,
    /// KL divergence penalty coefficient (`>= 0.0`).
    pub kl_coeff: f64,
    /// Numerical stability epsilon added to group reward standard deviation (`> 0.0`).
    pub std_eps: f64,
    /// Policy-gradient variant.
    pub variant: GrpoVariant,
    /// Optional constant token normalizer for Dr. GRPO (`1 / max_tokens` per rollout).
    pub max_tokens: Option<usize>,
    /// Optional `L_max` for soft overlong reward shaping (applied in `compute_group_step`
    /// across all variants when both `overlong_max_len` and `overlong_cache_len` are `Some`).
    pub overlong_max_len: Option<usize>,
    /// Optional `L_cache` buffer length for soft overlong reward shaping.
    pub overlong_cache_len: Option<usize>,
}

impl Default for GrpoConfig {
    fn default() -> Self {
        Self {
            clip_eps: 0.2,
            clip_eps_high: None,
            kl_coeff: 0.04,
            std_eps: 1e-8,
            variant: GrpoVariant::Vanilla,
            max_tokens: None,
            overlong_max_len: None,
            overlong_cache_len: None,
        }
    }
}

impl GrpoConfig {
    /// Preset for Vanilla GRPO (Shao et al., 2024).
    #[must_use]
    pub fn vanilla() -> Self {
        Self::default()
    }
    /// Preset for Dr. GRPO (Liu et al., 2025) with `kl_coeff = 0.0`.
    #[must_use]
    pub fn dr_grpo(max_tokens: Option<usize>) -> Self {
        Self {
            kl_coeff: 0.0,
            variant: GrpoVariant::DrGrpo,
            max_tokens,
            ..Self::default()
        }
    }
    /// Preset for DAPO (Yu et al., 2025) with Clip-Higher `(0.2, 0.28)`.
    #[must_use]
    pub fn dapo() -> Self {
        Self {
            clip_eps_high: Some(0.28),
            kl_coeff: 0.0,
            variant: GrpoVariant::Dapo,
            ..Self::default()
        }
    }
    /// Preset for CISPO (MiniMax-M1, 2025).
    #[must_use]
    pub fn cispo() -> Self {
        Self {
            clip_eps_high: Some(0.28),
            kl_coeff: 0.0,
            variant: GrpoVariant::Cispo,
            ..Self::default()
        }
    }
    /// Preset for GSPO (Zheng et al., 2025).
    #[must_use]
    pub fn gspo() -> Self {
        Self {
            kl_coeff: 0.0,
            variant: GrpoVariant::Gspo,
            ..Self::default()
        }
    }
    /// Preset for RLOO (Ahmadian et al., 2024).
    #[must_use]
    pub fn rloo() -> Self {
        Self {
            kl_coeff: 0.0,
            variant: GrpoVariant::Rloo,
            ..Self::default()
        }
    }
    /// Effective `(1 - eps_low, 1 + eps_high)` clipping interval.
    #[must_use]
    pub fn clip_bounds(&self) -> (f64, f64) {
        (
            1.0 - self.clip_eps,
            1.0 + self.clip_eps_high.unwrap_or(self.clip_eps),
        )
    }
    /// Validate configuration hyperparameters, failing closed on invalid values.
    pub fn validate(&self) -> Result<()> {
        let clip_ok = self.clip_eps.is_finite() && self.clip_eps > 0.0 && self.clip_eps < 1.0;
        let hi_ok = self
            .clip_eps_high
            .map_or(true, |h| h.is_finite() && h >= 0.0);
        let kl_ok = self.kl_coeff.is_finite() && self.kl_coeff >= 0.0;
        let std_ok = self.std_eps.is_finite() && self.std_eps > 0.0;
        let tok_ok = self.max_tokens != Some(0);
        let overlong_ok = match (self.overlong_max_len, self.overlong_cache_len) {
            (Some(max_l), Some(cache_l)) => max_l > 0 && cache_l > 0 && cache_l <= max_l,
            (None, None) => true,
            _ => false,
        };
        if !(clip_ok && hi_ok && kl_ok && std_ok && tok_ok && overlong_ok) {
            return Err(err("invalid GrpoConfig hyperparameters"));
        }
        Ok(())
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
        config.validate()?;
        Ok(Self { config })
    }
    /// Return the underlying configuration.
    #[must_use]
    pub fn config(&self) -> &GrpoConfig {
        &self.config
    }
    /// Compute group-relative advantages according to the configured [`GrpoVariant`].
    pub fn group_advantages(&self, rewards: &[f64]) -> Result<Vec<f64>> {
        if rewards.is_empty() || !rewards.iter().all(|r| r.is_finite()) {
            return Err(err("rewards must be non-empty and finite"));
        }
        match self.config.variant {
            GrpoVariant::DrGrpo => dr_grpo_advantages(rewards),
            GrpoVariant::Rloo => rloo_advantages(rewards),
            GrpoVariant::Vanilla | GrpoVariant::Dapo | GrpoVariant::Cispo | GrpoVariant::Gspo => {
                standard_advantages(rewards, self.config.std_eps)
            }
        }
    }
    /// Compute mean clipped GRPO loss with KL penalty over one prompt group.
    pub fn compute_loss(
        &self,
        logprobs: &[f64],
        old_logprobs: &[f64],
        ref_logprobs: &[f64],
        rewards: &[f64],
    ) -> Result<f64> {
        if self.config.variant != GrpoVariant::Vanilla {
            return Err(err("scalar compute_loss supports Vanilla GRPO only"));
        }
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
        let (lo, hi) = self.config.clip_bounds();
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

fn standard_advantages(rewards: &[f64], std_eps: f64) -> Result<Vec<f64>> {
    if rewards.iter().all(|&r| r == rewards[0]) {
        return Ok(vec![0.0; rewards.len()]);
    }
    let n = rewards.len() as f64;
    let mean = rewards.iter().sum::<f64>() / n;
    let var = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
    if !(mean.is_finite() && var.is_finite()) {
        return Err(err("reward statistics overflowed f64"));
    }
    let denom = var.sqrt() + std_eps;
    Ok(rewards.iter().map(|r| (r - mean) / denom).collect())
}

fn dr_grpo_advantages(rewards: &[f64]) -> Result<Vec<f64>> {
    let mean = rewards.iter().sum::<f64>() / rewards.len() as f64;
    if !mean.is_finite() {
        return Err(err("reward mean overflowed f64"));
    }
    let adv: Vec<f64> = rewards.iter().map(|r| r - mean).collect();
    adv.iter()
        .all(|v| v.is_finite())
        .then_some(adv)
        .ok_or_else(|| err("Dr. GRPO advantages overflowed f64"))
}

fn rloo_advantages(rewards: &[f64]) -> Result<Vec<f64>> {
    if rewards.len() < 2 {
        return Err(err("RLOO requires at least 2 rollouts in a group"));
    }
    let total: f64 = rewards.iter().sum();
    if !total.is_finite() {
        return Err(err("reward sum overflowed f64"));
    }
    let denom = (rewards.len() - 1) as f64;
    let adv: Vec<f64> = rewards.iter().map(|&r| r - (total - r) / denom).collect();
    adv.iter()
        .all(|v| v.is_finite())
        .then_some(adv)
        .ok_or_else(|| err("RLOO advantages overflowed f64"))
}

#[cfg(test)]
#[path = "grpo_tests.rs"]
mod tests;
