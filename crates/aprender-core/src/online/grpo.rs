//! Group Relative Policy Optimization (GRPO) & Reasoning RLVR Policy-Gradient
//! Objectives (Vanilla GRPO, Dr. GRPO, DAPO, CISPO, GSPO, RLOO).
//!
//! Provides both scalar sequence-level [`GrpoLoss::compute_loss`] and full
//! token-level group policy-gradient computation [`GrpoLoss::compute_group_step`]
//! with analytical per-token gradients `dL / d(log_pi_{i,t})`.
//!
//! # Supported Variants
//!
//! - [`GrpoVariant::Vanilla`] (Shao et al., 2024): Group-normalized advantages,
//!   symmetric PPO clipping, per-rollout length averaging `1/|o_i|`, optional KL.
//! - [`GrpoVariant::DrGrpo`] (Liu et al., 2025): Eliminates `1/|o_i|` length bias
//!   and `/std(r)` difficulty bias (`A_i = r_i - mean(r)`), `kl_coeff = 0.0` default.
//! - [`GrpoVariant::Dapo`] (Yu et al., 2025): Asymmetric Clip-Higher
//!   (`eps_low = 0.2`, `eps_high = 0.28`), dynamic sampling filter dropping
//!   zero-variance groups, token-level mean over active tokens, and soft overlong
//!   reward shaping ([`soft_overlong_penalty`]).
//! - [`GrpoVariant::Cispo`] (MiniMax-M1, 2025): Clips the detached importance
//!   sampling weight `w_t = sg(clip(r_t, 1 - eps_low, 1 + eps_high))` so
//!   `grad_log_pi = -w_t * A_i` never zeroes gradients on low-probability fork tokens.
//! - [`GrpoVariant::Gspo`] (Zheng et al., 2025): Sequence-level geometric-mean
//!   importance ratio `s_i = exp((1/|o_i|) * sum_t (log_pi_t - log_old_t))` clipped
//!   at the sequence level `[1 - eps_low, 1 + eps_high]`.
//! - [`GrpoVariant::Rloo`] (Ahmadian et al., 2024): Critic-free leave-one-out
//!   advantage `A_i = r_i - (1 / (G - 1)) * sum_{j != i} r_j`.

use crate::error::{AprenderError, Result};
use crate::online::rlvr::RewardResult;

const DEGENERATE_TOL: f64 = 1e-12;

fn err(msg: impl Into<String>) -> AprenderError {
    AprenderError::FormatError {
        message: msg.into(),
    }
}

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
    /// CISPO (MiniMax-M1, 2025): clips detached IS weight; never zeroes fork-token grads.
    Cispo,
    /// GSPO (Zheng et al., 2025): sequence-level geometric-mean importance ratio clipping.
    Gspo,
    /// RLOO (Ahmadian et al., 2024): REINFORCE Leave-One-Out critic-free baseline.
    Rloo,
}

/// Hyperparameters for [`GrpoLoss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrpoConfig {
    /// Lower clipping epsilon (`eps_low` in `(0.0, 1.0)`). Also used as `eps_high`
    /// when `clip_eps_high` is `None`.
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
    /// When `None`, Dr. GRPO uses unnormalized token sums averaged over the group.
    pub max_tokens: Option<usize>,
    /// Optional maximum sequence length `L_max` for DAPO soft overlong reward shaping.
    pub overlong_max_len: Option<usize>,
    /// Optional cache buffer length `L_cache` for DAPO soft overlong reward shaping.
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
    /// Preset configuration for Vanilla GRPO (Shao et al., 2024).
    #[must_use]
    pub fn vanilla() -> Self {
        Self::default()
    }

    /// Preset configuration for Dr. GRPO (Liu et al., 2025) with `kl_coeff = 0.0`.
    #[must_use]
    pub fn dr_grpo(max_tokens: Option<usize>) -> Self {
        Self {
            kl_coeff: 0.0,
            variant: GrpoVariant::DrGrpo,
            max_tokens,
            ..Self::default()
        }
    }

    /// Preset configuration for DAPO (Yu et al., 2025) with Clip-Higher `(0.2, 0.28)`.
    #[must_use]
    pub fn dapo() -> Self {
        Self {
            clip_eps: 0.2,
            clip_eps_high: Some(0.28),
            kl_coeff: 0.0,
            variant: GrpoVariant::Dapo,
            ..Self::default()
        }
    }

    /// Preset configuration for CISPO (MiniMax-M1, 2025).
    #[must_use]
    pub fn cispo() -> Self {
        Self {
            clip_eps: 0.2,
            clip_eps_high: Some(0.28),
            kl_coeff: 0.0,
            variant: GrpoVariant::Cispo,
            ..Self::default()
        }
    }

    /// Preset configuration for GSPO (Zheng et al., 2025).
    #[must_use]
    pub fn gspo() -> Self {
        Self {
            clip_eps: 0.2,
            clip_eps_high: None,
            kl_coeff: 0.0,
            variant: GrpoVariant::Gspo,
            ..Self::default()
        }
    }

    /// Preset configuration for RLOO (Ahmadian et al., 2024).
    #[must_use]
    pub fn rloo() -> Self {
        Self {
            kl_coeff: 0.0,
            variant: GrpoVariant::Rloo,
            ..Self::default()
        }
    }

    /// Effective `(eps_low, eps_high)` pair.
    #[must_use]
    pub fn clip_bounds(&self) -> (f64, f64) {
        let eps_hi = self.clip_eps_high.unwrap_or(self.clip_eps);
        (1.0 - self.clip_eps, 1.0 + eps_hi)
    }

    /// Validate configuration hyperparameters, failing closed on invalid values.
    pub fn validate(&self) -> Result<()> {
        self.validate_clip_params()?;
        self.validate_kl_and_std()?;
        self.validate_length_params()
    }

    fn validate_clip_params(&self) -> Result<()> {
        if !self.clip_eps.is_finite() || self.clip_eps <= 0.0 || self.clip_eps >= 1.0 {
            return Err(err("clip_eps must be finite in (0.0, 1.0)"));
        }
        if let Some(hi) = self.clip_eps_high {
            if !hi.is_finite() || hi < 0.0 {
                return Err(err("clip_eps_high must be non-negative finite"));
            }
        }
        Ok(())
    }

    fn validate_kl_and_std(&self) -> Result<()> {
        if !self.kl_coeff.is_finite() || self.kl_coeff < 0.0 {
            return Err(err("kl_coeff must be non-negative finite"));
        }
        if !self.std_eps.is_finite() || self.std_eps <= 0.0 {
            return Err(err("std_eps must be positive finite"));
        }
        Ok(())
    }

    fn validate_length_params(&self) -> Result<()> {
        if self.max_tokens == Some(0) {
            return Err(err("max_tokens must be > 0"));
        }
        match (self.overlong_max_len, self.overlong_cache_len) {
            (Some(max_len), Some(cache_len)) => {
                if max_len == 0 || cache_len == 0 || cache_len > max_len {
                    return Err(err(
                        "overlong_max_len and overlong_cache_len must satisfy 0 < cache_len <= max_len",
                    ));
                }
            }
            (Some(_), None) | (None, Some(_)) => {
                return Err(err(
                    "overlong_max_len and overlong_cache_len must both be set or both be None",
                ));
            }
            (None, None) => {}
        }
        Ok(())
    }
}

/// A single sampled rollout within a prompt group.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupRollout {
    /// Per-token log-probabilities under the current policy.
    pub log_probs: Vec<f64>,
    /// Per-token log-probabilities under the sampling (old) policy.
    pub old_log_probs: Vec<f64>,
    /// Optional per-token log-probabilities under the reference policy (required if `kl_coeff > 0`).
    pub ref_log_probs: Option<Vec<f64>>,
    /// Scalar reward for this rollout.
    pub reward: f64,
}

impl GroupRollout {
    /// Construct a rollout directly from a [`RewardResult`] produced by a verifiable reward.
    #[must_use]
    pub fn from_reward_result(
        log_probs: Vec<f64>,
        old_log_probs: Vec<f64>,
        ref_log_probs: Option<Vec<f64>>,
        result: &RewardResult,
    ) -> Self {
        Self {
            log_probs,
            old_log_probs,
            ref_log_probs,
            reward: result.score,
        }
    }
}

/// Output of one token-level group policy-gradient step.
#[derive(Debug, Clone, PartialEq)]
pub struct GrpoStepOutput {
    /// Total scalar loss for the group.
    pub loss: f64,
    /// Analytical gradients `dL / d(log_probs[i][t])` for each rollout and token.
    pub token_grads: Vec<Vec<f64>>,
    /// Number of active rollouts contributing to the loss (`0` if skipped).
    pub active_rollouts: usize,
    /// Fraction of tokens (or sequences for GSPO) whose importance ratio was clipped.
    pub clipped_fraction: f64,
    /// `true` if the group was skipped due to zero reward variance (DAPO dynamic sampling).
    pub skipped_zero_variance: bool,
}

/// DAPO soft overlong reward penalty (Yu et al., 2025).
///
/// Returns `0.0` for `len <= max_len - cache_len`, linearly ramps down to `-1.0`
/// over `(max_len - cache_len, max_len]`, and returns `-1.0` for `len > max_len`.
pub fn soft_overlong_penalty(len: usize, max_len: usize, cache_len: usize) -> Result<f64> {
    if max_len == 0 || cache_len == 0 || cache_len > max_len {
        return Err(err(
            "soft_overlong_penalty requires 0 < cache_len <= max_len",
        ));
    }
    let threshold = max_len - cache_len;
    if len <= threshold {
        Ok(0.0)
    } else if len <= max_len {
        Ok(-((len - threshold) as f64) / (cache_len as f64))
    } else {
        Ok(-1.0)
    }
}

/// Returns `true` when all rewards in a group are identical within `tol` (zero variance).
pub fn is_degenerate_group(rewards: &[f64], tol: f64) -> Result<bool> {
    if rewards.is_empty() || !rewards.iter().all(|r| r.is_finite()) {
        return Err(err("rewards must be non-empty and finite"));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(err("tol must be non-negative finite"));
    }
    let mut min_r = f64::INFINITY;
    let mut max_r = f64::NEG_INFINITY;
    for &r in rewards {
        min_r = min_r.min(r);
        max_r = max_r.max(r);
    }
    Ok((max_r - min_r) <= tol)
}

/// DAPO dynamic sampling filter: drops the group if all rollouts have identical rewards.
pub fn filter_group(rollouts: &[GroupRollout], tol: f64) -> Result<Vec<GroupRollout>> {
    if rollouts.is_empty() {
        return Err(err("rollouts must be non-empty"));
    }
    let rewards: Vec<f64> = rollouts.iter().map(|r| r.reward).collect();
    if is_degenerate_group(&rewards, tol)? {
        Ok(Vec::new())
    } else {
        Ok(rollouts.to_vec())
    }
}

/// Fail-closed Group Relative Policy Optimization loss calculator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrpoLoss {
    config: GrpoConfig,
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

    /// Compute group advantages according to the configured [`GrpoVariant`].
    ///
    /// - `Vanilla` / `Dapo` / `Cispo` / `Gspo`: `(r_i - mean(r)) / (std(r) + std_eps)`
    /// - `DrGrpo`: `r_i - mean(r)` (no `/std` division)
    /// - `Rloo`: `r_i - (1 / (G - 1)) * sum_{j != i} r_j` (requires `G >= 2`)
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

    /// Compute mean clipped GRPO loss with KL penalty over one prompt group
    /// (sequence-level scalar API).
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
        let (lo, hi) = self.config.clip_bounds();
        let mut total = 0.0;
        for i in 0..n {
            let ratio = checked_ratio(logprobs[i] - old_logprobs[i])?;
            let surr = (ratio * adv[i]).min(ratio.clamp(lo, hi) * adv[i]);
            total += -surr + self.config.kl_coeff * (logprobs[i] - ref_logprobs[i]);
        }
        let loss = total / n as f64;
        loss.is_finite()
            .then_some(loss)
            .ok_or_else(|| err("GRPO loss overflowed f64"))
    }

    /// Compute token-level group loss and analytical per-token gradients for the
    /// configured [`GrpoVariant`].
    pub fn compute_group_step(&self, rollouts: &[GroupRollout]) -> Result<GrpoStepOutput> {
        validate_rollouts(rollouts, self.config.kl_coeff > 0.0)?;
        let rewards = effective_rewards(rollouts, &self.config)?;

        if self.config.variant == GrpoVariant::Dapo
            && is_degenerate_group(&rewards, DEGENERATE_TOL)?
        {
            let zero_grads = rollouts
                .iter()
                .map(|r| vec![0.0; r.log_probs.len()])
                .collect();
            return Ok(GrpoStepOutput {
                loss: 0.0,
                token_grads: zero_grads,
                active_rollouts: 0,
                clipped_fraction: 0.0,
                skipped_zero_variance: true,
            });
        }

        let advantages = self.group_advantages(&rewards)?;
        match self.config.variant {
            GrpoVariant::Vanilla | GrpoVariant::DrGrpo | GrpoVariant::Dapo => {
                step_token_ppo(rollouts, &advantages, &self.config)
            }
            GrpoVariant::Cispo => step_cispo(rollouts, &advantages, &self.config),
            GrpoVariant::Gspo => step_gspo(rollouts, &advantages, &self.config),
            GrpoVariant::Rloo => step_rloo(rollouts, &advantages, &self.config),
        }
    }
}

fn checked_ratio(log_diff: f64) -> Result<f64> {
    let ratio = log_diff.exp();
    if !ratio.is_finite() {
        return Err(err("policy ratio overflowed f64"));
    }
    Ok(ratio)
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
    let n = rewards.len() as f64;
    let mean = rewards.iter().sum::<f64>() / n;
    if !mean.is_finite() {
        return Err(err("reward mean overflowed f64"));
    }
    let adv: Vec<f64> = rewards.iter().map(|r| r - mean).collect();
    if !all_finite(&adv) {
        return Err(err("Dr. GRPO advantages overflowed f64"));
    }
    Ok(adv)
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
    if !all_finite(&adv) {
        return Err(err("RLOO advantages overflowed f64"));
    }
    Ok(adv)
}

fn validate_rollouts(rollouts: &[GroupRollout], require_ref: bool) -> Result<()> {
    if rollouts.is_empty() {
        return Err(err("rollouts must be non-empty"));
    }
    for r in rollouts {
        validate_single_rollout(r, require_ref)?;
    }
    Ok(())
}

fn validate_single_rollout(r: &GroupRollout, require_ref: bool) -> Result<()> {
    if !r.reward.is_finite() {
        return Err(err("rollout reward must be finite"));
    }
    let len = r.log_probs.len();
    if len == 0 || r.old_log_probs.len() != len {
        return Err(err(
            "rollout log_probs and old_log_probs must be non-empty and equal length",
        ));
    }
    if !all_finite(&r.log_probs) || !all_finite(&r.old_log_probs) {
        return Err(err("rollout log_probs and old_log_probs must be finite"));
    }
    validate_ref_log_probs(&r.ref_log_probs, len, require_ref)
}

fn all_finite(slice: &[f64]) -> bool {
    slice.iter().all(|v| v.is_finite())
}

fn validate_ref_log_probs(
    ref_log_probs: &Option<Vec<f64>>,
    expected_len: usize,
    require_ref: bool,
) -> Result<()> {
    match ref_log_probs {
        Some(ref_lp) => {
            if ref_lp.len() != expected_len || !ref_lp.iter().all(|v| v.is_finite()) {
                return Err(err(
                    "ref_log_probs must match log_probs length and be finite",
                ));
            }
            Ok(())
        }
        None if require_ref => Err(err("ref_log_probs required when kl_coeff > 0.0")),
        None => Ok(()),
    }
}

fn effective_rewards(rollouts: &[GroupRollout], config: &GrpoConfig) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(rollouts.len());
    for r in rollouts {
        let penalty = match (config.overlong_max_len, config.overlong_cache_len) {
            (Some(max_len), Some(cache_len)) => {
                soft_overlong_penalty(r.log_probs.len(), max_len, cache_len)?
            }
            _ => 0.0,
        };
        let eff = r.reward + penalty;
        if !eff.is_finite() {
            return Err(err("effective reward overflowed f64"));
        }
        out.push(eff);
    }
    Ok(out)
}

fn token_scale(
    variant: GrpoVariant,
    group_size: usize,
    rollout_len: usize,
    total_tokens: usize,
    max_tokens: Option<usize>,
) -> f64 {
    match variant {
        GrpoVariant::Vanilla => 1.0 / (group_size as f64 * rollout_len as f64),
        GrpoVariant::DrGrpo => match max_tokens {
            Some(m) => 1.0 / (group_size as f64 * m as f64),
            None => 1.0 / group_size as f64,
        },
        GrpoVariant::Dapo => 1.0 / total_tokens as f64,
        _ => 1.0 / total_tokens as f64,
    }
}

fn kl_term(rollout: &GroupRollout, t: usize, kl_coeff: f64) -> (f64, f64) {
    if kl_coeff == 0.0 {
        return (0.0, 0.0);
    }
    match &rollout.ref_log_probs {
        Some(ref_lp) => (kl_coeff * (rollout.log_probs[t] - ref_lp[t]), kl_coeff),
        None => (0.0, 0.0),
    }
}

fn checked_grad(grad: f64) -> Result<f64> {
    if !grad.is_finite() {
        return Err(err("policy gradient overflowed f64"));
    }
    Ok(grad)
}

fn ppo_clipped_surrogate(ratio: f64, adv: f64, lo: f64, hi: f64) -> (f64, f64, bool) {
    let is_clipped = (adv > 0.0 && ratio > hi) || (adv < 0.0 && ratio < lo);
    if is_clipped {
        (ratio.clamp(lo, hi) * adv, 0.0, true)
    } else {
        (ratio * adv, -ratio * adv, false)
    }
}

fn step_token_ppo(
    rollouts: &[GroupRollout],
    advantages: &[f64],
    config: &GrpoConfig,
) -> Result<GrpoStepOutput> {
    let (lo, hi) = config.clip_bounds();
    let group_size = rollouts.len();
    let total_tokens: usize = rollouts.iter().map(|r| r.log_probs.len()).sum();
    let mut total_loss = 0.0;
    let mut token_grads = Vec::with_capacity(group_size);
    let mut clipped_count = 0usize;

    for (rollout, &adv) in rollouts.iter().zip(advantages) {
        let scale = token_scale(
            config.variant,
            group_size,
            rollout.log_probs.len(),
            total_tokens,
            config.max_tokens,
        );
        let mut grads = Vec::with_capacity(rollout.log_probs.len());
        for t in 0..rollout.log_probs.len() {
            let ratio = checked_ratio(rollout.log_probs[t] - rollout.old_log_probs[t])?;
            let (surr, pg_grad, is_clipped) = ppo_clipped_surrogate(ratio, adv, lo, hi);
            clipped_count += usize::from(is_clipped);
            let (kl_loss, kl_grad) = kl_term(rollout, t, config.kl_coeff);
            total_loss += scale * (-surr + kl_loss);
            grads.push(checked_grad(scale * (pg_grad + kl_grad))?);
        }
        token_grads.push(grads);
    }

    if !total_loss.is_finite() {
        return Err(err("GRPO loss overflowed f64"));
    }
    Ok(GrpoStepOutput {
        loss: total_loss,
        token_grads,
        active_rollouts: group_size,
        clipped_fraction: clipped_count as f64 / total_tokens as f64,
        skipped_zero_variance: false,
    })
}

/// CISPO C^1-smooth surrogate antiderivative whose derivative w.r.t. `log_pi`
/// is identically `clip(exp(log_diff), lo, hi)` everywhere (including clipped regions).
fn cispo_phi(log_diff: f64, ratio: f64, lo: f64, hi: f64) -> (f64, f64, bool) {
    if ratio > hi {
        (hi * (1.0 + log_diff - hi.ln()), hi, true)
    } else if ratio < lo {
        (lo * (1.0 + log_diff - lo.ln()), lo, true)
    } else {
        (ratio, ratio, false)
    }
}

fn step_cispo(
    rollouts: &[GroupRollout],
    advantages: &[f64],
    config: &GrpoConfig,
) -> Result<GrpoStepOutput> {
    let (lo, hi) = config.clip_bounds();
    let total_tokens: usize = rollouts.iter().map(|r| r.log_probs.len()).sum();
    let scale = 1.0 / total_tokens as f64;
    let mut total_loss = 0.0;
    let mut token_grads = Vec::with_capacity(rollouts.len());
    let mut clipped_count = 0usize;

    for (rollout, &adv) in rollouts.iter().zip(advantages) {
        let mut grads = Vec::with_capacity(rollout.log_probs.len());
        for t in 0..rollout.log_probs.len() {
            let log_diff = rollout.log_probs[t] - rollout.old_log_probs[t];
            let ratio = checked_ratio(log_diff)?;
            let (phi, weight, clipped) = cispo_phi(log_diff, ratio, lo, hi);
            clipped_count += usize::from(clipped);
            let (kl_loss, kl_grad) = kl_term(rollout, t, config.kl_coeff);
            total_loss += scale * (-phi * adv + kl_loss);
            grads.push(checked_grad(scale * (-weight * adv + kl_grad))?);
        }
        token_grads.push(grads);
    }

    if !total_loss.is_finite() {
        return Err(err("CISPO loss overflowed f64"));
    }
    Ok(GrpoStepOutput {
        loss: total_loss,
        token_grads,
        active_rollouts: rollouts.len(),
        clipped_fraction: clipped_count as f64 / total_tokens as f64,
        skipped_zero_variance: false,
    })
}

fn step_gspo(
    rollouts: &[GroupRollout],
    advantages: &[f64],
    config: &GrpoConfig,
) -> Result<GrpoStepOutput> {
    let (lo, hi) = config.clip_bounds();
    let group_size = rollouts.len();
    let inv_g = 1.0 / group_size as f64;
    let mut total_loss = 0.0;
    let mut token_grads = Vec::with_capacity(group_size);
    let mut clipped_seqs = 0usize;

    for (rollout, &adv) in rollouts.iter().zip(advantages) {
        let seq_len = rollout.log_probs.len();
        let inv_len = 1.0 / seq_len as f64;
        let mean_log_ratio = rollout
            .log_probs
            .iter()
            .zip(&rollout.old_log_probs)
            .map(|(lp, old)| lp - old)
            .sum::<f64>()
            * inv_len;
        let seq_ratio = checked_ratio(mean_log_ratio)?;
        let (surr, pg_seq_grad, is_clipped) = ppo_clipped_surrogate(seq_ratio, adv, lo, hi);
        clipped_seqs += usize::from(is_clipped);
        let pg_token_grad = inv_g * inv_len * pg_seq_grad;
        let mut kl_sum = 0.0;
        let mut grads = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let (kl_loss, kl_grad) = kl_term(rollout, t, config.kl_coeff);
            kl_sum += kl_loss * inv_len;
            grads.push(checked_grad(pg_token_grad + inv_g * inv_len * kl_grad)?);
        }
        total_loss += inv_g * (-surr + kl_sum);
        token_grads.push(grads);
    }

    if !total_loss.is_finite() {
        return Err(err("GSPO loss overflowed f64"));
    }
    Ok(GrpoStepOutput {
        loss: total_loss,
        token_grads,
        active_rollouts: group_size,
        clipped_fraction: clipped_seqs as f64 / group_size as f64,
        skipped_zero_variance: false,
    })
}

fn step_rloo(
    rollouts: &[GroupRollout],
    advantages: &[f64],
    config: &GrpoConfig,
) -> Result<GrpoStepOutput> {
    let group_size = rollouts.len();
    let mut total_loss = 0.0;
    let mut token_grads = Vec::with_capacity(group_size);

    for (rollout, &adv) in rollouts.iter().zip(advantages) {
        let scale = 1.0 / (group_size as f64 * rollout.log_probs.len() as f64);
        let mut grads = Vec::with_capacity(rollout.log_probs.len());
        for t in 0..rollout.log_probs.len() {
            let (kl_loss, kl_grad) = kl_term(rollout, t, config.kl_coeff);
            total_loss += scale * (-adv * rollout.log_probs[t] + kl_loss);
            grads.push(checked_grad(scale * (-adv + kl_grad))?);
        }
        token_grads.push(grads);
    }

    if !total_loss.is_finite() {
        return Err(err("RLOO loss overflowed f64"));
    }
    Ok(GrpoStepOutput {
        loss: total_loss,
        token_grads,
        active_rollouts: group_size,
        clipped_fraction: 0.0,
        skipped_zero_variance: false,
    })
}

#[cfg(test)]
#[path = "grpo_tests.rs"]
mod tests;
