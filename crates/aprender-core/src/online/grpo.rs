//! Group Relative Policy Optimization (GRPO) & Reasoning RLVR Objectives
//! (Vanilla GRPO, Dr. GRPO, DAPO, CISPO, GSPO, RLOO).

use crate::error::{AprenderError, Result};
use crate::online::rlvr::RewardResult;

/// Default reward-spread tolerance used to detect zero-variance groups.
pub const DEGENERATE_GROUP_TOL: f64 = 1e-12;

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
    /// Construct a rollout directly from a verifiable [`RewardResult`].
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
pub fn soft_overlong_penalty(len: usize, max_len: usize, cache_len: usize) -> Result<f64> {
    if max_len == 0 || cache_len == 0 || cache_len > max_len {
        return Err(err(
            "invalid overlong bounds: need 0 < cache_len <= max_len",
        ));
    }
    let threshold = max_len - cache_len;
    Ok(if len <= threshold {
        0.0
    } else {
        -((len - threshold).min(cache_len) as f64) / (cache_len as f64)
    })
}
/// Returns `true` when all rewards in a group are identical within `tol` (zero variance).
pub fn is_degenerate_group(rewards: &[f64], tol: f64) -> Result<bool> {
    if rewards.is_empty() || !tol.is_finite() || tol < 0.0 || !rewards.iter().all(|r| r.is_finite())
    {
        return Err(err("rewards must be finite non-empty and tol >= 0"));
    }
    let lo = rewards.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = rewards.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Ok((hi - lo) <= tol)
}
/// DAPO dynamic sampling filter: drops the group if all rollouts have identical rewards.
pub fn filter_group(rollouts: &[GroupRollout], tol: f64) -> Result<Vec<GroupRollout>> {
    let rewards: Vec<f64> = rollouts.iter().map(|r| r.reward).collect();
    let keep = !is_degenerate_group(&rewards, tol)?;
    Ok(if keep { rollouts.to_vec() } else { Vec::new() })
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
    /// Compute scalar group loss, dispatching each [`GrpoVariant`]'s surrogate and KL
    /// (`Vanilla` retains legacy linear `k1` KL; other variants use Schulman `k3` KL).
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
        if self.config.overlong_max_len.is_some() {
            return Err(err("overlong reward shaping requires compute_group_step"));
        }
        if self.config.variant == GrpoVariant::Dapo
            && is_degenerate_group(rewards, DEGENERATE_GROUP_TOL)?
        {
            return Ok(0.0);
        }
        let adv = self.group_advantages(rewards)?;
        let mut total = 0.0;
        for i in 0..n {
            total += scalar_term(
                &self.config,
                logprobs[i],
                old_logprobs[i],
                ref_logprobs[i],
                adv[i],
            )?;
        }
        let loss = total / n as f64;
        loss.is_finite()
            .then_some(loss)
            .ok_or_else(|| err("GRPO loss overflowed f64"))
    }
    /// Compute token-level group loss and analytical per-token gradients using the
    /// Schulman `k3` non-negative KL estimator (`exp(ref - log_pi) - (ref - log_pi) - 1`).
    pub fn compute_group_step(&self, rollouts: &[GroupRollout]) -> Result<GrpoStepOutput> {
        validate_rollouts(rollouts, self.config.kl_coeff > 0.0)?;
        let rewards = effective_rewards(rollouts, &self.config)?;
        if self.config.variant == GrpoVariant::Dapo
            && is_degenerate_group(&rewards, DEGENERATE_GROUP_TOL)?
        {
            let token_grads = rollouts
                .iter()
                .map(|r| vec![0.0; r.log_probs.len()])
                .collect();
            return Ok(GrpoStepOutput {
                loss: 0.0,
                token_grads,
                active_rollouts: 0,
                clipped_fraction: 0.0,
                skipped_zero_variance: true,
            });
        }
        let advs = self.group_advantages(&rewards)?;
        match self.config.variant {
            GrpoVariant::Vanilla | GrpoVariant::DrGrpo | GrpoVariant::Dapo => {
                step_token_ppo(rollouts, &advs, &self.config)
            }
            GrpoVariant::Cispo => step_cispo(rollouts, &advs, &self.config),
            GrpoVariant::Gspo => step_gspo(rollouts, &advs, &self.config),
            GrpoVariant::Rloo => step_rloo(rollouts, &advs, &self.config),
        }
    }
}
fn scalar_term(cfg: &GrpoConfig, lp: f64, old: f64, ref_lp: f64, adv: f64) -> Result<f64> {
    let (lo, hi) = cfg.clip_bounds();
    let kl = if cfg.variant == GrpoVariant::Vanilla {
        cfg.kl_coeff * (lp - ref_lp)
    } else {
        kl_k3(lp, ref_lp, cfg.kl_coeff)?.0
    };
    let surr = match cfg.variant {
        GrpoVariant::Cispo => cispo_phi(lp - old, lo, hi)?.0 * adv,
        GrpoVariant::Rloo => adv * lp,
        GrpoVariant::Vanilla | GrpoVariant::DrGrpo | GrpoVariant::Dapo | GrpoVariant::Gspo => {
            ppo_clipped_surrogate(checked_ratio(lp - old)?, adv, lo, hi).0
        }
    };
    Ok(-surr + kl)
}
fn effective_rewards(rollouts: &[GroupRollout], cfg: &GrpoConfig) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(rollouts.len());
    for r in rollouts {
        let pen = match (cfg.overlong_max_len, cfg.overlong_cache_len) {
            (Some(m), Some(c)) => soft_overlong_penalty(r.log_probs.len(), m, c)?,
            _ => 0.0,
        };
        let eff = r.reward + pen;
        if !eff.is_finite() {
            return Err(err("effective reward overflowed f64"));
        }
        out.push(eff);
    }
    Ok(out)
}
fn finish_step(
    loss: f64,
    token_grads: Vec<Vec<f64>>,
    clipped_fraction: f64,
) -> Result<GrpoStepOutput> {
    if !loss.is_finite() {
        return Err(err("GRPO loss overflowed f64"));
    }
    let active_rollouts = token_grads.len();
    Ok(GrpoStepOutput {
        loss,
        token_grads,
        active_rollouts,
        clipped_fraction,
        skipped_zero_variance: false,
    })
}

fn checked_ratio(log_diff: f64) -> Result<f64> {
    let ratio = log_diff.exp();
    if !ratio.is_finite() {
        return Err(err("policy ratio overflowed f64"));
    }
    Ok(ratio)
}

fn checked_grad(grad: f64) -> Result<f64> {
    if !grad.is_finite() {
        return Err(err("policy gradient overflowed f64"));
    }
    Ok(grad)
}

fn validate_rollouts(rollouts: &[GroupRollout], require_ref: bool) -> Result<()> {
    if rollouts.is_empty() {
        return Err(err("rollouts must be non-empty"));
    }
    rollouts
        .iter()
        .try_for_each(|r| validate_single_rollout(r, require_ref))
}

fn validate_single_rollout(r: &GroupRollout, require_ref: bool) -> Result<()> {
    let len = r.log_probs.len();
    let base_ok = r.reward.is_finite()
        && len > 0
        && r.old_log_probs.len() == len
        && r.log_probs.iter().all(|v| v.is_finite())
        && r.old_log_probs.iter().all(|v| v.is_finite());
    if !base_ok {
        return Err(err("rollout reward/log_probs/old_log_probs invalid"));
    }
    match &r.ref_log_probs {
        Some(ref_lp) if ref_lp.len() == len && ref_lp.iter().all(|v| v.is_finite()) => Ok(()),
        Some(_) => Err(err("ref_log_probs must match length and be finite")),
        None if require_ref => Err(err("ref_log_probs required when kl_coeff > 0.0")),
        None => Ok(()),
    }
}

/// Schulman k3 unbiased non-negative KL estimator (Shao et al., 2024 Eq. 4):
/// `D_k3 = exp(delta) - delta - 1`, `dD_k3/d(log_pi) = 1 - exp(delta)` (`delta = ref - log_pi`).
fn kl_k3(log_pi: f64, ref_lp: f64, kl_coeff: f64) -> Result<(f64, f64)> {
    if kl_coeff == 0.0 {
        return Ok((0.0, 0.0));
    }
    let delta = ref_lp - log_pi;
    let exp_m1 = delta.exp_m1();
    if !exp_m1.is_finite() {
        return Err(err("KL penalty overflowed f64"));
    }
    let kl_loss = kl_coeff * (exp_m1 - delta).max(0.0);
    let kl_grad = kl_coeff * (-exp_m1);
    if !(kl_loss.is_finite() && kl_grad.is_finite()) {
        return Err(err("KL penalty overflowed f64"));
    }
    Ok((kl_loss, kl_grad))
}

fn kl_term(rollout: &GroupRollout, t: usize, kl_coeff: f64) -> Result<(f64, f64)> {
    match &rollout.ref_log_probs {
        Some(ref_lp) if kl_coeff > 0.0 => kl_k3(rollout.log_probs[t], ref_lp[t], kl_coeff),
        _ => Ok((0.0, 0.0)),
    }
}

fn token_scale(
    config: &GrpoConfig,
    group_size: usize,
    rollout_len: usize,
    total_tokens: usize,
) -> Result<f64> {
    match config.variant {
        GrpoVariant::Vanilla => Ok(1.0 / (group_size as f64 * rollout_len as f64)),
        GrpoVariant::DrGrpo => {
            Ok(1.0 / (group_size as f64 * config.max_tokens.unwrap_or(1) as f64))
        }
        GrpoVariant::Dapo => Ok(1.0 / total_tokens as f64),
        GrpoVariant::Cispo | GrpoVariant::Gspo | GrpoVariant::Rloo => {
            Err(err("token_scale requires Vanilla, DrGrpo, or Dapo"))
        }
    }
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
    let (mut total_loss, mut clipped_count) = (0.0, 0usize);
    let mut token_grads = Vec::with_capacity(group_size);
    for (rollout, &adv) in rollouts.iter().zip(advantages) {
        let scale = token_scale(config, group_size, rollout.log_probs.len(), total_tokens)?;
        let mut grads = Vec::with_capacity(rollout.log_probs.len());
        for t in 0..rollout.log_probs.len() {
            let ratio = checked_ratio(rollout.log_probs[t] - rollout.old_log_probs[t])?;
            let (surr, pg_grad, is_clipped) = ppo_clipped_surrogate(ratio, adv, lo, hi);
            clipped_count += usize::from(is_clipped);
            let (kl_loss, kl_grad) = kl_term(rollout, t, config.kl_coeff)?;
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

/// Overflow-safe CISPO C^1 surrogate antiderivative (checks bounds before `exp`).
fn cispo_phi(log_diff: f64, lo: f64, hi: f64) -> Result<(f64, f64, bool)> {
    let (log_lo, log_hi) = (lo.ln(), hi.ln());
    let (phi, w, c) = if log_diff > log_hi {
        (hi * (1.0 + log_diff - log_hi), hi, true)
    } else if log_diff < log_lo {
        (lo * (1.0 + log_diff - log_lo), lo, true)
    } else {
        let r = log_diff.exp();
        (r, r, false)
    };
    if !phi.is_finite() {
        return Err(err("CISPO surrogate overflowed f64"));
    }
    Ok((phi, w, c))
}
fn step_cispo(rollouts: &[GroupRollout], advs: &[f64], cfg: &GrpoConfig) -> Result<GrpoStepOutput> {
    let (lo, hi) = cfg.clip_bounds();
    let total_tok: usize = rollouts.iter().map(|r| r.log_probs.len()).sum();
    let (scale, mut loss, mut clipped) = (1.0 / total_tok as f64, 0.0, 0usize);
    let mut grads = Vec::with_capacity(rollouts.len());
    for (r, &adv) in rollouts.iter().zip(advs) {
        let mut g = Vec::with_capacity(r.log_probs.len());
        for t in 0..r.log_probs.len() {
            let (phi, w, is_c) = cispo_phi(r.log_probs[t] - r.old_log_probs[t], lo, hi)?;
            clipped += usize::from(is_c);
            let (kl_l, kl_g) = kl_term(r, t, cfg.kl_coeff)?;
            loss += scale * (-phi * adv + kl_l);
            g.push(checked_grad(scale * (-w * adv + kl_g))?);
        }
        grads.push(g);
    }
    finish_step(loss, grads, clipped as f64 / total_tok as f64)
}
/// Sequence-level RLOO objective per Ahmadian et al. (2024): `1 / G` over summed
/// sequence log-probabilities (no `1 / |o_i|` length-averaging bias).
fn step_rloo(rollouts: &[GroupRollout], advs: &[f64], cfg: &GrpoConfig) -> Result<GrpoStepOutput> {
    let (scale, mut loss) = (1.0 / rollouts.len() as f64, 0.0);
    let mut grads = Vec::with_capacity(rollouts.len());
    for (r, &adv) in rollouts.iter().zip(advs) {
        let mut g = Vec::with_capacity(r.log_probs.len());
        for t in 0..r.log_probs.len() {
            let (kl_l, kl_g) = kl_term(r, t, cfg.kl_coeff)?;
            loss += scale * (-adv * r.log_probs[t] + kl_l);
            g.push(checked_grad(scale * (-adv + kl_g))?);
        }
        grads.push(g);
    }
    finish_step(loss, grads, 0.0)
}
fn step_gspo(rollouts: &[GroupRollout], advs: &[f64], cfg: &GrpoConfig) -> Result<GrpoStepOutput> {
    let (lo, hi) = cfg.clip_bounds();
    let (inv_g, mut loss, mut clipped) = (1.0 / rollouts.len() as f64, 0.0, 0usize);
    let mut grads = Vec::with_capacity(rollouts.len());
    for (r, &adv) in rollouts.iter().zip(advs) {
        let n = r.log_probs.len();
        let inv_len = 1.0 / n as f64;
        let sum_lr: f64 = (0..n).map(|t| r.log_probs[t] - r.old_log_probs[t]).sum();
        let (surr, pg_seq, is_c) =
            ppo_clipped_surrogate(checked_ratio(sum_lr * inv_len)?, adv, lo, hi);
        clipped += usize::from(is_c);
        let (mut kl_sum, mut g) = (0.0, Vec::with_capacity(n));
        for t in 0..n {
            let (kl_l, kl_g) = kl_term(r, t, cfg.kl_coeff)?;
            kl_sum += kl_l * inv_len;
            g.push(checked_grad(inv_g * inv_len * (pg_seq + kl_g))?);
        }
        loss += inv_g * (-surr + kl_sum);
        grads.push(g);
    }
    finish_step(loss, grads, clipped as f64 / rollouts.len() as f64)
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
