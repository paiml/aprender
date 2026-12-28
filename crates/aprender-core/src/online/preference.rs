//! Preference Alignment Objectives (SimPO, ORPO, KTO, IPO)
//!
//! Implements modern preference alignment loss objectives and their analytical
//! gradients for direct policy optimization without reward-model training:
//!
//! - **SimPO** (Meng et al., 2024): Reference-free, length-normalized margin objective.
//! - **ORPO** (Hong et al., 2024): Monolithic SFT + odds-ratio preference alignment.
//! - **KTO** (Ethayarajh et al., 2024): Unpaired prospect-theory alignment with KL reference point.
//! - **IPO** (Azar et al., 2023): Squared PsiPO objective preventing DPO overfitting.
//!
//! All calculators fail closed on NaN/Inf, empty slices, mismatched lengths, or
//! invalid hyperparameters.

use crate::error::{AprenderError, Result};

fn format_err(msg: impl Into<String>) -> AprenderError {
    AprenderError::FormatError {
        message: msg.into(),
    }
}

fn ensure_finite(value: f64, name: &str) -> Result<f64> {
    if !value.is_finite() {
        return Err(format_err(format!("{name} must be finite, got {value}")));
    }
    Ok(value)
}

fn ensure_positive_finite(value: f64, name: &str) -> Result<f64> {
    if !value.is_finite() || value <= 0.0 {
        return Err(format_err(format!(
            "{name} must be positive finite, got {value}"
        )));
    }
    Ok(value)
}

fn ensure_non_negative_finite(value: f64, name: &str) -> Result<f64> {
    if !value.is_finite() || value < 0.0 {
        return Err(format_err(format!(
            "{name} must be non-negative finite, got {value}"
        )));
    }
    Ok(value)
}

/// Overflow-free scalar sigmoid `1 / (1 + exp(-x))`.
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

/// Numerically stable `log(sigmoid(x)) = -log(1 + exp(-x))`.
fn log_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        -((-x).exp().ln_1p())
    } else {
        x - x.exp().ln_1p()
    }
}

/// Numerically stable `log(1 - exp(x))` for strictly negative `x < 0`.
///
/// Uses Mächler (2012) split at `-ln(2)` to avoid catastrophic cancellation
/// near `x = 0` and underflow for large negative `x`.
fn log1mexp(x: f64) -> f64 {
    if x < -std::f64::consts::LN_2 {
        (-x.exp()).ln_1p()
    } else {
        (-x.exp_m1()).ln()
    }
}

fn mean_finite_slice(values: &[f64], name: &str) -> Result<f64> {
    if values.is_empty() {
        return Err(format_err(format!("{name} must be non-empty")));
    }
    let mut sum = 0.0;
    for &v in values {
        ensure_finite(v, name)?;
        sum += v;
    }
    let mean = sum / values.len() as f64;
    ensure_finite(mean, name)
}

// ============================================================================
// SimPO (Meng et al., 2024)
// ============================================================================

/// Configuration for Simple Preference Optimization (SimPO).
///
/// Reference: Meng et al. (2024), "SimPO: Simple Preference Optimization with a
/// Reference-Free Reward".
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimPoConfig {
    /// Reward scaling temperature `beta > 0`.
    pub beta: f64,
    /// Target reward margin `gamma >= 0` (`gamma = beta * gamma_ratio`).
    pub gamma: f64,
    /// Label smoothing factor in `[0.0, 1.0)`.
    pub label_smoothing: f64,
}

impl Default for SimPoConfig {
    fn default() -> Self {
        Self {
            beta: 2.0,
            gamma: 0.5,
            label_smoothing: 0.0,
        }
    }
}

impl SimPoConfig {
    /// Validate hyperparameters, failing closed on invalid values.
    pub fn validate(&self) -> Result<()> {
        ensure_positive_finite(self.beta, "beta")?;
        ensure_non_negative_finite(self.gamma, "gamma")?;
        if !self.label_smoothing.is_finite()
            || self.label_smoothing < 0.0
            || self.label_smoothing >= 1.0
        {
            return Err(format_err(format!(
                "label_smoothing must be in [0.0, 1.0), got {}",
                self.label_smoothing
            )));
        }
        Ok(())
    }
}

/// Simple Preference Optimization (SimPO) loss calculator.
///
/// Computes the reference-free, length-normalized margin loss:
/// `L_SimPO = -log sigmoid(beta * (mean_logp_w - mean_logp_l) - gamma)`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimPoLoss {
    config: SimPoConfig,
}

impl SimPoLoss {
    /// Construct a validated [`SimPoLoss`].
    pub fn new(config: SimPoConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Return the underlying configuration.
    #[must_use]
    pub fn config(&self) -> &SimPoConfig {
        &self.config
    }

    /// Compute the length-normalized SimPO reward `r(x, y) = beta * mean_logp`.
    pub fn reward(&self, mean_logp: f64) -> Result<f64> {
        ensure_finite(mean_logp, "mean_logp")?;
        ensure_finite(self.config.beta * mean_logp, "simpo reward")
    }

    /// Compute the length-normalized SimPO reward from per-token log-probabilities.
    pub fn reward_from_tokens(&self, token_logps: &[f64]) -> Result<f64> {
        let mean_lp = mean_finite_slice(token_logps, "token_logps")?;
        self.reward(mean_lp)
    }

    /// Compute SimPO loss from average log-probabilities of chosen and rejected responses.
    pub fn compute(&self, mean_logp_w: f64, mean_logp_l: f64) -> Result<f64> {
        ensure_finite(mean_logp_w, "mean_logp_w")?;
        ensure_finite(mean_logp_l, "mean_logp_l")?;
        let margin = self.config.beta * (mean_logp_w - mean_logp_l) - self.config.gamma;
        ensure_finite(margin, "simpo margin")?;
        let eps = self.config.label_smoothing;
        let loss = if eps > 0.0 {
            -(1.0 - eps) * log_sigmoid(margin) - eps * log_sigmoid(-margin)
        } else {
            -log_sigmoid(margin)
        };
        ensure_finite(loss, "simpo loss")
    }

    /// Compute SimPO loss from per-token log-probabilities of chosen and rejected responses.
    pub fn compute_from_tokens(
        &self,
        chosen_token_logps: &[f64],
        rejected_token_logps: &[f64],
    ) -> Result<f64> {
        let mean_w = mean_finite_slice(chosen_token_logps, "chosen_token_logps")?;
        let mean_l = mean_finite_slice(rejected_token_logps, "rejected_token_logps")?;
        self.compute(mean_w, mean_l)
    }

    /// Compute analytical gradients `(dL/d(mean_logp_w), dL/d(mean_logp_l))`.
    pub fn gradient(&self, mean_logp_w: f64, mean_logp_l: f64) -> Result<(f64, f64)> {
        ensure_finite(mean_logp_w, "mean_logp_w")?;
        ensure_finite(mean_logp_l, "mean_logp_l")?;
        let margin = self.config.beta * (mean_logp_w - mean_logp_l) - self.config.gamma;
        ensure_finite(margin, "simpo margin")?;
        let eps = self.config.label_smoothing;
        let dl_dmargin = if eps > 0.0 {
            sigmoid(margin) - (1.0 - eps)
        } else {
            -sigmoid(-margin)
        };
        let grad_w = self.config.beta * dl_dmargin;
        let grad_l = -grad_w;
        ensure_finite(grad_w, "simpo grad_w")?;
        Ok((grad_w, grad_l))
    }
}

// ============================================================================
// ORPO (Hong et al., 2024)
// ============================================================================

/// Configuration for Odds Ratio Preference Optimization (ORPO).
///
/// Reference: Hong et al. (2024), "ORPO: Monolithic Preference Optimization
/// without Reference Model".
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrpoConfig {
    /// Weight `lambda >= 0` on the odds-ratio preference term.
    pub lambda: f64,
}

impl Default for OrpoConfig {
    fn default() -> Self {
        Self { lambda: 0.1 }
    }
}

impl OrpoConfig {
    /// Validate hyperparameters, failing closed on invalid values.
    pub fn validate(&self) -> Result<()> {
        ensure_non_negative_finite(self.lambda, "lambda")?;
        Ok(())
    }
}

/// Odds Ratio Preference Optimization (ORPO) loss calculator.
///
/// Computes:
/// `L_ORPO = -mean_logp_w + lambda * (-log sigmoid(log(odds_w / odds_l)))`
/// where `odds(y) = p(y) / (1 - p(y))` and `p(y) = exp(mean_logp)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrpoLoss {
    config: OrpoConfig,
}

impl OrpoLoss {
    /// Construct a validated [`OrpoLoss`].
    pub fn new(config: OrpoConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Return the underlying configuration.
    #[must_use]
    pub fn config(&self) -> &OrpoConfig {
        &self.config
    }

    /// Validate that an average log-probability is strictly negative and finite.
    fn validate_log_prob(log_p: f64, name: &str) -> Result<f64> {
        if !log_p.is_finite() || log_p >= 0.0 {
            return Err(format_err(format!(
                "{name} must be strictly negative finite (< 0.0) for ORPO, got {log_p}"
            )));
        }
        Ok(log_p)
    }

    /// Compute `log(odds(y)) = log_p - log(1 - exp(log_p))` numerically stably.
    pub fn log_odds(mean_logp: f64) -> Result<f64> {
        Self::validate_log_prob(mean_logp, "mean_logp")?;
        let val = mean_logp - log1mexp(mean_logp);
        ensure_finite(val, "log_odds")
    }

    /// Compute ORPO loss from average log-probabilities `mean_logp_w < 0`, `mean_logp_l < 0`.
    pub fn compute(&self, mean_logp_w: f64, mean_logp_l: f64) -> Result<f64> {
        Self::validate_log_prob(mean_logp_w, "mean_logp_w")?;
        Self::validate_log_prob(mean_logp_l, "mean_logp_l")?;
        let log_or = Self::log_odds(mean_logp_w)? - Self::log_odds(mean_logp_l)?;
        ensure_finite(log_or, "orpo log_or")?;
        let sft_loss = -mean_logp_w;
        let or_loss = -log_sigmoid(log_or);
        let total = sft_loss + self.config.lambda * or_loss;
        ensure_finite(total, "orpo loss")
    }

    /// Compute analytical gradients `(dL/d(mean_logp_w), dL/d(mean_logp_l))`.
    pub fn gradient(&self, mean_logp_w: f64, mean_logp_l: f64) -> Result<(f64, f64)> {
        Self::validate_log_prob(mean_logp_w, "mean_logp_w")?;
        Self::validate_log_prob(mean_logp_l, "mean_logp_l")?;
        if self.config.lambda == 0.0 {
            return Ok((-1.0, 0.0));
        }
        let log_or = Self::log_odds(mean_logp_w)? - Self::log_odds(mean_logp_l)?;
        ensure_finite(log_or, "orpo log_or")?;
        // Compute sigmoid(-log_or) / (1 - exp(lp)) in log space to avoid 0.0 * inf = NaN
        // on subnormal negative log-probabilities near 0.
        let log_s_neg = log_sigmoid(-log_or);
        let term_w = (log_s_neg - log1mexp(mean_logp_w)).exp();
        let term_l = (log_s_neg - log1mexp(mean_logp_l)).exp();
        let grad_w = -1.0 - self.config.lambda * term_w;
        let grad_l = self.config.lambda * term_l;
        ensure_finite(grad_w, "orpo grad_w")?;
        ensure_finite(grad_l, "orpo grad_l")?;
        Ok((grad_w, grad_l))
    }
}

// ============================================================================
// KTO (Ethayarajh et al., 2024)
// ============================================================================

/// Configuration for Kahneman-Tversky Optimization (KTO).
///
/// Reference: Ethayarajh et al. (2024), "KTO: Model Alignment as Prospect
/// Theoretic Optimization".
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KtoConfig {
    /// Inverse temperature `beta > 0`.
    pub beta: f64,
    /// Loss weight for desirable examples `lambda_d > 0`.
    pub lambda_d: f64,
    /// Loss weight for undesirable examples `lambda_u > 0`.
    pub lambda_u: f64,
}

impl Default for KtoConfig {
    fn default() -> Self {
        Self {
            beta: 0.1,
            lambda_d: 1.0,
            lambda_u: 1.0,
        }
    }
}

impl KtoConfig {
    /// Validate hyperparameters, failing closed on invalid values.
    pub fn validate(&self) -> Result<()> {
        ensure_positive_finite(self.beta, "beta")?;
        ensure_positive_finite(self.lambda_d, "lambda_d")?;
        ensure_positive_finite(self.lambda_u, "lambda_u")?;
        Ok(())
    }
}

/// An unpaired training example for KTO.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KtoExample {
    /// Sequence log-probability under the current policy.
    pub policy_logp: f64,
    /// Sequence log-probability under the reference policy.
    pub ref_logp: f64,
    /// `true` for desirable (`y_d`), `false` for undesirable (`y_u`).
    pub desirable: bool,
}

/// Kahneman-Tversky Optimization (KTO) loss calculator.
///
/// Computes unpaired prospect-theory value losses relative to the detached KL
/// reference point `z0 = max(0, mean(log_pi - log_ref))`:
/// - Desirable: `v_d = lambda_d * (1 - sigmoid(beta * (r_d - z0)))`
/// - Undesirable: `v_u = lambda_u * (1 - sigmoid(beta * (z0 - r_u)))`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KtoLoss {
    config: KtoConfig,
}

impl KtoLoss {
    /// Construct a validated [`KtoLoss`].
    pub fn new(config: KtoConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Return the underlying configuration.
    #[must_use]
    pub fn config(&self) -> &KtoConfig {
        &self.config
    }

    /// Estimate the batch KL reference point `z0 = max(0, mean(policy_logps - ref_logps))`.
    pub fn estimate_z0(&self, policy_logps: &[f64], ref_logps: &[f64]) -> Result<f64> {
        if policy_logps.is_empty() || policy_logps.len() != ref_logps.len() {
            return Err(format_err(
                "policy_logps and ref_logps must be non-empty and equal length",
            ));
        }
        let mut kl_sum = 0.0;
        for (&p, &r) in policy_logps.iter().zip(ref_logps) {
            ensure_finite(p, "policy_logp")?;
            ensure_finite(r, "ref_logp")?;
            kl_sum += p - r;
        }
        let mean_kl = kl_sum / policy_logps.len() as f64;
        ensure_finite(mean_kl, "kto mean_kl")?;
        Ok(mean_kl.max(0.0))
    }

    /// Estimate `z0` directly from a batch of [`KtoExample`]s.
    pub fn estimate_z0_from_examples(&self, examples: &[KtoExample]) -> Result<f64> {
        if examples.is_empty() {
            return Err(format_err("examples must be non-empty"));
        }
        let mut kl_sum = 0.0;
        for ex in examples {
            ensure_finite(ex.policy_logp, "policy_logp")?;
            ensure_finite(ex.ref_logp, "ref_logp")?;
            kl_sum += ex.policy_logp - ex.ref_logp;
        }
        let mean_kl = kl_sum / examples.len() as f64;
        ensure_finite(mean_kl, "kto mean_kl")?;
        Ok(mean_kl.max(0.0))
    }

    /// Compute KTO loss for a single example given a detached KL reference point `z0 >= 0`.
    pub fn compute_example(&self, example: &KtoExample, z0: f64) -> Result<f64> {
        ensure_finite(example.policy_logp, "policy_logp")?;
        ensure_finite(example.ref_logp, "ref_logp")?;
        ensure_non_negative_finite(z0, "z0")?;
        let r = example.policy_logp - example.ref_logp;
        let (weight, arg) = if example.desirable {
            (self.config.lambda_d, self.config.beta * (r - z0))
        } else {
            (self.config.lambda_u, self.config.beta * (z0 - r))
        };
        ensure_finite(arg, "kto arg")?;
        // 1 - sigmoid(arg) == sigmoid(-arg) avoids cancellation for large positive arg
        let loss = weight * sigmoid(-arg);
        ensure_finite(loss, "kto loss")
    }

    /// Compute analytical gradient `dL / d(policy_logp)` for a single example (detached `z0`).
    pub fn gradient_example(&self, example: &KtoExample, z0: f64) -> Result<f64> {
        ensure_finite(example.policy_logp, "policy_logp")?;
        ensure_finite(example.ref_logp, "ref_logp")?;
        ensure_non_negative_finite(z0, "z0")?;
        let r = example.policy_logp - example.ref_logp;
        let (weight, sign, arg) = if example.desirable {
            (self.config.lambda_d, -1.0, self.config.beta * (r - z0))
        } else {
            (self.config.lambda_u, 1.0, self.config.beta * (z0 - r))
        };
        ensure_finite(arg, "kto arg")?;
        let s_pos = sigmoid(arg);
        let s_neg = sigmoid(-arg);
        let grad = sign * weight * self.config.beta * s_pos * s_neg;
        ensure_finite(grad, "kto grad")
    }

    /// Compute mean KTO loss and per-example gradients over a batch using the batch `z0` estimator.
    ///
    /// Returns `(mean_loss, z0, grads)` where `grads[i] = (1/N) * d(loss_i)/d(policy_logp_i)`.
    pub fn compute_batch(&self, examples: &[KtoExample]) -> Result<(f64, f64, Vec<f64>)> {
        let z0 = self.estimate_z0_from_examples(examples)?;
        let n = examples.len() as f64;
        let mut total_loss = 0.0;
        let mut grads = Vec::with_capacity(examples.len());
        for ex in examples {
            total_loss += self.compute_example(ex, z0)?;
            grads.push(self.gradient_example(ex, z0)? / n);
        }
        let mean_loss = total_loss / n;
        ensure_finite(mean_loss, "kto batch loss")?;
        Ok((mean_loss, z0, grads))
    }
}

// ============================================================================
// IPO (Azar et al., 2023)
// ============================================================================

/// Configuration for Identity Preference Optimization (IPO).
///
/// Reference: Azar et al. (2023), "A General Theoretical Paradigm to Understand
/// Learning from Human Preferences".
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IpoConfig {
    /// Regularization strength `beta > 0`. Target margin is `1 / (2 * beta)`.
    pub beta: f64,
}

impl Default for IpoConfig {
    fn default() -> Self {
        Self { beta: 0.1 }
    }
}

impl IpoConfig {
    /// Validate hyperparameters, failing closed on invalid values.
    pub fn validate(&self) -> Result<()> {
        ensure_positive_finite(self.beta, "beta")?;
        ensure_finite(0.5 / self.beta, "ipo target_margin (0.5 / beta)")?;
        Ok(())
    }
}

/// Identity Preference Optimization (IPO) loss calculator.
///
/// Computes the squared PsiPO loss:
/// `L_IPO = (delta - 1 / (2 * beta))^2`
/// where `delta = (logp_w - ref_w) - (logp_l - ref_l)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IpoLoss {
    config: IpoConfig,
}

impl IpoLoss {
    /// Construct a validated [`IpoLoss`].
    pub fn new(config: IpoConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Return the underlying configuration.
    #[must_use]
    pub fn config(&self) -> &IpoConfig {
        &self.config
    }

    /// Compute the target margin `1 / (2 * beta)`.
    #[must_use]
    pub fn target_margin(&self) -> f64 {
        0.5 / self.config.beta
    }

    /// Compute IPO loss for a single preference pair.
    pub fn compute(&self, logp_w: f64, logp_l: f64, ref_w: f64, ref_l: f64) -> Result<f64> {
        ensure_finite(logp_w, "logp_w")?;
        ensure_finite(logp_l, "logp_l")?;
        ensure_finite(ref_w, "ref_w")?;
        ensure_finite(ref_l, "ref_l")?;
        let delta = (logp_w - ref_w) - (logp_l - ref_l);
        let residual = delta - self.target_margin();
        let loss = residual * residual;
        ensure_finite(loss, "ipo loss")
    }

    /// Compute analytical gradients `(dL/d(logp_w), dL/d(logp_l))`.
    pub fn gradient(&self, logp_w: f64, logp_l: f64, ref_w: f64, ref_l: f64) -> Result<(f64, f64)> {
        ensure_finite(logp_w, "logp_w")?;
        ensure_finite(logp_l, "logp_l")?;
        ensure_finite(ref_w, "ref_w")?;
        ensure_finite(ref_l, "ref_l")?;
        let delta = (logp_w - ref_w) - (logp_l - ref_l);
        let residual = delta - self.target_margin();
        let grad_w = 2.0 * residual;
        let grad_l = -grad_w;
        ensure_finite(grad_w, "ipo grad_w")?;
        Ok((grad_w, grad_l))
    }
}

#[cfg(test)]
#[path = "preference_tests.rs"]
mod tests;
