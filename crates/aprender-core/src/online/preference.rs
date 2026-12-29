//! Preference Alignment Objectives (SimPO, ORPO, KTO, IPO)
//!
//! Direct preference alignment losses and analytical gradients without
//! reward-model training. All calculators fail closed on invalid inputs.

use crate::error::{AprenderError, Result};

fn format_err(msg: impl Into<String>) -> AprenderError {
    AprenderError::FormatError {
        message: msg.into(),
    }
}

fn ensure_finite(value: f64, name: &str) -> Result<f64> {
    value
        .is_finite()
        .then_some(value)
        .ok_or_else(|| format_err(format!("{name} must be finite, got {value}")))
}

fn ensure_positive_finite(value: f64, name: &str) -> Result<f64> {
    (value.is_finite() && value > 0.0)
        .then_some(value)
        .ok_or_else(|| format_err(format!("{name} must be positive finite, got {value}")))
}

fn ensure_non_negative_finite(value: f64, name: &str) -> Result<f64> {
    (value.is_finite() && value >= 0.0)
        .then_some(value)
        .ok_or_else(|| format_err(format!("{name} must be non-negative finite, got {value}")))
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

fn mean_finite_slice(values: &[f64], name: &str) -> Result<f64> {
    if values.is_empty() {
        return Err(format_err(format!("{name} must be non-empty")));
    }
    let mut sum = 0.0;
    for &v in values {
        ensure_finite(v, name)?;
        sum += v;
    }
    ensure_finite(sum / values.len() as f64, name)
}

/// Configuration for Simple Preference Optimization (SimPO, Meng et al. 2024).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimPoConfig {
    /// Reward scaling temperature `beta > 0`.
    pub beta: f64,
    /// Target reward margin `gamma >= 0` (`gamma = beta * gamma_ratio`).
    pub gamma: f64,
    /// Label smoothing factor in `[0.0, 0.5)`.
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
        let ls = self.label_smoothing;
        if !ls.is_finite() || !(0.0..0.5).contains(&ls) {
            return Err(format_err(format!(
                "label_smoothing must be in [0.0, 0.5), got {ls}"
            )));
        }
        Ok(())
    }
}

/// Reference-free, length-normalized SimPO loss calculator:
/// `L_SimPO = -log sigmoid(beta * (mean_logp_w - mean_logp_l) - gamma)`.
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
        self.reward(mean_finite_slice(token_logps, "token_logps")?)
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
            eps * sigmoid(margin) - (1.0 - eps) * sigmoid(-margin)
        } else {
            -sigmoid(-margin)
        };
        let grad_w = self.config.beta * dl_dmargin;
        ensure_finite(grad_w, "simpo grad_w")?;
        Ok((grad_w, -grad_w))
    }
}

#[cfg(test)]
#[path = "preference_tests.rs"]
mod tests;
