//! Paired non-inferiority quality testing and speculative throughput decomposition.
//!
//! Grounded in Miller (2024), *Adding Error Bars to Evals* (arXiv:2411.00640),
//! and inspired by `scientist42-lab/rooflab` (MIT License).

use serde::{Deserialize, Serialize};

/// Two-sided 95% normal critical value `Phi^{-1}(0.975)`.
pub const Z_95: f64 = 1.959_963_984_540_054;

/// Minimum sample size required before zero discordant pairs (`b_only + a_only == 0`)
/// can establish `NonInferior` under the asymptotic Wald SE.
pub const MIN_ZERO_DISCORDANT_N: u64 = 30;

/// 2x2 paired prompt outcomes comparing baseline A vs candidate B.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedOutcomes {
    pub both_pass: u64,
    pub a_only: u64,
    pub b_only: u64,
    pub both_fail: u64,
}

/// Decision for a pre-specified non-inferiority margin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NonInferiorityVerdict {
    NonInferior,
    Inferior,
    Inconclusive,
}

/// Full paired non-inferiority report in percentage points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonInferiorityReport {
    pub n: u64,
    pub delta_pp: f64,
    pub se_pp: f64,
    pub ci95_low_pp: f64,
    pub ci95_high_pp: f64,
    pub margin_pp: f64,
    pub verdict: NonInferiorityVerdict,
}

impl PairedOutcomes {
    /// Checked total `n = both_pass + a_only + b_only + both_fail`, refusing `u64` overflow.
    pub fn checked_total(&self) -> Result<u64, String> {
        self.both_pass
            .checked_add(self.a_only)
            .and_then(|s| s.checked_add(self.b_only))
            .and_then(|s| s.checked_add(self.both_fail))
            .ok_or_else(|| "PairedOutcomes total overflowed u64".to_string())
    }

    /// Saturating total number of paired prompts for display convenience.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.both_pass
            .saturating_add(self.a_only)
            .saturating_add(self.b_only)
            .saturating_add(self.both_fail)
    }

    /// Miller (2024) discordant-pair standard error:
    /// `se = sqrt((b + c) - (b - c)^2 / n) / n` where `b = b_only`, `c = a_only`.
    pub fn discordant_se(&self) -> Result<f64, String> {
        let n = self.checked_total()?;
        if n == 0 {
            return Err("PairedOutcomes requires total n > 0".to_string());
        }
        let b = self.b_only as f64;
        let c = self.a_only as f64;
        let nf = n as f64;
        let var_num = ((b + c) - (b - c).powi(2) / nf).max(0.0);
        Ok(var_num.sqrt() / nf)
    }

    /// Evaluates candidate B against baseline A at non-inferiority margin `margin_pp > 0`.
    pub fn evaluate(&self, margin_pp: f64) -> Result<NonInferiorityReport, String> {
        if !margin_pp.is_finite() || margin_pp <= 0.0 {
            return Err(format!("margin_pp must be finite and > 0, got {margin_pp}"));
        }
        let n = self.checked_total()?;
        let se = self.discordant_se()?;
        let delta_pp = 100.0 * (self.b_only as f64 - self.a_only as f64) / n as f64;
        let se_pp = 100.0 * se;
        let ci95_low_pp = delta_pp - Z_95 * se_pp;
        let ci95_high_pp = delta_pp + Z_95 * se_pp;

        let verdict = if self.b_only == 0 && self.a_only == 0 && n < MIN_ZERO_DISCORDANT_N {
            NonInferiorityVerdict::Inconclusive
        } else if ci95_low_pp >= -margin_pp {
            NonInferiorityVerdict::NonInferior
        } else if ci95_high_pp < -margin_pp {
            NonInferiorityVerdict::Inferior
        } else {
            NonInferiorityVerdict::Inconclusive
        };

        Ok(NonInferiorityReport {
            n,
            delta_pp,
            se_pp,
            ci95_low_pp,
            ci95_high_pp,
            margin_pp,
            verdict,
        })
    }
}

/// Speculative decoding throughput decomposition `tps = 1000.0 * tau / t_step_ms`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeDecomp {
    pub tau_accepted: f64,
    pub t_step_ms: f64,
    pub tps: f64,
}

/// Multiplicative and log-additive speedup attribution between two speculative runs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeAttribution {
    pub total_speedup: f64,
    pub tau_factor: f64,
    pub step_latency_factor: f64,
    pub tau_share_pct: f64,
    pub step_latency_share_pct: f64,
}

fn check_pos(name: &str, v: f64) -> Result<f64, String> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(format!("{name} must be finite and > 0, got {v}"))
    }
}

impl SpeculativeDecomp {
    /// Validates all public fields are finite and strictly positive.
    pub fn validate(&self) -> Result<(), String> {
        check_pos("tau_accepted", self.tau_accepted)?;
        check_pos("t_step_ms", self.t_step_ms)?;
        check_pos("tps", self.tps)?;
        Ok(())
    }

    /// Constructs a validated decomposition, refusing non-positive or overflowing values.
    pub fn new(tau_accepted: f64, t_step_ms: f64) -> Result<Self, String> {
        let tau = check_pos("tau_accepted", tau_accepted)?;
        let step = check_pos("t_step_ms", t_step_ms)?;
        let tps = check_pos("tps", 1000.0 * tau / step)?;
        Ok(Self {
            tau_accepted: tau,
            t_step_ms: step,
            tps,
        })
    }

    /// Attributes speedup of `candidate` over `self` between acceptance length `tau`
    /// and hardware step latency `t_step_ms`.
    pub fn attribute_speedup(&self, candidate: &Self) -> Result<SpeculativeAttribution, String> {
        self.validate()?;
        candidate.validate()?;
        let tau_factor = check_pos("tau_factor", candidate.tau_accepted / self.tau_accepted)?;
        let step_latency_factor =
            check_pos("step_latency_factor", self.t_step_ms / candidate.t_step_ms)?;
        let total_speedup = check_pos("total_speedup", candidate.tps / self.tps)?;
        let log_total = total_speedup.ln();
        let (tau_share_pct, step_latency_share_pct) = if log_total.abs() <= 1e-12 {
            (0.0, 0.0)
        } else {
            (
                100.0 * tau_factor.ln() / log_total,
                100.0 * step_latency_factor.ln() / log_total,
            )
        };
        Ok(SpeculativeAttribution {
            total_speedup,
            tau_factor,
            step_latency_factor,
            tau_share_pct,
            step_latency_share_pct,
        })
    }
}

#[cfg(test)]
#[path = "non_inferiority_tests.rs"]
mod tests;
