//! Paired non-inferiority quality testing and speculative throughput decomposition.
//!
//! Grounded in Miller (2024), *Adding Error Bars to Evals* (arXiv:2411.00640),
//! and inspired by `scientist42-lab/rooflab` (MIT License).

use serde::{Deserialize, Serialize};

/// Two-sided 95% normal critical value `Phi^{-1}(0.975)`.
pub const Z_95: f64 = 1.959_963_984_540_054;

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
    /// Total number of paired prompts `n = both_pass + a_only + b_only + both_fail`.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.both_pass + self.a_only + self.b_only + self.both_fail
    }

    /// Miller (2024) discordant-pair standard error:
    /// `se = sqrt((b + c) - (b - c)^2 / n) / n` where `b = b_only`, `c = a_only`.
    pub fn discordant_se(&self) -> Result<f64, String> {
        let n = self.total();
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
        let n = self.total();
        let se = self.discordant_se()?;
        let delta = (self.b_only as f64 - self.a_only as f64) / n as f64;
        let delta_pp = 100.0 * delta;
        let se_pp = 100.0 * se;
        let ci95_low_pp = delta_pp - Z_95 * se_pp;
        let ci95_high_pp = delta_pp + Z_95 * se_pp;

        let verdict = if ci95_low_pp >= -margin_pp {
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

impl SpeculativeDecomp {
    /// Constructs a validated decomposition, refusing non-positive `t_step_ms` or `tau_accepted`.
    pub fn new(tau_accepted: f64, t_step_ms: f64) -> Result<Self, String> {
        if !tau_accepted.is_finite() || tau_accepted <= 0.0 {
            return Err(format!(
                "tau_accepted must be finite and > 0, got {tau_accepted}"
            ));
        }
        if !t_step_ms.is_finite() || t_step_ms <= 0.0 {
            return Err(format!("t_step_ms must be finite and > 0, got {t_step_ms}"));
        }
        Ok(Self {
            tau_accepted,
            t_step_ms,
            tps: 1000.0 * tau_accepted / t_step_ms,
        })
    }

    /// Attributes speedup of `candidate` over `self` between acceptance length `tau`
    /// and hardware step latency `t_step_ms`.
    pub fn attribute_speedup(&self, candidate: &Self) -> Result<SpeculativeAttribution, String> {
        if self.tps <= 0.0 || candidate.tps <= 0.0 {
            return Err("SpeculativeDecomp requires positive tps".to_string());
        }
        let tau_factor = candidate.tau_accepted / self.tau_accepted;
        let step_latency_factor = self.t_step_ms / candidate.t_step_ms;
        let total_speedup = candidate.tps / self.tps;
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
mod tests {
    use super::*;

    #[test]
    fn miller_se_matches_closed_form() {
        let p = PairedOutcomes {
            both_pass: 350,
            a_only: 3,
            b_only: 5,
            both_fail: 42,
        };
        let n = 400.0_f64;
        let b = 5.0_f64;
        let c = 3.0_f64;
        let expected_se = ((b + c) - (b - c).powi(2) / n).sqrt() / n;
        let actual_se = p.discordant_se().expect("valid n=400");
        assert!((actual_se - expected_se).abs() <= 1e-12);

        let rep = p.evaluate(1.0).expect("valid margin");
        assert_eq!(rep.n, 400);
        assert_eq!(rep.verdict, NonInferiorityVerdict::NonInferior);
        assert!(rep.ci95_low_pp >= -1.0);
    }

    #[test]
    fn paired_outcomes_detects_inferior_and_inconclusive() {
        let inferior = PairedOutcomes {
            both_pass: 300,
            a_only: 30,
            b_only: 2,
            both_fail: 68,
        };
        assert_eq!(
            inferior.evaluate(1.0).expect("valid").verdict,
            NonInferiorityVerdict::Inferior
        );

        let inconclusive = PairedOutcomes {
            both_pass: 70,
            a_only: 6,
            b_only: 5,
            both_fail: 19,
        };
        assert_eq!(
            inconclusive.evaluate(1.0).expect("valid").verdict,
            NonInferiorityVerdict::Inconclusive
        );
    }

    #[test]
    fn speculative_identity_and_nonpositive_step_error() {
        let base = SpeculativeDecomp::new(3.2, 16.0).expect("valid base");
        assert!((base.tps - 200.0).abs() <= 1e-12);

        let cand = SpeculativeDecomp::new(4.0, 10.0).expect("valid cand");
        assert!((cand.tps - 400.0).abs() <= 1e-12);

        let attr = base.attribute_speedup(&cand).expect("valid attribution");
        assert!((attr.total_speedup - 2.0).abs() <= 1e-12);
        assert!((attr.tau_factor * attr.step_latency_factor - attr.total_speedup).abs() <= 1e-12);
        assert!((attr.tau_share_pct + attr.step_latency_share_pct - 100.0).abs() <= 1e-12);

        assert!(SpeculativeDecomp::new(3.2, 0.0).is_err());
        assert!(SpeculativeDecomp::new(3.2, -1.5).is_err());
        assert!(SpeculativeDecomp::new(0.0, 10.0).is_err());
    }
}
