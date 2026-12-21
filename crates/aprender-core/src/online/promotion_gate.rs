//! Fable52 ABBA anti-sandbag & strict monotonic promotion gate.
use crate::error::{AprenderError, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbbaRound {
    pub a1: f64,
    pub b1: f64,
    pub b2: f64,
    pub a2: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromotionConfig {
    pub min_rounds_per_session: usize,
    pub min_sessions: usize,
    pub min_median_gain: f64,
}

impl Default for PromotionConfig {
    fn default() -> Self {
        Self {
            min_rounds_per_session: 3,
            min_sessions: 2,
            min_median_gain: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PromotionVerdict {
    Promote { median_gain: f64 },
    RejectedZeroGain,
    RejectedBelowThreshold { worst_session_median: f64 },
}

fn err(msg: &str) -> AprenderError {
    AprenderError::InvalidHyperparameter {
        param: "promotion_gate".into(),
        value: "invalid".into(),
        constraint: msg.into(),
    }
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        vals[mid - 1] * 0.5 + vals[mid] * 0.5
    }
}

fn round_delta(r: &AbbaRound) -> Result<f64> {
    let ok = [r.a1, r.b1, r.b2, r.a2].iter().all(|v| v.is_finite());
    let d = ((r.b1 - r.a1) + (r.b2 - r.a2)) * 0.5;
    (ok && d.is_finite())
        .then_some(d)
        .ok_or_else(|| err("finite ABBA round delta"))
}

/// Evaluate cross-session paired ABBA rounds under a strict monotonic promotion ratchet.
pub fn evaluate_abba_promotion(
    sessions: &[&[AbbaRound]],
    cfg: &PromotionConfig,
) -> Result<PromotionVerdict> {
    let cfg_ok = cfg.min_rounds_per_session > 0
        && cfg.min_sessions > 0
        && cfg.min_median_gain.is_finite()
        && cfg.min_median_gain >= 0.0;
    if !cfg_ok {
        return Err(err(
            "min_rounds>=1, min_sessions>=1, finite min_median_gain>=0",
        ));
    }
    let shape_ok = sessions.len() >= cfg.min_sessions
        && sessions[0].len() >= cfg.min_rounds_per_session
        && sessions.iter().all(|s| s.len() == sessions[0].len());
    if !shape_ok {
        return Err(err("sessions>=min_sessions with equal rounds>=min_rounds"));
    }
    let mut medians: Vec<f64> = sessions
        .iter()
        .map(|s| {
            Ok(median(
                &mut s.iter().map(round_delta).collect::<Result<Vec<_>>>()?,
            ))
        })
        .collect::<Result<_>>()?;
    let worst = medians.iter().copied().fold(f64::INFINITY, f64::min);
    if worst == 0.0 {
        Ok(PromotionVerdict::RejectedZeroGain)
    } else if worst < 0.0 || worst < cfg.min_median_gain {
        Ok(PromotionVerdict::RejectedBelowThreshold {
            worst_session_median: worst,
        })
    } else {
        Ok(PromotionVerdict::Promote {
            median_gain: median(&mut medians),
        })
    }
}

/// Enforce the ABBA promotion gate, returning the promoted median gain or an error on rejection.
pub fn require_abba_promotion(sessions: &[&[AbbaRound]], cfg: &PromotionConfig) -> Result<f64> {
    match evaluate_abba_promotion(sessions, cfg)? {
        PromotionVerdict::Promote { median_gain } => Ok(median_gain),
        verdict => Err(err(&format!("promotion blocked: {verdict:?}"))),
    }
}

#[cfg(test)]
#[path = "promotion_gate_tests.rs"]
mod tests;
