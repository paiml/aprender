//! CRUX Magnitude M-1 (#8150): interleaved A/B resolution verdict engine.
//!
//! Implements the exact Magnitude measurement admission rule:
//! - Even rounds run `base` first; odd rounds run `candidate` first.
//! - Each side's summary is the median over rounds; noise is
//!   `max(widest_reported_interval, 0.5 * spread)`.
//! - A delta counts only when `|candidate.median - base.median| > base.noise + candidate.noise`;
//!   otherwise the verdict is `BelowResolution`.
//! - Identical `base` and `candidate` refs are refused before any build or run.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Resolution verdict for an interleaved A/B measurement pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AbVerdict {
    Better,
    Worse,
    BelowResolution,
}

impl AbVerdict {
    /// Process exit code: non-zero (`1`) on regression (`Worse`), `0` otherwise.
    #[must_use]
    pub const fn exit_code(self) -> i32 {
        match self {
            Self::Worse => 1,
            Self::Better | Self::BelowResolution => 0,
        }
    }
}

/// One round's measurement and its reported uncertainty half-width (`>= 0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AbSample {
    pub value: f64,
    pub half_ci: f64,
}

/// Aggregated statistics for one side (`base` or `candidate`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AbSideStats {
    pub median: f64,
    pub spread: f64,
    pub noise: f64,
    pub rounds: usize,
}

/// Full structured A/B comparison result for one measure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbComparison {
    pub measure: String,
    pub base_ref: String,
    pub candidate_ref: String,
    pub higher_is_better: bool,
    pub base: AbSideStats,
    pub candidate: AbSideStats,
    pub delta: f64,
    pub combined_noise: f64,
    pub verdict: AbVerdict,
}

/// Refusal reasons for invalid A/B inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AbError {
    EmptyRef(&'static str),
    SameRef(String),
    EmptySamples(&'static str),
    NonFiniteSample(&'static str),
    InvalidHalfCi(&'static str),
}

impl fmt::Display for AbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRef(side) => write!(f, "{side} ref must not be empty"),
            Self::SameRef(r) => write!(f, "base and candidate refs are identical: {r}"),
            Self::EmptySamples(side) => write!(f, "{side} side has zero samples"),
            Self::NonFiniteSample(side) => {
                write!(f, "{side} side contains non-finite sample value")
            }
            Self::InvalidHalfCi(side) => {
                write!(f, "{side} side contains negative or non-finite half_ci")
            }
        }
    }
}

impl std::error::Error for AbError {}

/// Validate that `base_ref` and `candidate_ref` are non-empty and distinct.
pub fn validate_distinct_refs(base_ref: &str, candidate_ref: &str) -> Result<(), AbError> {
    let b = base_ref.trim();
    let c = candidate_ref.trim();
    if b.is_empty() {
        return Err(AbError::EmptyRef("base"));
    }
    if c.is_empty() {
        return Err(AbError::EmptyRef("candidate"));
    }
    if b == c {
        return Err(AbError::SameRef(b.to_string()));
    }
    Ok(())
}

/// Return the interleaved execution order for `rounds` rounds:
/// `(round_index, base_first)` where even rounds run `base` first and odd rounds run `candidate` first.
#[must_use]
pub fn interleaved_round_order(rounds: usize) -> Vec<(usize, bool)> {
    (0..rounds).map(|r| (r, r % 2 == 0)).collect()
}

/// Compute median, spread, and Magnitude noise (`max(widest_half_ci, 0.5 * spread)`).
pub fn summarize_side(side: &'static str, samples: &[AbSample]) -> Result<AbSideStats, AbError> {
    if samples.is_empty() {
        return Err(AbError::EmptySamples(side));
    }
    let mut values = Vec::with_capacity(samples.len());
    let mut widest_ci = 0.0_f64;
    for s in samples {
        if !s.value.is_finite() {
            return Err(AbError::NonFiniteSample(side));
        }
        if !s.half_ci.is_finite() || s.half_ci < 0.0 {
            return Err(AbError::InvalidHalfCi(side));
        }
        values.push(s.value);
        if s.half_ci > widest_ci {
            widest_ci = s.half_ci;
        }
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let median = if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    };
    let spread = values[n - 1] - values[0];
    let noise = widest_ci.max(0.5 * spread);
    Ok(AbSideStats {
        median,
        spread,
        noise,
        rounds: n,
    })
}

/// Evaluate an interleaved A/B comparison and assign a resolution verdict.
pub fn evaluate_ab(
    measure: impl Into<String>,
    base_ref: &str,
    candidate_ref: &str,
    base_samples: &[AbSample],
    candidate_samples: &[AbSample],
    higher_is_better: bool,
) -> Result<AbComparison, AbError> {
    validate_distinct_refs(base_ref, candidate_ref)?;
    let base = summarize_side("base", base_samples)?;
    let candidate = summarize_side("candidate", candidate_samples)?;
    let delta = candidate.median - base.median;
    let combined_noise = base.noise + candidate.noise;
    let verdict = if delta.abs() <= combined_noise {
        AbVerdict::BelowResolution
    } else if (higher_is_better && delta > 0.0) || (!higher_is_better && delta < 0.0) {
        AbVerdict::Better
    } else {
        AbVerdict::Worse
    };
    Ok(AbComparison {
        measure: measure.into(),
        base_ref: base_ref.trim().to_string(),
        candidate_ref: candidate_ref.trim().to_string(),
        higher_is_better,
        base,
        candidate,
        delta,
        combined_noise,
        verdict,
    })
}

#[cfg(test)]
#[path = "ab_verdict_tests.rs"]
mod tests;
