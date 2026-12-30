//! PVHF-001 H6: Safetensors <-> `.apr` parity gate (#10101).
//!
//! Enforces fail-closed logit and greedy top-1 agreement between a reference
//! Safetensors checkpoint and its converted `.apr` artifact:
//! - Max absolute logit delta `<= 1e-3`
//! - Top-1 agreement `>= 99.5%` for quantized artifacts, `100%` for greedy bf16/fp16
//! - Zero non-finite (`NaN`/`Inf`) logits and non-empty sample set (anti-vacuity)

use serde::{Deserialize, Serialize};

/// Maximum permitted absolute logit delta between safetensors and `.apr`.
pub const MAX_LOGIT_DELTA: f32 = 1e-3;
/// Minimum required top-1 agreement ratio for quantized models (99.5%).
pub const MIN_TOP1_QUANTIZED: f64 = 0.995;
/// Required top-1 agreement ratio for greedy bf16/fp16 models (100%).
pub const MIN_TOP1_GREEDY_FP: f64 = 1.0;

/// Precision regime governing the top-1 agreement bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ParityPrecision {
    /// Greedy BF16 requires 100% top-1 agreement.
    Bf16,
    /// Greedy FP16 requires 100% top-1 agreement.
    Fp16,
    /// Quantized checkpoints require >= 99.5% top-1 agreement.
    Quantized,
}

impl ParityPrecision {
    /// Minimum top-1 agreement fraction required for this precision class.
    #[must_use]
    pub const fn min_top1_agreement(self) -> f64 {
        match self {
            Self::Bf16 | Self::Fp16 => MIN_TOP1_GREEDY_FP,
            Self::Quantized => MIN_TOP1_QUANTIZED,
        }
    }
}

/// One prompt's logit comparison between reference Safetensors and `.apr`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParitySample {
    /// Stable prompt identifier.
    pub prompt_id: String,
    /// Reference (Safetensors) logits.
    pub ref_logits: Vec<f32>,
    /// Candidate (`.apr`) logits.
    pub apr_logits: Vec<f32>,
}

/// Structured fail-closed verdict of `apr verify-parity`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParityVerdict {
    /// True iff all parity gates passed.
    pub passed: bool,
    /// Precision class judged.
    pub precision: ParityPrecision,
    /// Number of prompt samples evaluated.
    pub samples_checked: usize,
    /// Worst absolute logit difference across all finite elements.
    pub max_logit_delta: f32,
    /// Fraction of prompts with identical argmax token (`0.0..=1.0`).
    pub top1_agreement: f64,
    /// Count of non-finite (`NaN`/`Inf`) logit entries encountered.
    pub non_finite_count: usize,
    /// Concrete failure reasons (empty iff `passed`).
    pub failures: Vec<String>,
}

/// Lowest-index argmax over a non-empty slice of finite logits.
fn argmax_finite(logits: &[f32]) -> Option<usize> {
    let mut best_idx = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            return None;
        }
        if best_idx.is_none() || val > best_val {
            best_idx = Some(idx);
            best_val = val;
        }
    }
    best_idx
}

/// Outcome of evaluating one prompt sample.
enum SampleOutcome {
    Ok { max_delta: f32, top1_match: bool },
    NonFinite { count: usize, reason: String },
    BadShape(String),
}

fn evaluate_sample(sample: &ParitySample) -> SampleOutcome {
    if sample.ref_logits.is_empty() || sample.ref_logits.len() != sample.apr_logits.len() {
        return SampleOutcome::BadShape(format!(
            "sample '{}': logit shape mismatch (ref={}, apr={})",
            sample.prompt_id,
            sample.ref_logits.len(),
            sample.apr_logits.len()
        ));
    }
    let mut non_finite = 0usize;
    let mut max_delta: f32 = 0.0;
    for (&r, &a) in sample.ref_logits.iter().zip(&sample.apr_logits) {
        if !r.is_finite() || !a.is_finite() {
            non_finite += 1;
        } else {
            max_delta = max_delta.max((r - a).abs());
        }
    }
    if non_finite > 0 {
        return SampleOutcome::NonFinite {
            count: non_finite,
            reason: format!(
                "sample '{}': {non_finite} non-finite logit(s)",
                sample.prompt_id
            ),
        };
    }
    let top1_match = argmax_finite(&sample.ref_logits) == argmax_finite(&sample.apr_logits);
    SampleOutcome::Ok {
        max_delta,
        top1_match,
    }
}

/// Evaluate Safetensors <-> `.apr` parity fail-closed (#10101).
#[must_use]
pub fn evaluate_parity(samples: &[ParitySample], precision: ParityPrecision) -> ParityVerdict {
    if samples.is_empty() {
        return ParityVerdict {
            passed: false,
            precision,
            samples_checked: 0,
            max_logit_delta: f32::INFINITY,
            top1_agreement: 0.0,
            non_finite_count: 0,
            failures: vec!["anti-vacuity: zero parity samples supplied".to_string()],
        };
    }

    let mut failures = Vec::new();
    let mut max_delta: f32 = 0.0;
    let mut top1_matches: usize = 0;
    let mut non_finite_count: usize = 0;

    for sample in samples {
        match evaluate_sample(sample) {
            SampleOutcome::Ok {
                max_delta: d,
                top1_match,
            } => {
                max_delta = max_delta.max(d);
                top1_matches += usize::from(top1_match);
            }
            SampleOutcome::NonFinite { count, reason } => {
                non_finite_count += count;
                failures.push(reason);
            }
            SampleOutcome::BadShape(reason) => failures.push(reason),
        }
    }

    let top1_agreement = top1_matches as f64 / samples.len() as f64;
    if max_delta > MAX_LOGIT_DELTA {
        failures.push(format!(
            "max logit delta {max_delta:.6} exceeds threshold {MAX_LOGIT_DELTA:.6}"
        ));
    }
    let min_top1 = precision.min_top1_agreement();
    if top1_agreement < min_top1 {
        failures.push(format!(
            "top-1 agreement {:.2}% below required {:.2}% ({:?})",
            top1_agreement * 100.0,
            min_top1 * 100.0,
            precision
        ));
    }

    ParityVerdict {
        passed: failures.is_empty(),
        precision,
        samples_checked: samples.len(),
        max_logit_delta: max_delta,
        top1_agreement,
        non_finite_count,
        failures,
    }
}

#[cfg(test)]
#[path = "pvhf_parity_tests.rs"]
mod tests;
