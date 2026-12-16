//! CRUX Magnitude M-3 (#8150): storage-resolution parity yardstick.
//!
//! Derives the numerical parity bar `b = eps * rms(reference)` from the
//! storage precision `eps` and scores candidate outputs by normalized ratio
//! `r = rms(candidate - reference) / b` against `alpha = 8.0`, while reporting
//! whether a fixed cosine bar (`>= 0.99`) is looser or tighter than `alpha`.

use serde::{Deserialize, Serialize};

/// Default Magnitude admission multiple (`r <= 8.0`).
pub const DEFAULT_ALPHA: f64 = 8.0;
/// Legacy fixed cosine threshold compared against the storage yardstick.
pub const LEGACY_COSINE_BAR: f64 = 0.99;

/// Storage format precision determining the unit roundoff `eps`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoragePrecision {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q6K,
    Q4K,
    Q3K,
    Q2K,
}

impl StoragePrecision {
    /// Storage resolution unit `eps` (half-ULP / quantization step scale).
    #[must_use]
    pub const fn eps(self) -> f64 {
        match self {
            Self::F32 => 1.192_092_9e-7,
            Self::F16 => 9.765_625e-4,
            Self::Bf16 => 7.812_5e-3,
            Self::Q8_0 => 7.812_5e-3,
            Self::Q6K => 1.562_5e-2,
            Self::Q4K => 3.125e-2,
            Self::Q3K => 6.25e-2,
            Self::Q2K => 1.25e-1,
        }
    }
}

/// Comparison between the legacy fixed cosine `0.99` bar and the `alpha = 8` yardstick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FixedBarRelation {
    LooserThanAlpha,
    TighterThanAlpha,
    Aligned,
}

/// Measurement report for one checked output tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct YardstickReport {
    pub precision: StoragePrecision,
    pub eps: f64,
    pub yardstick_b: f64,
    pub rms_diff: f64,
    pub ratio_r: f64,
    pub alpha: f64,
    pub cosine: f64,
    pub passes_alpha: bool,
    pub passes_legacy_cosine: bool,
    pub fixed_bar_relation: FixedBarRelation,
}

struct VectorMoments {
    sum_ref_sq: f64,
    sum_cand_sq: f64,
    sum_diff_sq: f64,
    dot: f64,
}

fn accumulate_moments(reference: &[f32], candidate: &[f32]) -> Option<VectorMoments> {
    let mut m = VectorMoments {
        sum_ref_sq: 0.0,
        sum_cand_sq: 0.0,
        sum_diff_sq: 0.0,
        dot: 0.0,
    };
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        if !r.is_finite() || !c.is_finite() {
            return None;
        }
        let rf = f64::from(r);
        let cf = f64::from(c);
        let d = cf - rf;
        m.sum_ref_sq += rf * rf;
        m.sum_cand_sq += cf * cf;
        m.sum_diff_sq += d * d;
        m.dot += rf * cf;
    }
    Some(m)
}

fn classify_fixed_bar(alpha: f64, eps: f64) -> FixedBarRelation {
    let cosine_rel_tol = (2.0 * (1.0 - LEGACY_COSINE_BAR)).sqrt();
    let alpha_rel_tol = alpha * eps;
    if (cosine_rel_tol - alpha_rel_tol).abs() < 1e-6 {
        FixedBarRelation::Aligned
    } else if cosine_rel_tol > alpha_rel_tol {
        FixedBarRelation::LooserThanAlpha
    } else {
        FixedBarRelation::TighterThanAlpha
    }
}

/// Compute `eps`, yardstick `b`, normalized error ratio `r`, and legacy cosine comparison.
///
/// Returns `None` if inputs are empty, mismatched in length, or contain non-finite values.
#[must_use]
pub fn evaluate_yardstick(
    reference: &[f32],
    candidate: &[f32],
    precision: StoragePrecision,
    alpha: f64,
) -> Option<YardstickReport> {
    if reference.is_empty()
        || reference.len() != candidate.len()
        || !alpha.is_finite()
        || alpha <= 0.0
    {
        return None;
    }
    let m = accumulate_moments(reference, candidate)?;
    let n = reference.len() as f64;
    let rms_ref = (m.sum_ref_sq / n).sqrt();
    let rms_diff = (m.sum_diff_sq / n).sqrt();
    let eps = precision.eps();
    let yardstick_b = (eps * rms_ref).max(f64::MIN_POSITIVE);
    let ratio_r = if rms_diff == 0.0 {
        0.0
    } else {
        rms_diff / yardstick_b
    };
    let denom = (m.sum_ref_sq * m.sum_cand_sq).sqrt();
    let cosine = if denom == 0.0 {
        f64::from(u8::from(rms_diff == 0.0))
    } else {
        (m.dot / denom).clamp(-1.0, 1.0)
    };
    Some(YardstickReport {
        precision,
        eps,
        yardstick_b,
        rms_diff,
        ratio_r,
        alpha,
        cosine,
        passes_alpha: ratio_r <= alpha,
        passes_legacy_cosine: cosine >= LEGACY_COSINE_BAR,
        fixed_bar_relation: classify_fixed_bar(alpha, eps),
    })
}

#[cfg(test)]
#[path = "parity_yardstick_tests.rs"]
mod tests;
