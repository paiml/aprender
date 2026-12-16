//! CRUX Magnitude K-2 (#8150): fixed numerical corpus & agreement classifier.
//!
//! Generates the 6 canonical deterministic test cases (two finite-random draws,
//! zeros, alternating extremes, small magnitude, special values) with fixed
//! seeds independent of speed runs, and classifies reference vs candidate
//! outcomes so neither one-sided NaN/panic nor mutual failure can turn green.

use serde::{Deserialize, Serialize};

/// The 6 fixed corpus cases required for every registry kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CorpusCase {
    FiniteRandomA,
    FiniteRandomB,
    Zeros,
    AlternatingExtremes,
    SmallMagnitude,
    SpecialValues,
}

impl CorpusCase {
    /// All 6 corpus cases in canonical order.
    pub const ALL: [Self; 6] = [
        Self::FiniteRandomA,
        Self::FiniteRandomB,
        Self::Zeros,
        Self::AlternatingExtremes,
        Self::SmallMagnitude,
        Self::SpecialValues,
    ];
}

/// Execution outcome of one side (scalar reference or candidate kernel).
#[derive(Debug, Clone, PartialEq)]
pub enum SideOutcome {
    Values(Vec<f32>),
    Failed(String),
}

/// Agreement verdict between scalar reference and candidate kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CorpusVerdict {
    Agree,
    Mismatch,
    OneSidedFailure,
    NoAgreementBothFailed,
}

fn xorshift64(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    let unit = ((x >> 40) as f32) / ((1u32 << 24) as f32);
    unit * 2.0 - 1.0
}

/// Deterministically generate `len` input values for a fixed [`CorpusCase`].
#[must_use]
pub fn generate_corpus_case(case: CorpusCase, len: usize) -> Vec<f32> {
    match case {
        CorpusCase::FiniteRandomA => {
            let mut s = 0x9E37_79B9_7F4A_7C15_u64;
            (0..len).map(|_| xorshift64(&mut s)).collect()
        }
        CorpusCase::FiniteRandomB => {
            let mut s = 0xBF58_476D_1CE4_E5B9_u64;
            (0..len).map(|_| xorshift64(&mut s) * 4.0).collect()
        }
        CorpusCase::Zeros => vec![0.0_f32; len],
        CorpusCase::AlternatingExtremes => (0..len)
            .map(|i| if i % 2 == 0 { 1.0e4_f32 } else { -1.0e4_f32 })
            .collect(),
        CorpusCase::SmallMagnitude => (0..len)
            .map(|i| if i % 2 == 0 { 1.0e-6_f32 } else { -1.0e-6_f32 })
            .collect(),
        CorpusCase::SpecialValues => {
            const SPECIALS: [f32; 6] =
                [0.0, -0.0, 1.0, -1.0, f32::MIN_POSITIVE, -f32::MIN_POSITIVE];
            (0..len).map(|i| SPECIALS[i % SPECIALS.len()]).collect()
        }
    }
}

/// Classify agreement between reference and candidate outcomes within `abs_tol`.
///
/// - Both failing -> `NoAgreementBothFailed` (NEVER `Agree`).
/// - One side failing or containing NaN when the other does not -> `OneSidedFailure`.
#[must_use]
pub fn classify_corpus_outcome(
    reference: &SideOutcome,
    candidate: &SideOutcome,
    abs_tol: f32,
) -> CorpusVerdict {
    match (reference, candidate) {
        (SideOutcome::Failed(_), SideOutcome::Failed(_)) => CorpusVerdict::NoAgreementBothFailed,
        (SideOutcome::Failed(_), SideOutcome::Values(_))
        | (SideOutcome::Values(_), SideOutcome::Failed(_)) => CorpusVerdict::OneSidedFailure,
        (SideOutcome::Values(r), SideOutcome::Values(c)) => compare_slices(r, c, abs_tol),
    }
}

fn compare_slices(r: &[f32], c: &[f32], abs_tol: f32) -> CorpusVerdict {
    if r.len() != c.len() || !abs_tol.is_finite() || abs_tol < 0.0 {
        return CorpusVerdict::Mismatch;
    }
    for (&rv, &cv) in r.iter().zip(c.iter()) {
        if rv.is_nan() != cv.is_nan() {
            return CorpusVerdict::OneSidedFailure;
        }
        if rv.is_nan() && cv.is_nan() {
            return CorpusVerdict::NoAgreementBothFailed;
        }
        if (rv - cv).abs() > abs_tol {
            return CorpusVerdict::Mismatch;
        }
    }
    CorpusVerdict::Agree
}

#[cfg(test)]
#[path = "kernel_corpus_tests.rs"]
mod tests;
