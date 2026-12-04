//! `PVScore`: 10-dimension geometric mean scoring (spec Section 18).
//!
//! Computes a 0-100 composite from 10 dimensions using geometric mean.
//! One zero dimension tanks the entire score, preventing gaming.

use super::types::CodebaseScore;

/// Compute the 10-dimension `PVScore` as a geometric mean on a 0-100 scale.
///
/// Maps each [`CodebaseScore`] dimension (0.0-1.0) to 0-100, then returns:
///   `(D1 * D2 * ... * D10) ^ (1/10)`
///
/// Dimensions:
/// - D1: `contract_coverage`
/// - D2: `binding_completeness`
/// - D3: `mean_contract_score`
/// - D4: `proof_depth_dist`
/// - D5: `drift`
/// - D6: `reverse_coverage`
/// - D7: `mutation_testing`
/// - D8: `ci_pipeline_depth`
/// - D9: `proof_freshness`
/// - D10: `defect_patterns`
#[allow(clippy::cast_precision_loss)]
#[must_use]
pub fn pvscore_10dim(score: &CodebaseScore) -> f64 {
    let dims = [
        score.contract_coverage,
        score.binding_completeness,
        score.mean_contract_score,
        score.proof_depth_dist,
        score.drift,
        score.reverse_coverage,
        score.mutation_testing,
        score.ci_pipeline_depth,
        score.proof_freshness,
        score.defect_patterns,
    ];

    // Only include measured dimensions (> 0). D6-D10 default to 0 when
    // not populated; excluding them avoids zeroing the entire score.
    let measured: Vec<f64> = dims
        .iter()
        .filter(|&&d| d > 0.0)
        .map(|d| d * 100.0)
        .collect();

    if measured.is_empty() {
        return 0.0;
    }

    // Geometric mean: exp( (1/N) * sum(ln(d_i)) )
    #[allow(clippy::cast_precision_loss)]
    let n = measured.len() as f64;
    let log_sum: f64 = measured.iter().map(|d| d.ln()).sum();
    (log_sum / n).exp()
}

/// Compute `PVScore` from per-dimension measurements (#7912).
///
/// `None` means the dimension was not measured and is excluded. `Some(0.0)` is a
/// measured zero and drives the score to 0.0, so a real zero is never hidden.
#[allow(clippy::cast_precision_loss)]
#[must_use]
pub fn pvscore_10dim_opt(dims: &[Option<f64>; 10]) -> f64 {
    // Each measurement is a ratio in [0.0, 1.0]. NaN, +/-inf, negatives and values above
    // 1.0 are out of domain: +inf would make the score inf or NaN, and a huge finite value
    // overflows `d * 100.0`. Fail closed to 0.0 rather than report a number for invalid input.
    if dims.iter().flatten().any(|d| !(0.0..=1.0).contains(d)) {
        return 0.0;
    }
    let measured: Vec<f64> = dims.iter().flatten().map(|d| d * 100.0).collect();
    if measured.is_empty() {
        return 0.0;
    }
    let n = measured.len() as f64;
    let log_sum: f64 = measured.iter().map(|d| d.ln()).sum();
    (log_sum / n).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::types::{CodebaseScore, Grade};

    fn make_score(dims: [f64; 10]) -> CodebaseScore {
        CodebaseScore {
            path: "test".into(),
            contract_coverage: dims[0],
            binding_completeness: dims[1],
            mean_contract_score: dims[2],
            proof_depth_dist: dims[3],
            drift: dims[4],
            reverse_coverage: dims[5],
            mutation_testing: dims[6],
            ci_pipeline_depth: dims[7],
            proof_freshness: dims[8],
            defect_patterns: dims[9],
            composite: 0.0,
            grade: Grade::F,
            top_gaps: Vec::new(),
        }
    }

    #[test]
    fn all_perfect_returns_100() {
        let score = make_score([1.0; 10]);
        let pv = pvscore_10dim(&score);
        assert!(
            (pv - 100.0).abs() < 1e-9,
            "All 100s should give 100.0, got {pv}"
        );
    }

    #[test]
    fn one_zero_excluded_from_mean() {
        // D3 (mean_contract_score) is zero — excluded from geometric mean
        let score = make_score([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        let pv = pvscore_10dim(&score);
        // 9 dimensions at 100 => geometric mean = 100
        assert!(
            (pv - 100.0).abs() < 1e-6,
            "Zero dimension excluded, rest = 100.0, got {pv}"
        );
    }

    #[test]
    fn measured_zero_mean_contract_score_scores_zero() {
        // #7912: a measured zero mean_contract_score is not "not measured".
        // Nine dimensions at 100 and D3 = Some(0.0) must score 0, not 100.
        let mut score = make_score([1.0; 10]);
        score.mean_contract_score = Some(0.0);
        let pv = pvscore_10dim(&score);
        assert!(pv.abs() < 1e-9, "measured zero must give 0.0, got {pv}");
    }

    #[test]
    fn unmeasured_mean_contract_score_is_excluded() {
        // #7912: None is not measured; nine dimensions at 100 give 100.
        let mut score = make_score([1.0; 10]);
        score.mean_contract_score = None;
        let pv = pvscore_10dim(&score);
        assert!(
            (pv - 100.0).abs() < 1e-6,
            "unmeasured D3 excluded, got {pv}"
        );
    }

    #[test]
    fn mixed_values_geometric_mean() {
        // All dimensions at 0.80 => geometric mean of (80^10)^(1/10) = 80.0
        let score = make_score([0.80; 10]);
        let pv = pvscore_10dim(&score);
        assert!(
            (pv - 80.0).abs() < 1e-6,
            "Uniform 0.80 should give 80.0, got {pv}"
        );
    }

    #[test]
    fn geometric_mean_less_than_arithmetic() {
        // Geometric mean of unequal values is strictly less than arithmetic mean
        let score = make_score([0.50, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        let pv = pvscore_10dim(&score);
        // Arithmetic mean would be (50 + 9*100) / 10 = 95
        // Geometric mean: (50 * 100^9)^(1/10) = 100 * 0.5^(1/10) ~= 93.30
        assert!(
            pv < 95.0,
            "Geometric mean should be < arithmetic mean, got {pv}"
        );
        let expected = 100.0 * 0.5_f64.powf(0.1);
        assert!(
            (pv - expected).abs() < 1e-6,
            "Expected ~{expected}, got {pv}"
        );
    }

    #[test]
    fn all_zeros_returns_zero() {
        let score = make_score([0.0; 10]);
        let pv = pvscore_10dim(&score);
        assert!(pv.abs() < 1e-9, "All zeros should give 0.0, got {pv}");
    }

    #[test]
    fn measured_zero_scores_zero_not_excluded() {
        // #7912: Some(0.0) is a measured zero and must drag the score to 0.
        let mut dims = [Some(1.0); 10];
        dims[2] = Some(0.0);
        let pv = pvscore_10dim_opt(&dims);
        assert!(pv.abs() < 1e-9, "measured zero must give 0.0, got {pv}");
    }

    #[test]
    fn unmeasured_none_is_excluded() {
        // #7912: None is not measured and is excluded from the mean.
        let mut dims = [Some(1.0); 10];
        dims[2] = None;
        let pv = pvscore_10dim_opt(&dims);
        assert!(
            (pv - 100.0).abs() < 1e-6,
            "unmeasured dimension excluded, rest = 100.0, got {pv}"
        );
    }

    #[test]
    fn all_unmeasured_returns_zero() {
        let pv = pvscore_10dim_opt(&[None; 10]);
        assert!(pv.abs() < 1e-9, "nothing measured gives 0.0, got {pv}");
    }

    #[test]
    fn negative_measurement_scores_zero_not_nan() {
        // A negative measurement is out of domain: ln() of it is NaN. Fail closed to 0.0.
        let mut dims = [Some(1.0); 10];
        dims[2] = Some(-0.5);
        let pv = pvscore_10dim_opt(&dims);
        assert!(
            pv.is_finite(),
            "negative measurement must not give NaN, got {pv}"
        );
        assert!(
            pv.abs() < 1e-9,
            "negative measurement must score 0.0, got {pv}"
        );
    }

    #[test]
    fn positive_infinity_scores_zero_not_inf() {
        // +inf (e.g. a positive ratio divided by zero) is out of domain. It must fail
        // closed to 0.0, not pass a finite gate as +inf.
        let mut dims = [Some(1.0); 10];
        dims[2] = Some(f64::INFINITY);
        let pv = pvscore_10dim_opt(&dims);
        assert!(pv.abs() < 1e-9, "+inf measurement must score 0.0, got {pv}");
    }

    #[test]
    fn positive_infinity_with_measured_zero_scores_zero_not_nan() {
        // (+inf) + (-inf) would be NaN. Fail closed to 0.0.
        let mut dims = [Some(1.0); 10];
        dims[2] = Some(f64::INFINITY);
        dims[3] = Some(0.0);
        let pv = pvscore_10dim_opt(&dims);
        assert!(
            pv.abs() < 1e-9,
            "+inf with a measured zero must score 0.0, got {pv}"
        );
    }

    #[test]
    fn value_above_one_scores_zero() {
        // The domain is the ratio range [0.0, 1.0]. 1.5 is out of domain.
        let mut dims = [Some(1.0); 10];
        dims[2] = Some(1.5);
        let pv = pvscore_10dim_opt(&dims);
        assert!(pv.abs() < 1e-9, "value above 1.0 must score 0.0, got {pv}");
    }

    #[test]
    fn f64_max_scores_zero_not_inf() {
        // f64::MAX * 100.0 overflows to +inf. Out of domain, fail closed to 0.0.
        let mut dims = [Some(1.0); 10];
        dims[2] = Some(f64::MAX);
        let pv = pvscore_10dim_opt(&dims);
        assert!(pv.abs() < 1e-9, "f64::MAX must score 0.0, got {pv}");
    }
}
