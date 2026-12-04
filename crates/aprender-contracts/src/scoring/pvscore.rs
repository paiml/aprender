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

/// `PVScore` over explicit measurements (#7912).
#[derive(Debug, Clone, PartialEq)]
pub struct MeasuredPvScore {
    /// Geometric mean on a 0-100 scale.
    pub score: f64,
    /// 0-based indices of dimensions that were not measured (D1 = index 0).
    pub not_measured: Vec<usize>,
}

/// Compute the 10-dimension `PVScore`, distinguishing "not measured" from "measured zero".
///
/// - `None`: not measured. Excluded from the mean and listed in `not_measured`.
/// - `Some(0.0)`: measured zero. Drives the score to 0, as the geometric mean should.
#[allow(clippy::cast_precision_loss)]
#[must_use]
pub fn pvscore_measured(dims: &[Option<f64>; 10]) -> MeasuredPvScore {
    let not_measured: Vec<usize> = dims
        .iter()
        .enumerate()
        .filter(|(_, d)| d.is_none())
        .map(|(i, _)| i)
        .collect();
    let measured: Vec<f64> = dims.iter().flatten().copied().map(|d| d * 100.0).collect();

    if measured.is_empty() || measured.contains(&0.0) {
        return MeasuredPvScore {
            score: 0.0,
            not_measured,
        };
    }

    let n = measured.len() as f64;
    let log_sum: f64 = measured.iter().map(|d| d.ln()).sum();
    MeasuredPvScore {
        score: (log_sum / n).exp(),
        not_measured,
    }
}

/// `PVScore` for a [`CodebaseScore`], with D6-D10 zero read as "not measured" (#7912).
///
/// D1-D5 are always computed by `score_codebase_full`, so a zero there is a
/// real measurement. D6-D10 are only populated by external tools and default
/// to 0.0, so a zero there means "not measured".
#[must_use]
pub fn pvscore_codebase(score: &CodebaseScore) -> MeasuredPvScore {
    let populated = |d: f64| (d > 0.0).then_some(d);
    pvscore_measured(&[
        Some(score.contract_coverage),
        Some(score.binding_completeness),
        Some(score.mean_contract_score),
        Some(score.proof_depth_dist),
        Some(score.drift),
        populated(score.reverse_coverage),
        populated(score.mutation_testing),
        populated(score.ci_pipeline_depth),
        populated(score.proof_freshness),
        populated(score.defect_patterns),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codebase_measured_zero_in_d1_to_d5_zeroes_score() {
        // D1 (contract_coverage) measured as 0.0 is a real zero, not "not measured".
        let score = make_score([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        let pv = pvscore_codebase(&score);
        assert!(
            pv.score.abs() < 1e-6,
            "measured zero must score 0, got {}",
            pv.score
        );
        assert!(pv.not_measured.is_empty());
    }

    #[test]
    fn codebase_unpopulated_d6_to_d10_reported_not_measured() {
        // D6-D10 default to 0.0 when unpopulated: excluded and listed, score stays 100.
        let score = make_score([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let pv = pvscore_codebase(&score);
        assert!((pv.score - 100.0).abs() < 1e-6, "got {}", pv.score);
        assert_eq!(pv.not_measured, vec![5, 6, 7, 8, 9]);
    }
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
        // #7912: a dimension measured at 0.0 must zero the score, not be dropped.
        let mut dims = [Some(1.0); 10];
        dims[2] = Some(0.0);
        let pv = pvscore_measured(&dims);
        assert!(
            pv.score.abs() < 1e-9,
            "Some(0.0) must give 0, got {}",
            pv.score
        );
        assert!(pv.not_measured.is_empty(), "Some(0.0) is measured");
    }

    #[test]
    fn unmeasured_dimension_excluded_and_reported() {
        // #7912: None is "not measured": excluded from the mean and reported.
        let mut dims = [Some(1.0); 10];
        dims[2] = None;
        let pv = pvscore_measured(&dims);
        assert!(
            (pv.score - 100.0).abs() < 1e-6,
            "None excluded, rest = 100, got {}",
            pv.score
        );
        assert_eq!(pv.not_measured, vec![2]);
    }
}
