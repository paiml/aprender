// =========================================================================
// FALSIFY-RK: Ranking metrics contract (aprender metrics)
//
// Five-Whys (PMAT-354):
//   Why 1: aprender had no inline FALSIFY-RK-* tests for ranking metrics
//   Why 2: ranking tests exist but lack contract-mapped FALSIFY naming
//   Why 3: no YAML contract for ranking metrics yet
//   Why 4: aprender predates the inline FALSIFY convention
//   Why 5: Hit@K/MRR/NDCG were "obviously correct" (standard formulae)
//
// References:
//   - Jarvelin & Kekalainen (2002) "Cumulated gain-based evaluation of IR"
// =========================================================================

use crate::metrics::ranking::*;

/// FALSIFY-RK-001: Hit@K is binary: 0.0 or 1.0
#[test]
fn falsify_rk_001_hit_at_k_binary() {
    let predictions = vec![5, 3, 1, 4, 2];

    for k in 1..=5 {
        let h = hit_at_k(&predictions, &3, k);
        assert!(
            h == 0.0 || h == 1.0,
            "FALSIFIED RK-001: hit_at_k={h} for k={k}, expected 0.0 or 1.0"
        );
    }
}

/// FALSIFY-RK-002: Hit@K is monotone non-decreasing in K
#[test]
fn falsify_rk_002_hit_monotone_in_k() {
    let predictions = vec![5, 3, 1, 4, 2];
    let target = 1;

    let mut prev = 0.0_f32;
    for k in 1..=5 {
        let h = hit_at_k(&predictions, &target, k);
        assert!(
            h >= prev,
            "FALSIFIED RK-002: hit_at_k decreased from {prev} to {h} at k={k}"
        );
        prev = h;
    }
}

/// FALSIFY-RK-003: NDCG is in [0, 1]
#[test]
fn falsify_rk_003_ndcg_bounded() {
    let relevance = vec![3.0, 2.0, 3.0, 0.0, 1.0, 2.0];

    for k in 1..=6 {
        let score = ndcg_at_k(&relevance, k);
        assert!(
            (0.0..=1.0001).contains(&score),
            "FALSIFIED RK-003: NDCG@{k}={score}, expected in [0,1]"
        );
    }
}

/// FALSIFY-RK-004: Reciprocal rank is in [0, 1]
#[test]
fn falsify_rk_004_reciprocal_rank_bounded() {
    let predictions = vec![5, 3, 1, 4, 2];

    let rr = reciprocal_rank(&predictions, &3);
    assert!(
        (0.0..=1.0).contains(&rr),
        "FALSIFIED RK-004: reciprocal_rank={rr}, expected in [0,1]"
    );

    // target=3 is at position 2 → RR = 1/2 = 0.5
    assert!(
        (rr - 0.5).abs() < 1e-6,
        "FALSIFIED RK-004: reciprocal_rank={rr}, expected 0.5"
    );
}

/// FALSIFY-RANK-005: what f32 adds to NDCG@K. For relevances that are 0 or between 2^-100 and 2^100 it is
/// at least 0 and at most `1 + (2k + 4) * 2^-24`, and exactly 1 for items in the ideal order.
#[test]
fn falsify_rank_005_ndcg_stays_in_the_unit_interval_up_to_rounding() {
    let mut state = 0x2026_1226_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 33
    };
    let mut largest = 0.0_f32;
    for round in 0..20_000 {
        let n = 1 + (next() % 40) as usize;
        let mut relevance: Vec<f32> = (0..n)
            .map(|_| match round % 3 {
                0 => (next() % 4) as f32,
                1 => (next() % 1000) as f32 / 999.0,
                // Nearly equal items of one size, where every order is nearly ideal.
                _ => (1.0 + (next() % 8) as f32 * f32::EPSILON) * 2f32.powi(round % 201 - 100),
            })
            .collect();
        let k = 1 + (next() % 45) as usize;
        let score = ndcg_at_k(&relevance, k);
        let limit = 1.0 + (2.0 * k.min(n) as f64 + 4.0) * 2f64.powi(-24);
        assert!(
            score >= 0.0 && f64::from(score) <= limit,
            "FALSIFIED RANK-005: NDCG@{k}={score} for {relevance:?}"
        );
        largest = largest.max(score);

        relevance.sort_by(|a, b| b.total_cmp(a));
        let ideal = ndcg_at_k(&relevance, k);
        let expected = if relevance[0] > 0.0 { 1.0 } else { 0.0 };
        assert_eq!(ideal, expected, "FALSIFIED RANK-005: sorted {relevance:?}");
    }
    // The margin is needed: rounding does lift some scores above 1.
    assert!(largest > 1.0, "largest NDCG {largest}");
}

/// FALSIFY-RANK-006: hit@k is 0 or 1, and the reciprocal rank and MRR lie in [0, 1], in f32 as well.
#[test]
fn falsify_rank_006_hits_and_reciprocal_ranks_are_bounded() {
    let lists: Vec<Vec<usize>> = (0..300)
        .map(|q| (0..q % 13).map(|i| (i * 7 + q) % 17).collect())
        .collect();
    for shift in 0..17 {
        let targets: Vec<usize> = (0..300).map(|q| (q + shift) % 17).collect();
        for (list, target) in lists.iter().zip(&targets) {
            for k in 0..15 {
                let hit = hit_at_k(list, target, k);
                assert_eq!(
                    hit,
                    if list.iter().take(k).any(|x| x == target) {
                        1.0
                    } else {
                        0.0
                    }
                );
            }
            assert!((0.0..=1.0).contains(&reciprocal_rank(list, target)));
        }
        for q in 0..300 {
            assert!((0.0..=1.0).contains(&mrr(&lists[..q], &targets[..q])));
        }
    }
}

/// FALSIFY-RANK-007: relevance that is negative or not finite is refused, also past position k.
#[test]
fn falsify_rank_007_bad_relevance_is_refused() {
    for bad in [-1.0_f32, -1e-40, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for place in 0..3 {
            for k in [0, 1, 3] {
                let mut relevance = vec![2.0, 1.0, 0.0];
                relevance[place] = bad;
                let got = std::panic::catch_unwind(|| ndcg_at_k(&relevance, k));
                assert!(
                    got.is_err(),
                    "FALSIFIED RANK-007: {bad} at {place}, k {k}: {got:?}"
                );
            }
        }
    }
    assert_eq!(ndcg_at_k(&[0.0, -0.0], 2), 0.0);
}

mod rk_proptest_falsify {
    use super::*;
    use proptest::prelude::*;

    // FALSIFY-RK-001-prop: Hit@K is binary for random predictions
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(20))]

        #[test]
        fn falsify_rk_001_prop_hit_binary(
            n in 3..=10usize,
            seed in 0..500u32,
        ) {
            let predictions: Vec<usize> = (0..n).map(|i| (i + seed as usize) % n).collect();
            let target = seed as usize % n;

            for k in 1..=n {
                let h = hit_at_k(&predictions, &target, k);
                prop_assert!(
                    h == 0.0 || h == 1.0,
                    "FALSIFIED RK-001-prop: hit_at_k={} for k={}, expected 0 or 1",
                    h, k
                );
            }
        }
    }

    // FALSIFY-RK-003-prop: NDCG in [0, 1] for random relevance
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(20))]

        #[test]
        fn falsify_rk_003_prop_ndcg_bounded(
            n in 3..=8usize,
            seed in 0..500u32,
        ) {
            let relevance: Vec<f32> = (0..n)
                .map(|i| (((i as f32 + seed as f32) * 0.37).sin().abs() * 5.0).floor())
                .collect();

            for k in 1..=n {
                let score = ndcg_at_k(&relevance, k);
                prop_assert!(
                    (-0.001..=1.001).contains(&score),
                    "FALSIFIED RK-003-prop: NDCG@{}={} not in [0,1]",
                    k, score
                );
            }
        }
    }
}
