use super::*;

#[test]
fn wilcoxon_exact_matches_known_six_sample_value() {
    // 6 strictly positive differences -> W- = 0, exact two-sided p = 2 / 2^6 = 0.03125.
    let p = wilcoxon_signed_rank_p(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!((p - 0.03125).abs() <= 1e-12, "got {p}");
}

#[test]
fn wilcoxon_n_over_40_uses_normal_approx_without_blowup() {
    // n = 41 all-positive diffs: W- = 0, p << 0.001, fast O(n log n).
    let d41: Vec<f64> = (1..=41).map(|i| i as f64).collect();
    let p41 = wilcoxon_signed_rank_p(&d41);
    assert!(p41 > 0.0 && p41 < 1e-6, "p41 = {p41}");

    // n = 5_000 alternating symmetric diffs: must stay O(n log n) & O(n) memory and p ~ 1.0.
    let d5000: Vec<f64> = (1..=5_000)
        .map(|i| if i % 2 == 0 { i as f64 } else { -(i as f64) })
        .collect();
    let p5000 = wilcoxon_signed_rank_p(&d5000);
    assert!(p5000 > 0.9 && p5000 <= 1.0, "p5000 = {p5000}");
}

#[test]
fn wilcoxon_n_over_40_handles_heavy_ties_and_non_finite() {
    // All 50 diffs tied at +1.0: tie-adjusted variance = n(n+1)^2/16 > 0, strongly significant.
    let tied = vec![1.0; 50];
    let p_tied = wilcoxon_signed_rank_p(&tied);
    assert!(p_tied < 1e-6, "p_tied = {p_tied}");

    // Non-finite inputs must fail-safe to 1.0 (never claim significance).
    assert!((wilcoxon_signed_rank_p(&[1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0]) - 1.0).abs() <= 1e-12);
    assert!(
        (wilcoxon_signed_rank_p(&[1.0, 2.0, f64::INFINITY, 4.0, 5.0, 6.0]) - 1.0).abs() <= 1e-12
    );
    assert!((wilcoxon_signed_rank_p(&[0.0; 10]) - 1.0).abs() <= 1e-12);
}

#[test]
fn splitmix64_bootstrap_is_deterministic_and_distinguishes_seed_0_and_1() {
    let diffs = [1.0, 2.5, 0.5, 4.0, 3.0, 1.5, 2.0, 5.0];
    let ci0_a = paired_bootstrap_ci95(&diffs, 0);
    let ci0_b = paired_bootstrap_ci95(&diffs, 0);
    assert_eq!(ci0_a, ci0_b);
    assert!(ci0_a.0 < ci0_a.1);

    let mut s0 = 0_u64;
    let mut s1 = 1_u64;
    assert_ne!(splitmix64_next(&mut s0), splitmix64_next(&mut s1));

    let (lo_nan, hi_nan) = paired_bootstrap_ci95(&[1.0, f64::NAN], 42);
    assert!(lo_nan.is_nan() && hi_nan.is_nan());
    let (lo_empty, hi_empty) = paired_bootstrap_ci95(&[], 42);
    assert!(lo_empty.is_nan() && hi_empty.is_nan());
}
