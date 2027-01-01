//! Unit and falsification tests for Pillar XVIII predictive bridge, 4-tier screening,
//! 3-channel repetition loop detector, and boilerplate-masked zero-leak scanner.

use super::*;

#[test]
fn falsify_nq_007_margin_weighted_risk_exact_sandwich() {
    let steps = [(0.1, 0.5), (0.2, 1.0), (0.3, 2.0), (0.4, 5.0)];
    let r = margin_weighted_risk(&steps).unwrap();

    assert!((r.mean_unweighted - 0.25).abs() < 1e-15);
    assert!((r.mw_risk - 0.691).abs() < 1e-15);
    assert!((r.envelope_ratio - 100.0).abs() < 1e-12);

    let l = steps.len() as f64;
    let lower = (l / 25.0) * r.mean_unweighted;
    let upper = (l / 0.25) * r.mean_unweighted;
    assert!(lower <= r.mw_risk + 1e-15);
    assert!(r.mw_risk <= upper + 1e-15);

    // Extreme tiny/huge margins: equal margins yield exact ratio 1.0 (no 0/0 or Inf/Inf NaN).
    let tiny = margin_weighted_risk(&[(0.0, 1e-200), (0.0, 1e-200)]).unwrap();
    assert_eq!(tiny.mw_risk, 0.0);
    assert!((tiny.envelope_ratio - 1.0).abs() < 1e-15);

    let huge = margin_weighted_risk(&[(1.0, 1e200), (2.0, 1e200)]).unwrap();
    assert!(huge.mw_risk.is_finite());
    assert!((huge.envelope_ratio - 1.0).abs() < 1e-15);

    // Overflowing mw_risk / envelope_ratio must fail closed rather than returning Inf/NaN.
    assert!(margin_weighted_risk(&[(1.0, 1e-200)]).is_err());
    assert!(margin_weighted_risk(&[(0.0, 1e-200), (0.0, 1e200)]).is_err());

    assert!(margin_weighted_risk(&[]).is_err());
    assert!(margin_weighted_risk(&[(-0.1, 1.0)]).is_err());
    assert!(margin_weighted_risk(&[(0.1, 0.0)]).is_err());
}

#[test]
fn falsify_nq_007_trajectory_accuracy_drop_exact_and_convexity_bounds() {
    let rep = trajectory_accuracy_drop(0.85, 0.03, 0.01, 0.025, 20).unwrap();

    assert!((rep.exact_drop - (rep.flip_component + rep.hazard_component)).abs() < 1e-14);
    assert!((rep.exact_drop - (rep.acc_b - rep.acc_q)).abs() < 1e-14);
    assert!(
        rep.survival_drop_lower_bound <= rep.survival_drop + 1e-14
            && rep.survival_drop <= rep.survival_drop_upper_bound + 1e-14
    );
    assert!(
        rep.drop_lower_bound <= rep.exact_drop + 1e-14
            && rep.exact_drop <= rep.drop_upper_bound + 1e-14
    );

    // Large u32 k_checks (> i32::MAX) must not wrap negative.
    let big = trajectory_accuracy_drop(0.8, 0.0, 0.0, 0.0, u32::MAX).unwrap();
    assert!((big.survival_b - 1.0).abs() < 1e-15);
    assert_eq!(big.exact_drop, 0.0);

    assert!(trajectory_accuracy_drop(0.85, 0.03, 0.01, 0.025, 0).is_err());
    assert!(trajectory_accuracy_drop(1.2, 0.0, 0.01, 0.02, 5).is_err());
}

#[test]
fn falsify_nq_007_goodhart_inversion_window_and_proportionality_collapse() {
    let rep = goodhart_inversion_window(0.5, 0.5, 0.8, 0.2, 0.1).unwrap();
    assert!(rep.inversion_cone_nonempty);
    assert!(!rep.is_proportional);
    assert!(!rep.zero_inversion_guaranteed);
    assert!((rep.lower_bound - 0.1).abs() < 1e-15);
    assert!((rep.upper_bound - 0.4).abs() < 1e-15);
    assert!((rep.cone_width - 0.3).abs() < 1e-15);
    assert!(rep.midpoint_proxy_delta.unwrap() < 0.0);
    assert!(rep.midpoint_true_risk_delta.unwrap() > 0.0);

    let prop = goodhart_inversion_window(0.6, 0.4, 3.0, 2.0, 0.1).unwrap();
    assert!(prop.is_proportional);
    assert!(prop.zero_inversion_guaranteed);
    assert!(!prop.inversion_cone_nonempty);
    assert_eq!(prop.cone_width, 0.0);
    assert!(prop.midpoint_delta_off.is_none());
}

#[test]
fn falsify_nq_007_two_regime_phase_check_all_regimes() {
    let macro_rep =
        two_regime_phase_check(0.50, 0.80, 0.15, 0.03, 0.01, 0.02, 500, 4, 1.96).unwrap();
    assert_eq!(macro_rep.regime, PhaseRegime::MacroSeparable);
    assert!((macro_rep.rho - 1.0).abs() < 1e-15);
    assert!((macro_rep.blowup_factor - 1.0).abs() < 1e-15);
    assert!(
        (macro_rep.cantelli_win_upper_bound + macro_rep.cantelli_fail_lower_bound - 1.0).abs()
            < 1e-14
    );

    let sub_rep =
        two_regime_phase_check(0.75, 0.80, 0.02, 0.03, 0.005, 0.005, 1000, 5, 1.96).unwrap();
    assert_eq!(sub_rep.regime, PhaseRegime::SubResidualUnidentifiable);

    let ceil_rep =
        two_regime_phase_check(0.795, 0.80, 0.02, 0.03, 0.04, 0.04, 100, 1, 1.96).unwrap();
    assert_eq!(ceil_rep.regime, PhaseRegime::CeilingNoiseDominated);
    assert!((ceil_rep.rho - 0.25).abs() < 1e-12);
    assert!((ceil_rep.blowup_factor - 16.0).abs() < 1e-12);
}

fn clean_passing_candidate() -> ScreeningCandidate {
    ScreeningCandidate {
        saturated_regime: true,
        require_tier2_on_saturated: false,
        silent_fallback_pct: 0.0,
        file_type_valid: true,
        size_bytes: 1024,
        max_size_bytes: u64::MAX,
        zero_leak_verified: true,
        native_template_delimiters_verified: true,
        matrix_win_rate: Some(1.0),
        step0_top1_match_ok: true,
        max_lp_diff: 0.0,
        kl_improves_all: true,
        loops_ok: true,
        canary_runaways_ok: true,
        ..ScreeningCandidate::default()
    }
}

#[test]
fn falsify_nq_008_four_tier_screening_gate_decisions() {
    // Default must fail closed: never Promote, never ood_nonreg=true while ood_measured=false.
    let def = ScreeningCandidate::default();
    assert!(!def.ood_measured);
    assert!(!def.ood_nonreg);
    assert_eq!(
        evaluate_four_tier_screening_gate(&def).unwrap(),
        ScreeningVerdict::Reject
    );

    let clean = clean_passing_candidate();
    assert_eq!(
        evaluate_four_tier_screening_gate(&clean).unwrap(),
        ScreeningVerdict::Promote
    );

    // Law #2: zero silent fallbacks — any silent_fallback_pct != 0.0 is rejected,
    // and any non-finite value returns Err.
    for bad_pct in [1e-12, 0.01, 1.0, 5.0, -0.01] {
        let mut fallback = clean_passing_candidate();
        fallback.silent_fallback_pct = bad_pct;
        assert_eq!(
            evaluate_four_tier_screening_gate(&fallback).unwrap(),
            ScreeningVerdict::Reject,
            "silent_fallback_pct={bad_pct} must be rejected under Law #2"
        );
    }
    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut fallback = clean_passing_candidate();
        fallback.silent_fallback_pct = non_finite;
        assert!(evaluate_four_tier_screening_gate(&fallback).is_err());
    }

    let mut bad_t0 = clean_passing_candidate();
    bad_t0.ffn_donors = 1;
    assert_eq!(
        evaluate_four_tier_screening_gate(&bad_t0).unwrap(),
        ScreeningVerdict::Reject
    );

    let mut bad_t1 = clean_passing_candidate();
    bad_t1.beta_top10_delta = -0.015;
    assert_eq!(
        evaluate_four_tier_screening_gate(&bad_t1).unwrap(),
        ScreeningVerdict::Reject
    );

    let mut hold_t2 = clean_passing_candidate();
    hold_t2.opkl_steps = 50;
    hold_t2.ood_measured = false;
    assert_eq!(
        evaluate_four_tier_screening_gate(&hold_t2).unwrap(),
        ScreeningVerdict::HoldForLive
    );

    hold_t2.ood_measured = true;
    hold_t2.ood_nonreg = true;
    assert_eq!(
        evaluate_four_tier_screening_gate(&hold_t2).unwrap(),
        ScreeningVerdict::Promote
    );

    hold_t2.ood_nonreg = false;
    assert_eq!(
        evaluate_four_tier_screening_gate(&hold_t2).unwrap(),
        ScreeningVerdict::Reject
    );
}

#[test]
fn falsify_nq_008_three_channel_repetition_loop_detector() {
    let clean = "To solve the quadratic equation x^2 - 5x + 6 = 0, we factor it into (x - 2)(x - 3) = 0, yielding roots x = 2 and x = 3.";
    let res_clean = detect_repetition_loop(clean);
    assert!(!res_clean.is_loop);
    assert!(res_clean.channel.is_none());

    let chunk = "the quick brown fox jumps over the lazy dog while solving a complex algebra problem today ";
    let res_16 = detect_repetition_loop(&chunk.repeat(5));
    assert!(res_16.is_loop);
    assert_eq!(res_16.channel.as_deref(), Some("16gram_x4"));

    let res_punct = detect_repetition_loop(
        "Wait let me reconsider ??? ??? ??? ??? ??? ??? what happened here?",
    );
    assert!(res_punct.is_loop);
    assert_eq!(res_punct.channel.as_deref(), Some("punctuation_motif"));

    let res_arith = detect_repetition_loop(
        "Checking values: 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120.",
    );
    assert!(res_arith.is_loop);
    assert_eq!(res_arith.channel.as_deref(), Some("arithmetic_spiral"));
}

#[test]
fn falsify_nq_008_zero_leak_scanner_boilerplate_masking_and_detection() {
    let wrapper = "You are a helpful assistant solving difficult reasoning problems step by step:";
    let eval_owned: Vec<String> = vec![
        format!("{wrapper} Find the unique prime factorization of seven thousand nine hundred nineteen."),
        format!("{wrapper} Compute the determinant of the tridiagonal Toeplitz matrix of order six."),
        format!("{wrapper} Evaluate the contour integral around the unit circle in the complex plane."),
        format!("{wrapper} Prove that every continuous bijection from a compact space to a Hausdorff space is a homeomorphism."),
        format!("{wrapper} Determine the chromatic polynomial of the Petersen graph with exact combinatorial arguments."),
    ];
    let eval_refs: Vec<&str> = eval_owned.iter().map(String::as_str).collect();
    let scanner = ZeroLeakScanner::from_eval_corpus(&eval_refs);
    assert!(scanner.boilerplate_count() > 0);

    let clean_cal = format!("{wrapper} Summarize the history of maritime navigation across the Mediterranean basin during antiquity.");
    assert!(!scanner.is_contaminated(&clean_cal));
    assert!(scanner.verify_zero_leak(&[clean_cal.as_str()]));

    let leak_12gram = "Prove that every continuous bijection from a compact space to a Hausdorff space is a homeomorphism.";
    assert!(scanner.is_contaminated(leak_12gram));

    let leak_48char = "Unrelated prefix: chromatic polynomial of the Petersen graph with exact combinatorial arguments!";
    assert!(scanner.is_contaminated(leak_48char));
    assert_eq!(
        scanner.count_overlaps(&[clean_cal.as_str(), leak_12gram, leak_48char]),
        2
    );

    // Small min_substr_chars must satisfy pigeonhole without infinite loop or missed match.
    let small = ZeroLeakScanner::with_config(&["abcdefghij"], 0, 0, 0, 10);
    assert!(small.is_contaminated("xxabcdefghijyy"));

    // >512 recurring anchor occurrences must NOT silently drop segment #513+ (fail-closed Law #14).
    let mut many: Vec<String> = (0..520)
        .map(|i| format!("shared_anchor_prefix_value_here unique_tail_item_{i:04}_payload"))
        .collect();
    many.push("shared_anchor_prefix_value_here target_520_secret_eval_match".to_string());
    let many_refs: Vec<&str> = many.iter().map(String::as_str).collect();
    let deep = ZeroLeakScanner::with_config(&many_refs, 0, 0, 0, 48);
    assert!(deep.is_contaminated("shared_anchor_prefix_value_here target_520_secret_eval_match"));
}
