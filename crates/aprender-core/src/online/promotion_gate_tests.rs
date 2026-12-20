use super::*;

fn r(a1: f64, b1: f64, b2: f64, a2: f64) -> AbbaRound {
    AbbaRound { a1, b1, b2, a2 }
}

#[test]
fn aa_null_symmetry_and_linear_drift_cancel_to_zero_gain() {
    let cfg = PromotionConfig::default();
    assert_eq!(
        cfg,
        PromotionConfig {
            min_rounds_per_session: 3,
            min_sessions: 2,
            min_median_gain: 0.0
        }
    );

    // Exact A/A symmetry with non-dyadic floats
    let aa = [r(0.1, 0.1, 0.2, 0.2); 3];
    assert_eq!(
        evaluate_abba_promotion(&[&aa, &aa], &cfg).expect("valid"),
        PromotionVerdict::RejectedZeroGain
    );

    // Pure linear +10/step session drift (naive A/B gives +10, ABBA cancels to exact 0.0)
    let drift = [r(100.0, 110.0, 120.0, 130.0); 3];
    assert_eq!(
        evaluate_abba_promotion(&[&drift, &drift], &cfg).expect("valid"),
        PromotionVerdict::RejectedZeroGain
    );
}

#[test]
fn promote_and_cross_session_replication_boundaries() {
    let cfg = PromotionConfig::default();
    // Session 1 deltas: [1.0, 5.0, 3.0] -> median 3.0
    // Session 2 deltas: [2.0, 10.0, 6.0] -> median 6.0; overall even median = 4.5
    let s1 = [
        r(10.0, 11.0, 11.0, 10.0),
        r(10.0, 15.0, 15.0, 10.0),
        r(10.0, 13.0, 13.0, 10.0),
    ];
    let s2 = [
        r(10.0, 12.0, 12.0, 10.0),
        r(10.0, 20.0, 20.0, 10.0),
        r(10.0, 16.0, 16.0, 10.0),
    ];
    assert_eq!(
        evaluate_abba_promotion(&[&s1, &s2], &cfg).expect("ok"),
        PromotionVerdict::Promote { median_gain: 4.5 }
    );

    // Odd session count (3 sessions): medians [3.0, 6.0, 4.0] -> overall median 4.0
    let s3 = [r(10.0, 14.0, 14.0, 10.0); 3];
    assert_eq!(
        evaluate_abba_promotion(&[&s1, &s2, &s3], &cfg).expect("ok"),
        PromotionVerdict::Promote { median_gain: 4.0 }
    );

    // Even round count per session: [1.0, 3.0] -> 2.0; [2.0, 6.0] -> 4.0; overall -> 3.0
    let even_cfg = PromotionConfig {
        min_rounds_per_session: 2,
        min_sessions: 2,
        min_median_gain: 2.0,
    };
    let e1 = [r(0.0, 1.0, 1.0, 0.0), r(0.0, 3.0, 3.0, 0.0)];
    let e2 = [r(0.0, 2.0, 2.0, 0.0), r(0.0, 6.0, 6.0, 0.0)];
    assert_eq!(
        evaluate_abba_promotion(&[&e1, &e2], &even_cfg).expect("ok"),
        PromotionVerdict::Promote { median_gain: 3.0 }
    );

    // Below threshold when worst == 2.0 < 2.1
    let strict_cfg = PromotionConfig {
        min_median_gain: 2.1,
        ..even_cfg
    };
    assert_eq!(
        evaluate_abba_promotion(&[&e1, &e2], &strict_cfg).expect("ok"),
        PromotionVerdict::RejectedBelowThreshold {
            worst_session_median: 2.0
        }
    );

    // Cross-session replication fails if one session regresses or ties even if other is huge
    let reg = [r(10.0, 9.5, 9.5, 10.0); 3];
    assert_eq!(
        evaluate_abba_promotion(&[&s2, &reg], &cfg).expect("ok"),
        PromotionVerdict::RejectedBelowThreshold {
            worst_session_median: -0.5
        }
    );
    let zero = [r(10.0, 10.0, 10.0, 10.0); 3];
    assert_eq!(
        evaluate_abba_promotion(&[&s2, &zero], &cfg).expect("ok"),
        PromotionVerdict::RejectedZeroGain
    );
}

#[test]
fn fail_closed_on_invalid_config_shapes_and_non_finite() {
    let ok = [r(1.0, 2.0, 2.0, 1.0); 3];
    let cfg = PromotionConfig::default();

    assert!(evaluate_abba_promotion(
        &[&ok, &ok],
        &PromotionConfig {
            min_rounds_per_session: 0,
            ..cfg
        }
    )
    .is_err());
    assert!(evaluate_abba_promotion(
        &[&ok, &ok],
        &PromotionConfig {
            min_sessions: 0,
            ..cfg
        }
    )
    .is_err());
    for bad_gain in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(evaluate_abba_promotion(
            &[&ok, &ok],
            &PromotionConfig {
                min_median_gain: bad_gain,
                ..cfg
            }
        )
        .is_err());
    }

    // Empty / insufficient sessions or rounds / mismatched round counts
    assert!(evaluate_abba_promotion(&[], &cfg).is_err());
    assert!(evaluate_abba_promotion(&[&ok], &cfg).is_err());
    assert!(evaluate_abba_promotion(&[&[], &[]], &cfg).is_err());
    assert!(evaluate_abba_promotion(&[&ok[..2], &ok[..2]], &cfg).is_err());
    assert!(evaluate_abba_promotion(&[&ok, &ok[..2]], &cfg).is_err());

    // Each of a1, b1, b2, a2 non-finite rejected
    for bad_round in [
        r(f64::NAN, 1.0, 1.0, 1.0),
        r(1.0, f64::INFINITY, 1.0, 1.0),
        r(1.0, 1.0, f64::NEG_INFINITY, 1.0),
        r(1.0, 1.0, 1.0, f64::NAN),
        r(-f64::MAX, f64::MAX, 0.0, 0.0), // delta overflow
    ] {
        let s = [bad_round; 3];
        assert!(evaluate_abba_promotion(&[&s, &ok], &cfg).is_err());
    }

    // Round delta overflow: (0 - f64::MAX) + (0 - f64::MAX) = -inf
    let ovf_cfg = PromotionConfig {
        min_rounds_per_session: 2,
        min_sessions: 1,
        min_median_gain: 0.0,
    };
    let ovf = [
        r(f64::MAX, 0.0, 0.0, f64::MAX),
        r(0.0, f64::MAX, f64::MAX, 0.0),
    ];
    assert!(evaluate_abba_promotion(&[&ovf], &ovf_cfg).is_err());

    // Direct median overflow-freedom on extreme finite values
    assert_eq!(median(&mut [-f64::MAX, f64::MAX]), 0.0);
    assert_eq!(median(&mut [f64::MAX, f64::MAX]), f64::MAX);
}

#[test]
fn require_abba_promotion_enforces_verdict() {
    let cfg = PromotionConfig::default();
    let s1 = [r(10.0, 11.0, 11.0, 10.0); 3];
    let s2 = [r(10.0, 13.0, 13.0, 10.0); 3];
    assert_eq!(
        require_abba_promotion(&[&s1, &s2], &cfg).expect("promote"),
        2.0
    );

    let zero = [r(10.0, 10.0, 10.0, 10.0); 3];
    let err_zero = require_abba_promotion(&[&s1, &zero], &cfg).expect_err("zero blocked");
    assert!(err_zero.to_string().contains("RejectedZeroGain"));

    let reg = [r(10.0, 9.0, 9.0, 10.0); 3];
    let err_reg = require_abba_promotion(&[&s1, &reg], &cfg).expect_err("regression blocked");
    assert!(err_reg.to_string().contains("RejectedBelowThreshold"));
}

#[test]
fn orchestrator_promote_candidate_accepts_and_blocks() {
    use super::super::orchestrator::RetrainOrchestrator;
    use super::super::OnlineLearner;

    #[derive(Debug, PartialEq)]
    struct TagModel(&'static str);
    impl OnlineLearner for TagModel {
        fn partial_fit(&mut self, _: &[f64], _: &[f64], _: Option<f64>) -> Result<f64> {
            Ok(0.0)
        }
        fn current_learning_rate(&self) -> f64 {
            0.01
        }
        fn n_samples_seen(&self) -> u64 {
            0
        }
        fn reset(&mut self) {}
    }

    let cfg = PromotionConfig::default();
    let s1 = [r(10.0, 11.0, 11.0, 10.0); 3];
    let s2 = [r(10.0, 13.0, 13.0, 10.0); 3];
    let zero = [r(10.0, 10.0, 10.0, 10.0); 3];
    let reg = [r(10.0, 9.0, 9.0, 10.0); 3];

    let mut orch = RetrainOrchestrator::new(TagModel("incumbent"), 2);
    assert!(orch
        .promote_candidate(TagModel("zero"), &[&s1, &zero], &cfg)
        .is_err());
    assert_eq!(orch.model(), &TagModel("incumbent"));
    assert_eq!(orch.stats().retrain_count, 0);

    assert!(orch
        .promote_candidate(TagModel("reg"), &[&s1, &reg], &cfg)
        .is_err());
    assert_eq!(orch.model(), &TagModel("incumbent"));
    assert_eq!(orch.stats().retrain_count, 0);

    let gain = orch
        .promote_candidate(TagModel("promoted"), &[&s1, &s2], &cfg)
        .expect("promote");
    assert_eq!(gain, 2.0);
    assert_eq!(orch.model(), &TagModel("promoted"));
    assert_eq!(orch.stats().retrain_count, 1);
}
