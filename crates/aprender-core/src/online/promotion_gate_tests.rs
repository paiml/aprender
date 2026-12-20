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
            min_median_gain: 0.0,
        }
    );

    let aa = [r(0.1, 0.1, 0.2, 0.2); 3];
    assert_eq!(
        evaluate_abba_promotion(&[&aa, &aa], &cfg).expect("valid"),
        PromotionVerdict::RejectedZeroGain
    );

    let drift = [r(100.0, 110.0, 120.0, 130.0); 3];
    assert_eq!(
        evaluate_abba_promotion(&[&drift, &drift], &cfg).expect("valid"),
        PromotionVerdict::RejectedZeroGain
    );
}

#[test]
fn promote_and_cross_session_replication_boundaries() {
    let cfg = PromotionConfig::default();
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

    let s3 = [r(10.0, 14.0, 14.0, 10.0); 3];
    assert_eq!(
        evaluate_abba_promotion(&[&s1, &s2, &s3], &cfg).expect("ok"),
        PromotionVerdict::Promote { median_gain: 4.0 }
    );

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
    let single_cfg = PromotionConfig {
        min_rounds_per_session: 2,
        min_sessions: 1,
        min_median_gain: 0.0,
    };
    assert_eq!(
        evaluate_abba_promotion(&[&e1], &single_cfg).expect("single session promote"),
        PromotionVerdict::Promote { median_gain: 2.0 }
    );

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

    assert!(evaluate_abba_promotion(&[], &cfg).is_err());
    assert!(evaluate_abba_promotion(&[&ok], &cfg).is_err());
    assert!(evaluate_abba_promotion(&[&[], &[]], &cfg).is_err());
    assert!(evaluate_abba_promotion(&[&ok[..2], &ok[..2]], &cfg).is_err());
    assert!(evaluate_abba_promotion(&[&ok, &ok[..2]], &cfg).is_err());

    for bad_round in [
        r(f64::NAN, 1.0, 1.0, 1.0),
        r(1.0, f64::INFINITY, 1.0, 1.0),
        r(1.0, 1.0, f64::NEG_INFINITY, 1.0),
        r(1.0, 1.0, 1.0, f64::NAN),
        r(-f64::MAX, f64::MAX, 0.0, 0.0),
    ] {
        let s = [bad_round; 3];
        assert!(evaluate_abba_promotion(&[&s, &ok], &cfg).is_err());
    }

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
fn orchestrator_observe_and_force_retrain_enforces_abba_gate() {
    use super::super::drift::{DriftDetector, DriftStats, DriftStatus};
    use super::super::orchestrator::{ObserveResult, RetrainConfig, RetrainOrchestrator};
    use super::super::OnlineLearner;

    #[derive(Debug, Default)]
    struct SpyModel {
        reset_count: u64,
        fit_count: u64,
    }
    impl OnlineLearner for SpyModel {
        fn partial_fit(&mut self, _: &[f64], _: &[f64], _: Option<f64>) -> Result<f64> {
            self.fit_count += 1;
            Ok(0.0)
        }
        fn current_learning_rate(&self) -> f64 {
            0.01
        }
        fn n_samples_seen(&self) -> u64 {
            self.fit_count
        }
        fn reset(&mut self) {
            self.reset_count += 1;
        }
    }

    #[derive(Debug)]
    struct AlwaysDrift;
    impl DriftDetector for AlwaysDrift {
        fn add_element(&mut self, _: bool) {}
        fn detected_change(&self) -> DriftStatus {
            DriftStatus::Drift
        }
        fn reset(&mut self) {}
        fn stats(&self) -> DriftStats {
            DriftStats {
                n_samples: 1,
                error_rate: 1.0,
                min_error_rate: 0.0,
                std_dev: 0.0,
                status: DriftStatus::Drift,
            }
        }
    }

    let config = RetrainConfig {
        min_samples: 1,
        incremental_updates: false,
        curriculum_learning: false,
        retrain_epochs: 1,
        promotion_gate: Some(PromotionConfig::default()),
        ..Default::default()
    };
    let mut orch = RetrainOrchestrator::with_config(SpyModel::default(), AlwaysDrift, 2, config);

    let s1 = vec![r(10.0, 11.0, 11.0, 10.0); 3];
    let s2 = vec![r(10.0, 13.0, 13.0, 10.0); 3];
    let zero = vec![r(10.0, 10.0, 10.0, 10.0); 3];
    let reg = vec![r(10.0, 9.0, 9.0, 10.0); 3];

    // 1. observe() triggers drift -> retrain() with zero-gain sessions -> blocked, no reset, no retrain_count++
    orch.record_abba_session(s1.clone());
    orch.record_abba_session(zero);
    let err1 = orch
        .observe(&[1.0, 2.0], &[1.0], &[0.0])
        .expect_err("zero-gain blocked");
    assert!(err1.to_string().contains("RejectedZeroGain"));
    assert_eq!(orch.model().reset_count, 0);
    assert_eq!(orch.model().fit_count, 0);
    assert_eq!(orch.stats().retrain_count, 0);

    // 2. force_retrain() with regressed session -> blocked, no reset, no retrain_count++
    orch.record_abba_session(s1.clone());
    orch.record_abba_session(reg);
    let err2 = orch.force_retrain().expect_err("regression blocked");
    assert!(err2.to_string().contains("RejectedBelowThreshold"));
    assert_eq!(orch.model().reset_count, 0);
    assert_eq!(orch.stats().retrain_count, 0);

    // 3. observe() with passing cross-session ABBA evidence -> retrain succeeds
    orch.record_abba_session(s1);
    orch.record_abba_session(s2);
    assert_eq!(
        orch.observe(&[3.0, 4.0], &[2.0], &[0.0])
            .expect("retrained"),
        ObserveResult::Retrained
    );
    assert_eq!(orch.model().reset_count, 1);
    assert_eq!(orch.stats().retrain_count, 1);

    // 4. Subsequent observe() without fresh ABBA evidence fails closed (sessions were consumed)
    let err3 = orch
        .observe(&[5.0, 6.0], &[3.0], &[0.0])
        .expect_err("empty sessions blocked");
    assert!(err3.to_string().contains("sessions>=min_sessions"));
    assert_eq!(orch.model().reset_count, 1);
    assert_eq!(orch.stats().retrain_count, 1);
    // And force_retrain() with buffered sample but no ABBA evidence also fails closed
    let err4 = orch
        .force_retrain()
        .expect_err("force_retrain without evidence blocked");
    assert!(err4.to_string().contains("sessions>=min_sessions"));
    assert_eq!(orch.model().reset_count, 1);
    assert_eq!(orch.stats().retrain_count, 1);

    // 5. Default RetrainOrchestrator::new() enables the ABBA gate by default (fail-closed)
    let mut default_orch = RetrainOrchestrator::new(SpyModel::default(), 2);
    assert_eq!(
        default_orch.config().promotion_gate,
        Some(PromotionConfig::default())
    );
    default_orch
        .observe(&[1.0, 2.0], &[1.0], &[1.0])
        .expect("stable observe");
    let err_default = default_orch
        .force_retrain()
        .expect_err("default config must fail closed without ABBA evidence");
    assert!(err_default.to_string().contains("sessions>=min_sessions"));
    assert_eq!(default_orch.model().reset_count, 0);
    assert_eq!(default_orch.stats().retrain_count, 0);

    // 6. OrchestratorBuilder::promotion_gate sets Some(gate)
    let built = super::super::orchestrator::OrchestratorBuilder::new(SpyModel::default(), 2)
        .promotion_gate(PromotionConfig::default())
        .build();
    assert_eq!(
        built.config().promotion_gate,
        Some(PromotionConfig::default())
    );
}
