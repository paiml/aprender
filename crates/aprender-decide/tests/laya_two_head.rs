use aprender_decide::laya::two_head::{
    apply_logit_adjustment, check_frozen_anchor_gate, check_poisoning_rate,
    compute_criteria_sha256, fit_per_class_thresholds, fit_per_family_temperatures, ieee_crc32,
    pack_decide_apr_v2, verify_decide_apr_v2, wilson_lower_bound, AnchorGateInput,
    CalibrationSample, FamilyCalibrationRow, PoisoningRow, TwoHeadError, TwoHeadMetadata,
    APR_FORMAT_VERSION, APR_MAGIC, DECIDE_APR_SCHEMA, DECIDE_APR_SCHEMA_VERSION,
    DEFAULT_MAX_COVERAGE_LOSS, DEFAULT_MAX_POISONING_RATE, DEFAULT_MIN_CLASS_SAMPLES,
    DEFAULT_MIN_FAMILY_SAMPLES, DEFAULT_POISONING_CONF_THRESHOLD, DEFAULT_TARGET_PRECISION,
    WILSON_Z_95,
};
use std::collections::BTreeMap;

fn sample_metadata() -> TwoHeadMetadata {
    let criteria = vec![
        "concept-card".to_string(),
        "code-walkthrough".to_string(),
        "architecture-flow".to_string(),
    ];
    let families = vec!["explainer".to_string(), "technical".to_string()];
    let mut style_to_family = BTreeMap::new();
    style_to_family.insert("concept-card".into(), "explainer".into());
    style_to_family.insert("code-walkthrough".into(), "technical".into());
    style_to_family.insert("architecture-flow".into(), "technical".into());

    let mut family_temperatures = BTreeMap::new();
    family_temperatures.insert("explainer".into(), 1.25);
    family_temperatures.insert("technical".into(), 1.0);

    let criteria_sha256 = compute_criteria_sha256(&criteria);
    TwoHeadMetadata {
        schema: DECIDE_APR_SCHEMA.into(),
        schema_version: DECIDE_APR_SCHEMA_VERSION,
        model_type: "decide".into(),
        method: "laya".into(),
        model_version: "0.1.0-rc1".into(),
        recipe_id: "laya-two-head-v1".into(),
        criteria,
        families,
        style_to_family,
        predicted_styles: vec!["concept-card".into(), "code-walkthrough".into()],
        cold_styles: vec!["architecture-flow".into()],
        thresholds: vec![0.82, 0.88, 1.0],
        family_temperatures,
        class_prior: vec![0.5, 0.35, 0.15],
        logit_adjustment_tau: 1.0,
        criteria_sha256,
        feature_vocab: Some(vec!["has_code".into(), "has_chart".into()]),
        family_weights: Some(vec![vec![0.1, 0.4], vec![0.9, -0.2]]),
        style_weights: Some(vec![vec![0.1, 0.5], vec![1.2, -0.1], vec![0.4, 0.7]]),
    }
}

#[test]
fn wilson_lower_bound_matches_known_values() {
    assert_eq!(wilson_lower_bound(0, 0, WILSON_Z_95), 0.0);
    assert_eq!(wilson_lower_bound(5, 3, WILSON_Z_95), 0.0);
    // 100/100 at z=1.96 gives ~0.9630
    let lb100 = wilson_lower_bound(100, 100, WILSON_Z_95);
    assert!((lb100 - 0.963).abs() < 0.002, "lb100={lb100}");
    // 25/25 at z=1.96 gives ~0.8668 < 0.95
    let lb25 = wilson_lower_bound(25, 25, WILSON_Z_95);
    assert!(lb25 < 0.90 && lb25 > 0.85, "lb25={lb25}");
}

#[test]
fn fit_per_class_thresholds_enforces_cold_floor_and_precision_target() {
    let mut samples = Vec::new();
    // Class 0: 90 samples above 0.85 are 100% correct (Wilson LB(90,90) > 0.959 >= 0.95),
    // plus 20 low-confidence wrong samples at 0.50.
    for _ in 0..90 {
        samples.push(CalibrationSample {
            predicted_class: 0,
            prob: 0.85,
            is_correct: true,
        });
    }
    for _ in 0..20 {
        samples.push(CalibrationSample {
            predicted_class: 0,
            prob: 0.50,
            is_correct: false,
        });
    }
    // Class 1: cold (< 25 samples) -> must fail closed to 1.0 even if all correct.
    for _ in 0..10 {
        samples.push(CalibrationSample {
            predicted_class: 1,
            prob: 0.99,
            is_correct: true,
        });
    }
    // Class 2: 40 samples, 50% accuracy -> never hits 0.95 Wilson LB -> fails closed to 1.0.
    for i in 0..40 {
        samples.push(CalibrationSample {
            predicted_class: 2,
            prob: 0.90,
            is_correct: i % 2 == 0,
        });
    }

    let thresholds = fit_per_class_thresholds(
        3,
        &samples,
        DEFAULT_TARGET_PRECISION,
        DEFAULT_MIN_CLASS_SAMPLES,
    )
    .expect("threshold fit succeeds");
    assert!((thresholds[0] - 0.85).abs() < 1e-6, "t0={}", thresholds[0]);
    assert_eq!(thresholds[1], 1.0, "cold class must default to 1.0");
    assert_eq!(thresholds[2], 1.0, "noisy class must fail closed to 1.0");
}

#[test]
fn logit_adjustment_boosts_rare_classes_and_refuses_invalid_priors() {
    let logits = [1.0_f32, 1.0_f32];
    let priors = [0.9_f32, 0.1_f32];
    let adj = apply_logit_adjustment(&logits, &priors, 1.0).expect("valid adjustment");
    assert!(
        adj[1] > adj[0],
        "rare class must be boosted relative to common class: {adj:?}"
    );
    let err = apply_logit_adjustment(&logits, &[0.0, 1.0], 1.0).unwrap_err();
    assert!(matches!(err, TwoHeadError::InvalidInput(_)));
    let err_tau = apply_logit_adjustment(&logits, &priors, -0.1).unwrap_err();
    assert!(matches!(err_tau, TwoHeadError::InvalidInput(_)));
}

#[test]
fn fit_per_family_temperatures_softens_overconfident_warm_family_and_keeps_cold_at_one() {
    let families = vec!["warm".to_string(), "cold".to_string()];
    let mut rows = Vec::new();
    // 60 overconfident rows for "warm" (80% accurate at huge logits -> optimal T > 1.0)
    for i in 0..60 {
        let target_idx = usize::from(i % 5 == 0);
        rows.push(FamilyCalibrationRow {
            family: "warm".into(),
            logits: vec![6.0, 0.0],
            target_idx,
        });
    }
    // 10 rows for "cold" (< 50) -> stays at 1.0
    for _ in 0..10 {
        rows.push(FamilyCalibrationRow {
            family: "cold".into(),
            logits: vec![6.0, 0.0],
            target_idx: 1,
        });
    }

    let temps = fit_per_family_temperatures(&families, &rows, DEFAULT_MIN_FAMILY_SAMPLES)
        .expect("temperature fit succeeds");
    assert!(
        temps["warm"] > 1.5 && temps["warm"] <= 5.0,
        "overconfident warm family should soften: {}",
        temps["warm"]
    );
    assert_eq!(temps["cold"], 1.0, "cold family must remain at 1.0");
}

#[test]
fn poisoning_detector_blocks_above_five_percent_high_conf_contradictions() {
    let mut rows = Vec::new();
    // 100 high-confidence rows with 6 contradictions -> 6% > 5% -> blocked
    for i in 0..100 {
        rows.push(PoisoningRow {
            chosen_prob: 0.95,
            contradicts_champion: i < 6,
        });
    }
    // Low-confidence contradictions do not count toward high-conf rate
    for _ in 0..50 {
        rows.push(PoisoningRow {
            chosen_prob: 0.60,
            contradicts_champion: true,
        });
    }

    let report = check_poisoning_rate(
        &rows,
        DEFAULT_POISONING_CONF_THRESHOLD,
        DEFAULT_MAX_POISONING_RATE,
    )
    .expect("poisoning check succeeds");
    assert_eq!(report.high_conf_checked, 100);
    assert_eq!(report.contradictions, 6);
    assert!(report.blocked);

    // 4/100 = 4% <= 5% -> allowed
    rows[4].contradicts_champion = false;
    rows[5].contradicts_champion = false;
    let ok_report = check_poisoning_rate(
        &rows,
        DEFAULT_POISONING_CONF_THRESHOLD,
        DEFAULT_MAX_POISONING_RATE,
    )
    .expect("poisoning check succeeds");
    assert!(!ok_report.blocked);
}

#[test]
fn frozen_anchor_gate_blocks_collusion_and_coverage_regression() {
    let collusion = check_frozen_anchor_gate(&AnchorGateInput {
        baseline_anchor_agreement: 0.92,
        candidate_anchor_agreement: 0.89,
        baseline_stage2_rejection: 0.14,
        candidate_stage2_rejection: 0.05,
        baseline_coverage: 40,
        candidate_coverage: 40,
        max_coverage_loss: DEFAULT_MAX_COVERAGE_LOSS,
    })
    .expect("gate runs");
    assert!(!collusion.approved);
    assert!(collusion.reason.contains("anti-collusion"));

    let cov_drop = check_frozen_anchor_gate(&AnchorGateInput {
        baseline_anchor_agreement: 0.92,
        candidate_anchor_agreement: 0.94,
        baseline_stage2_rejection: 0.14,
        candidate_stage2_rejection: 0.12,
        baseline_coverage: 40,
        candidate_coverage: 37,
        max_coverage_loss: DEFAULT_MAX_COVERAGE_LOSS,
    })
    .expect("gate runs");
    assert!(!cov_drop.approved);
    assert!(cov_drop.reason.contains("coverage"));

    let pass = check_frozen_anchor_gate(&AnchorGateInput {
        baseline_anchor_agreement: 0.92,
        candidate_anchor_agreement: 0.93,
        baseline_stage2_rejection: 0.14,
        candidate_stage2_rejection: 0.11,
        baseline_coverage: 40,
        candidate_coverage: 39,
        max_coverage_loss: DEFAULT_MAX_COVERAGE_LOSS,
    })
    .expect("gate runs");
    assert!(pass.approved);
}

#[test]
fn pack_and_verify_decide_apr_v2_roundtrip_and_refusals() {
    assert_eq!(ieee_crc32(b"123456789"), 0xCBF4_3926);

    let meta = sample_metadata();
    let expected_hash = meta.criteria_sha256.clone();
    let bytes = pack_decide_apr_v2(&meta).expect("pack succeeds");

    // Verify exact 16-byte LE wire header
    assert_eq!(&bytes[0..4], APR_MAGIC);
    assert_eq!(
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        APR_FORMAT_VERSION
    );
    let unpacked = verify_decide_apr_v2(&bytes, &expected_hash).expect("verify succeeds");
    assert_eq!(unpacked, meta);

    // Refusal 1: criteria_sha256 mismatch
    let wrong_hash = "0".repeat(64);
    let err = verify_decide_apr_v2(&bytes, &wrong_hash).unwrap_err();
    assert!(matches!(err, TwoHeadError::CriteriaHashMismatch { .. }));

    // Refusal 2: CRC32 bit flip in JSON payload
    let mut tampered = bytes.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    let err_crc = verify_decide_apr_v2(&tampered, &expected_hash).unwrap_err();
    assert!(matches!(err_crc, TwoHeadError::InvalidContainer(_)));

    // Refusal 3: bad magic
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    let err_magic = verify_decide_apr_v2(&bad_magic, &expected_hash).unwrap_err();
    assert!(matches!(err_magic, TwoHeadError::InvalidContainer(_)));

    // Refusal 4: duplicate criteria
    let mut dup = meta;
    dup.criteria[1] = dup.criteria[0].clone();
    let err_dup = pack_decide_apr_v2(&dup).unwrap_err();
    assert!(matches!(err_dup, TwoHeadError::InvalidMetadata(_)));
}

#[test]
fn compute_criteria_sha256_uses_newline_terminated_ids() {
    let ids = vec!["a".to_string(), "b".to_string()];
    let got = compute_criteria_sha256(&ids);
    let single = compute_criteria_sha256(&["a".to_string()]);
    assert_eq!(got.len(), 64);
    assert_ne!(got, single);
    assert_eq!(
        got,
        "911169ddaaf146aff539f58c26c489af3b892dff0fe283c1c264c65ae5aa59a2"
    );
}
