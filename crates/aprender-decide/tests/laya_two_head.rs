use aprender_decide::laya::two_head::{
    apply_logit_adjustment, check_frozen_anchor_gate, check_poisoning_rate,
    compute_criteria_sha256, fit_per_class_thresholds, fit_per_family_temperatures, ieee_crc32,
    pack_decide_apr_v2, verify_decide_apr_v2, wilson_lower_bound, AnchorGateInput,
    CalibrationSample, FamilyCalibrationRow, PoisoningRow, TwoHeadError, TwoHeadMetadata,
    APR_FORMAT_VERSION, APR_MAGIC, DECIDE_APR_SCHEMA, DECIDE_APR_SCHEMA_VERSION,
    DEFAULT_MAX_COVERAGE_LOSS, DEFAULT_MAX_POISONING_RATE, DEFAULT_MIN_CLASS_SAMPLES,
    DEFAULT_MIN_FAMILY_SAMPLES, DEFAULT_MIN_POISONING_EVIDENCE, DEFAULT_POISONING_CONF_THRESHOLD,
    DEFAULT_TARGET_PRECISION, WILSON_Z_95,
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
    // Low-confidence non-contradicting rows keep overall rate <= 5% once high-conf drops to 4
    for _ in 0..50 {
        rows.push(PoisoningRow {
            chosen_prob: 0.60,
            contradicts_champion: false,
        });
    }

    let report = check_poisoning_rate(
        &rows,
        DEFAULT_POISONING_CONF_THRESHOLD,
        DEFAULT_MAX_POISONING_RATE,
        DEFAULT_MIN_POISONING_EVIDENCE,
    )
    .expect("poisoning check succeeds");
    assert_eq!(report.high_conf_checked, 100);
    assert_eq!(report.contradictions, 6);
    assert!(report.blocked);

    // 4/100 = 4% <= 5% high-conf AND 4/150 = 2.67% <= 5% overall -> allowed
    rows[4].contradicts_champion = false;
    rows[5].contradicts_champion = false;
    let ok_report = check_poisoning_rate(
        &rows,
        DEFAULT_POISONING_CONF_THRESHOLD,
        DEFAULT_MAX_POISONING_RATE,
        DEFAULT_MIN_POISONING_EVIDENCE,
    )
    .expect("poisoning check succeeds");
    assert!(!ok_report.blocked);

    // F4: zero high-confidence evidence MUST fail closed (blocked = true)
    let zero_ev = check_poisoning_rate(
        &[PoisoningRow {
            chosen_prob: 0.50,
            contradicts_champion: false,
        }],
        DEFAULT_POISONING_CONF_THRESHOLD,
        DEFAULT_MAX_POISONING_RATE,
        DEFAULT_MIN_POISONING_EVIDENCE,
    )
    .expect("zero-evidence check succeeds");
    assert_eq!(zero_ev.high_conf_checked, 0);
    assert!(zero_ev.blocked, "zero high-conf evidence must fail closed");

    // F4: overall contradiction rate > max_contradiction_rate blocks even if high-conf is clean
    let mut overall_bad = Vec::new();
    for _ in 0..25 {
        overall_bad.push(PoisoningRow {
            chosen_prob: 0.95,
            contradicts_champion: false,
        });
    }
    for _ in 0..25 {
        overall_bad.push(PoisoningRow {
            chosen_prob: 0.50,
            contradicts_champion: true,
        });
    }
    let overall_report = check_poisoning_rate(
        &overall_bad,
        DEFAULT_POISONING_CONF_THRESHOLD,
        DEFAULT_MAX_POISONING_RATE,
        DEFAULT_MIN_POISONING_EVIDENCE,
    )
    .expect("overall check succeeds");
    assert_eq!(overall_report.contradictions, 0);
    assert_eq!(overall_report.total_contradictions, 25);
    assert!(
        overall_report.blocked,
        "high overall contradiction rate must fail closed"
    );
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
    let mut dup = meta.clone();
    dup.criteria[1] = dup.criteria[0].clone();
    let err_dup = pack_decide_apr_v2(&dup).unwrap_err();
    assert!(matches!(err_dup, TwoHeadError::InvalidMetadata(_)));

    // Refusal 5 (F1): swapped criteria order with original criteria_sha256 rejected on pack & verify
    let mut swapped = meta.clone();
    swapped.criteria.swap(0, 1);
    let err_swap = pack_decide_apr_v2(&swapped).unwrap_err();
    assert!(matches!(
        err_swap,
        TwoHeadError::CriteriaHashMismatch { .. }
    ));

    // Refusal 6 (F3): control character (\n) in criterion ID rejected
    let mut bad_ctrl = meta.clone();
    bad_ctrl.criteria[0] = "concept\ncard".into();
    bad_ctrl.criteria_sha256 = compute_criteria_sha256(&bad_ctrl.criteria);
    let err_ctrl = pack_decide_apr_v2(&bad_ctrl).unwrap_err();
    assert!(matches!(err_ctrl, TwoHeadError::InvalidMetadata(_)));

    // Refusal 7 (F5): trailing bytes appended after valid payload rejected
    let mut with_trailing = bytes.clone();
    with_trailing.extend_from_slice(b"EXTRA");
    let err_trail = verify_decide_apr_v2(&with_trailing, &expected_hash).unwrap_err();
    assert!(matches!(err_trail, TwoHeadError::InvalidContainer(_)));

    // Refusal 8 (F6): overlapping predicted_styles / cold_styles rejected
    let mut overlap = meta.clone();
    overlap.cold_styles.push("concept-card".into());
    let err_overlap = pack_decide_apr_v2(&overlap).unwrap_err();
    assert!(matches!(err_overlap, TwoHeadError::InvalidMetadata(_)));

    // Refusal 9 (F6): cold style with threshold < 1.0 rejected
    let mut bad_cold_thresh = meta.clone();
    bad_cold_thresh.thresholds[2] = 0.75;
    let err_cold_t = pack_decide_apr_v2(&bad_cold_thresh).unwrap_err();
    assert!(matches!(err_cold_t, TwoHeadError::InvalidMetadata(_)));

    // Refusal 10 (F6): non-finite or mismatched-shape weight matrix rejected
    let mut bad_weights = meta.clone();
    bad_weights.family_weights = Some(vec![vec![f32::NAN, 0.4], vec![0.9, -0.2]]);
    let err_nan_w = pack_decide_apr_v2(&bad_weights).unwrap_err();
    assert!(matches!(err_nan_w, TwoHeadError::InvalidMetadata(_)));

    let mut bad_shape = meta;
    bad_shape.style_weights = Some(vec![vec![0.1]]);
    let err_shape = pack_decide_apr_v2(&bad_shape).unwrap_err();
    assert!(matches!(err_shape, TwoHeadError::InvalidMetadata(_)));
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

#[test]
fn b1_exact_f64_log_softmax_temperature_scaling_unimodal_on_large_logits() {
    // Counterexample that previously broke unimodality under f32 softmax + 1e-12 clamp
    // and converged to T=0.5 instead of TEMP_MAX=5.0.
    let families = vec!["overconf".to_string()];
    let mut rows = Vec::new();
    for _ in 0..49 {
        rows.push(FamilyCalibrationRow {
            family: "overconf".into(),
            logits: vec![100.0, 0.0],
            target_idx: 1,
        });
    }
    rows.push(FamilyCalibrationRow {
        family: "overconf".into(),
        logits: vec![1.0, 0.0],
        target_idx: 0,
    });

    let temps = fit_per_family_temperatures(&families, &rows, 10).expect("fit succeeds");
    assert!(
        temps["overconf"] >= 4.9 && temps["overconf"] <= 5.0,
        "must soften toward TEMP_MAX=5.0, got {}",
        temps["overconf"]
    );

    // Large finite f32 logits must remain finite (no NaN swallowing)
    let huge_rows = vec![
        FamilyCalibrationRow {
            family: "overconf".into(),
            logits: vec![2e38, 0.0],
            target_idx: 1,
        };
        10
    ];
    let huge_temps = fit_per_family_temperatures(&families, &huge_rows, 5).expect("huge logits ok");
    assert!(huge_temps["overconf"].is_finite());
    assert!(huge_temps["overconf"] >= 4.9);

    // Constant logits return neutral 1.0 instead of biasing to TEMP_MAX=5.0
    let const_rows = vec![
        FamilyCalibrationRow {
            family: "overconf".into(),
            logits: vec![2.0, 2.0],
            target_idx: 0,
        };
        10
    ];
    let const_temps =
        fit_per_family_temperatures(&families, &const_rows, 5).expect("const logits ok");
    assert_eq!(const_temps["overconf"], 1.0);

    // min_samples==0, 1-class logits, and unknown row family are rejected
    assert!(matches!(
        fit_per_family_temperatures(&families, &const_rows, 0),
        Err(TwoHeadError::InvalidInput(_))
    ));
    let one_class = vec![FamilyCalibrationRow {
        family: "overconf".into(),
        logits: vec![1.0],
        target_idx: 0,
    }];
    assert!(matches!(
        fit_per_family_temperatures(&families, &one_class, 1),
        Err(TwoHeadError::InvalidInput(_))
    ));
    let unknown_fam = vec![FamilyCalibrationRow {
        family: "typo".into(),
        logits: vec![1.0, 0.0],
        target_idx: 0,
    }];
    assert!(matches!(
        fit_per_family_temperatures(&families, &unknown_fam, 1),
        Err(TwoHeadError::InvalidInput(_))
    ));
}

#[test]
fn b2_logit_adjustment_rejects_prior_above_one_and_f32_overflow() {
    assert!(matches!(
        apply_logit_adjustment(&[1.0, 0.0], &[1.5, 0.5], 1.0),
        Err(TwoHeadError::InvalidInput(_))
    ));
    assert!(matches!(
        apply_logit_adjustment(&[1.0, 0.0], &[1e38, 0.5], 1.0),
        Err(TwoHeadError::InvalidInput(_))
    ));
    assert!(matches!(
        apply_logit_adjustment(&[3e38, 0.0], &[0.1, 0.9], 1e38),
        Err(TwoHeadError::InvalidInput(_))
    ));
    assert!(matches!(
        apply_logit_adjustment(&[0.0, 0.0], &[1e-10, 0.9], 1e38),
        Err(TwoHeadError::InvalidInput(_))
    ));
}

#[test]
fn b3_metadata_rejects_extra_keys_control_chars_and_bounds() {
    let meta = sample_metadata();

    // Extra ghost:NaN and ghost:-5.0 keys in family_temperatures
    let mut ghost_nan = meta.clone();
    ghost_nan
        .family_temperatures
        .insert("ghost".into(), f32::NAN);
    assert!(matches!(
        pack_decide_apr_v2(&ghost_nan),
        Err(TwoHeadError::InvalidMetadata(_))
    ));

    let mut ghost_neg = meta.clone();
    ghost_neg.family_temperatures.insert("ghost".into(), -5.0);
    assert!(matches!(
        pack_decide_apr_v2(&ghost_neg),
        Err(TwoHeadError::InvalidMetadata(_))
    ));

    // Extra orphan key in style_to_family
    let mut extra_style = meta.clone();
    extra_style
        .style_to_family
        .insert("orphan-style".into(), "nonexistent".into());
    assert!(matches!(
        pack_decide_apr_v2(&extra_style),
        Err(TwoHeadError::InvalidMetadata(_))
    ));

    // Control-char family and feature_vocab entries rejected
    let mut ctrl_fam = meta.clone();
    ctrl_fam.families[0] = "expl\nainer".into();
    ctrl_fam
        .style_to_family
        .insert("concept-card".into(), "expl\nainer".into());
    ctrl_fam.family_temperatures.remove("explainer");
    ctrl_fam
        .family_temperatures
        .insert("expl\nainer".into(), 1.0);
    assert!(matches!(
        pack_decide_apr_v2(&ctrl_fam),
        Err(TwoHeadError::InvalidMetadata(_))
    ));

    let mut ctrl_vocab = meta.clone();
    ctrl_vocab.feature_vocab = Some(vec!["has\ncode".into(), "has_chart".into()]);
    assert!(matches!(
        pack_decide_apr_v2(&ctrl_vocab),
        Err(TwoHeadError::InvalidMetadata(_))
    ));

    // class_prior >= 1.0 rejected even if sum within 1e-2
    let mut bad_prior = meta.clone();
    bad_prior.criteria = vec!["a".into(), "b".into()];
    bad_prior.criteria_sha256 = compute_criteria_sha256(&bad_prior.criteria);
    bad_prior.style_to_family.clear();
    bad_prior
        .style_to_family
        .insert("a".into(), "explainer".into());
    bad_prior
        .style_to_family
        .insert("b".into(), "technical".into());
    bad_prior.predicted_styles = vec!["a".into(), "b".into()];
    bad_prior.cold_styles.clear();
    bad_prior.thresholds = vec![0.9, 0.9];
    bad_prior.class_prior = vec![1.005, 0.004];
    bad_prior.style_weights = None;
    assert!(matches!(
        pack_decide_apr_v2(&bad_prior),
        Err(TwoHeadError::InvalidMetadata(_))
    ));

    // Cold style threshold 1.0 - f32::EPSILON rejected (exact 1.0 required)
    let mut near_one = meta;
    near_one.thresholds[2] = 1.0_f32 - f32::EPSILON;
    assert!(matches!(
        pack_decide_apr_v2(&near_one),
        Err(TwoHeadError::InvalidMetadata(_))
    ));
}

#[test]
fn b4_wilson_and_container_and_poisoning_edge_cases() {
    // B4: huge finite z > sqrt(f64::MAX) returns 0.0 (never NaN)
    let lb_huge = wilson_lower_bound(10, 10, 1e200);
    assert!(lb_huge.is_finite() && lb_huge == 0.0, "lb_huge={lb_huge}");
    assert_eq!(wilson_lower_bound(10, 10, -1.0), 0.0);
    assert_eq!(wilson_lower_bound(10, 10, f64::NAN), 0.0);

    // -0.0 and +0.0 tie group parity in fit_per_class_thresholds
    let mut neg_zero_samples = Vec::new();
    for _ in 0..50 {
        neg_zero_samples.push(CalibrationSample {
            predicted_class: 0,
            prob: -0.0_f32,
            is_correct: true,
        });
        neg_zero_samples.push(CalibrationSample {
            predicted_class: 0,
            prob: 0.0_f32,
            is_correct: false,
        });
    }
    let t = fit_per_class_thresholds(1, &neg_zero_samples, 0.95, 25).expect("fit ok");
    assert_eq!(t[0], 1.0, "-0.0 and +0.0 must be grouped together");

    // verify_decide_apr_v2 container refusals: truncated, zero-len, oversized, unknown JSON field
    let expected = "0".repeat(64);
    assert!(matches!(
        verify_decide_apr_v2(&[0u8; 8], &expected),
        Err(TwoHeadError::InvalidContainer(_))
    ));
    let mut zero_len = Vec::new();
    zero_len.extend_from_slice(APR_MAGIC);
    zero_len.extend_from_slice(&APR_FORMAT_VERSION.to_le_bytes());
    zero_len.extend_from_slice(&0u32.to_le_bytes());
    zero_len.extend_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        verify_decide_apr_v2(&zero_len, &expected),
        Err(TwoHeadError::InvalidContainer(_))
    ));
    let mut huge_len = Vec::new();
    huge_len.extend_from_slice(APR_MAGIC);
    huge_len.extend_from_slice(&APR_FORMAT_VERSION.to_le_bytes());
    huge_len.extend_from_slice(&2_000_000u32.to_le_bytes());
    huge_len.extend_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        verify_decide_apr_v2(&huge_len, &expected),
        Err(TwoHeadError::InvalidContainer(_))
    ));
    let unknown_json = br#"{"schema":"decide-apr-v1","bogus_field":1}"#;
    let mut bad_json_container = Vec::new();
    bad_json_container.extend_from_slice(APR_MAGIC);
    bad_json_container.extend_from_slice(&APR_FORMAT_VERSION.to_le_bytes());
    bad_json_container.extend_from_slice(&(unknown_json.len() as u32).to_le_bytes());
    bad_json_container.extend_from_slice(&ieee_crc32(unknown_json).to_le_bytes());
    bad_json_container.extend_from_slice(unknown_json);
    assert!(matches!(
        verify_decide_apr_v2(&bad_json_container, &expected),
        Err(TwoHeadError::InvalidMetadata(_))
    ));

    // check_poisoning_rate edge cases: empty slice blocked, min_evidence==0 err, NaN prob err
    let empty_rep = check_poisoning_rate(&[], 0.9, 0.05, 20).expect("empty ok");
    assert!(empty_rep.blocked);
    assert!(matches!(
        check_poisoning_rate(&[], 0.9, 0.05, 0),
        Err(TwoHeadError::InvalidInput(_))
    ));
    assert!(matches!(
        check_poisoning_rate(
            &[PoisoningRow {
                chosen_prob: f32::NAN,
                contradicts_champion: false,
            }],
            0.9,
            0.05,
            1
        ),
        Err(TwoHeadError::InvalidInput(_))
    ));
}

#[test]
fn b1_r4_confident_correct_families_converge_to_temp_min_without_cancellation() {
    let families = vec!["confident".to_string()];
    let cases: &[(&str, Vec<f32>)] = &[
        ("[60, 0]", vec![60.0_f32, 0.0_f32]),
        ("[100, 0]", vec![100.0_f32, 0.0_f32]),
        ("[200, 0]", vec![200.0_f32, 0.0_f32]),
        ("[1e9, 1e9 - 128]", vec![1e9_f32, 1e9_f32 - 128.0_f32]),
    ];

    for (label, logits) in cases {
        let rows = vec![
            FamilyCalibrationRow {
                family: "confident".into(),
                logits: logits.clone(),
                target_idx: 0,
            };
            10
        ];
        let temps = fit_per_family_temperatures(&families, &rows, 5).expect("fit succeeds");
        let t = temps["confident"];
        assert!(
            (0.5..0.55).contains(&t),
            "100%-correct confident case {label} must converge near TEMP_MIN=0.5, got {t}"
        );
    }

    // Constant logits still return neutral 1.0 even with <= tie-breaking
    let const_rows = vec![
        FamilyCalibrationRow {
            family: "confident".into(),
            logits: vec![1e9_f32, 1e9_f32],
            target_idx: 0,
        };
        10
    ];
    let const_temps = fit_per_family_temperatures(&families, &const_rows, 5).expect("const ok");
    assert_eq!(const_temps["confident"], 1.0);

    // Minor nits: fit_per_class_thresholds rejects min_samples == 0,
    // and metadata rejects empty/control-char model_version and recipe_id.
    assert!(matches!(
        fit_per_class_thresholds(1, &[], 0.95, 0),
        Err(TwoHeadError::InvalidInput(_))
    ));
    let mut bad_ver = sample_metadata();
    bad_ver.model_version = "0.1.0\n".into();
    assert!(matches!(
        pack_decide_apr_v2(&bad_ver),
        Err(TwoHeadError::InvalidMetadata(_))
    ));
    let mut bad_recipe = sample_metadata();
    bad_recipe.recipe_id = "   ".into();
    assert!(matches!(
        pack_decide_apr_v2(&bad_recipe),
        Err(TwoHeadError::InvalidMetadata(_))
    ));
}
