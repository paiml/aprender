use super::*;

fn cal() -> AaCalibration {
    AaCalibration {
        noise_floor_pct: 0.6,
        min_detectable_effect_pct: 0.6,
        sample_count: 6,
    }
}

fn arm(samples: &[f64], sw_power_cap_pct: f64, thermal_throttled: bool) -> ArmTelemetry {
    ArmTelemetry {
        samples: samples.to_vec(),
        clocks_mhz: vec![1950.0; samples.len()],
        sw_power_cap_pct,
        thermal_throttled,
    }
}

#[test]
fn null_aa_stream_returns_no_change() {
    let a = arm(&[100.1, 99.8, 100.3, 99.9, 100.2, 99.7], 5.0, false);
    let b = arm(&[100.0, 100.1, 99.9, 100.2, 99.8, 100.0], 6.0, false);
    let v = evaluate_ab_ba(Some(&cal()), &a, &b, 42);
    assert_eq!(v.outcome, AbOutcome::NoChange);
    assert_eq!(v.confound, ConfoundStatus::Clean);
    assert_eq!(v.exit_code, EXIT_PASS);
}

#[test]
fn missing_aa_returns_exit_2() {
    let a = arm(&[100.0; 6], 0.0, false);
    let b = arm(&[120.0; 6], 0.0, false);
    let v = evaluate_ab_ba(None, &a, &b, 42);
    assert_eq!(v.outcome, AbOutcome::Confounded);
    assert_eq!(v.confound, ConfoundStatus::NeedsAaCalibration);
    assert_eq!(v.exit_code, NEEDS_AA_CALIBRATION);
}

#[test]
fn power_cap_imbalance_triggers_confound() {
    let a = arm(&[100.0; 6], 10.0, false);
    let b = arm(&[115.0; 6], 28.0, false);
    let v = evaluate_ab_ba(Some(&cal()), &a, &b, 42);
    assert_eq!(v.outcome, AbOutcome::Confounded);
    assert_eq!(
        v.confound,
        ConfoundStatus::PowerCapConfound { imbalance_pp: 18.0 }
    );
    assert_eq!(v.exit_code, EXIT_FAIL);
}

#[test]
fn thermal_throttle_triggers_void() {
    let a = arm(&[100.0; 6], 0.0, false);
    let b = arm(&[115.0; 6], 0.0, true);
    let v = evaluate_ab_ba(Some(&cal()), &a, &b, 42);
    assert_eq!(v.outcome, AbOutcome::Confounded);
    assert_eq!(v.confound, ConfoundStatus::VoidThermal);
    assert_eq!(v.exit_code, EXIT_FAIL);
}

#[test]
fn clock_elasticity_clamps_out_of_range_slopes() {
    let (adj_lo, e_lo) = clock_elasticity_adjust(0.10, 1.05, -0.5);
    assert!((e_lo - 0.0).abs() <= 1e-12);
    assert!((adj_lo - 0.10).abs() <= 1e-12);

    let (adj_hi, e_hi) = clock_elasticity_adjust(0.04, 1.04, 2.5);
    assert!((e_hi - 1.0).abs() <= 1e-12);
    assert!(adj_hi.abs() <= 1e-12);

    let (_, e_nan) = clock_elasticity_adjust(0.10, 1.02, f64::NAN);
    assert!((e_nan - 0.0).abs() <= 1e-12);
}

#[test]
fn clear_gain_returns_stat_win_and_is_deterministic() {
    let a = arm(&[100.1, 99.8, 100.4, 100.0, 99.9, 100.2], 40.0, false);
    let b = arm(&[114.2, 113.8, 114.5, 114.1, 113.9, 114.3], 45.0, false);
    let v1 = evaluate_ab_ba(Some(&cal()), &a, &b, 1337);
    let v2 = evaluate_ab_ba(Some(&cal()), &a, &b, 1337);
    assert_eq!(v1, v2);
    assert_eq!(v1.outcome, AbOutcome::StatWin);
    assert_eq!(v1.exit_code, EXIT_PASS);
    assert!((v1.wilcoxon_p - 0.03125).abs() <= 1e-12);
}

#[test]
fn clear_drop_returns_regression() {
    let a = arm(&[100.1, 99.8, 100.4, 100.0, 99.9, 100.2], 0.0, false);
    let b = arm(&[89.5, 89.2, 89.8, 89.4, 89.1, 89.6], 0.0, false);
    let v = evaluate_ab_ba(Some(&cal()), &a, &b, 7);
    assert_eq!(v.outcome, AbOutcome::Regression);
    assert_eq!(v.exit_code, EXIT_FAIL);
}

#[test]
fn nan_inf_negative_and_mismatched_inputs_cannot_bypass_gates() {
    let valid_a = arm(&[100.0; 6], 5.0, false);
    let valid_b = arm(&[115.0; 6], 5.0, false);

    // NaN / out-of-range sw_power_cap_pct must fail closed (never Clean).
    let nan_cap = arm(&[115.0; 6], f64::NAN, false);
    let oob_cap = arm(&[115.0; 6], 120.0, false);
    for bad in [&nan_cap, &oob_cap] {
        let v = evaluate_ab_ba(Some(&cal()), &valid_a, bad, 42);
        assert_eq!(v.outcome, AbOutcome::Confounded);
        assert_eq!(v.exit_code, EXIT_FAIL);
        assert!(matches!(v.confound, ConfoundStatus::InvalidInput { .. }));
    }

    // Negative / NaN calibration thresholds cannot poison StatWin / NoChange.
    let neg_cal = AaCalibration {
        noise_floor_pct: -5.0,
        min_detectable_effect_pct: -5.0,
        sample_count: 6,
    };
    let nan_cal = AaCalibration {
        noise_floor_pct: f64::NAN,
        min_detectable_effect_pct: f64::NAN,
        sample_count: 6,
    };
    for bad_cal in [&neg_cal, &nan_cal] {
        let v = evaluate_ab_ba(Some(bad_cal), &valid_a, &valid_b, 42);
        assert_eq!(v.outcome, AbOutcome::Confounded);
        assert_eq!(v.exit_code, EXIT_FAIL);
        assert!(matches!(v.confound, ConfoundStatus::InvalidInput { .. }));
    }

    // Inf clock and NaN sample must fail closed.
    let mut inf_clk = valid_b.clone();
    inf_clk.clocks_mhz[0] = f64::INFINITY;
    let v_clk = evaluate_ab_ba(Some(&cal()), &valid_a, &inf_clk, 42);
    assert_eq!(v_clk.exit_code, EXIT_FAIL);
    assert!(matches!(
        v_clk.confound,
        ConfoundStatus::InvalidInput { .. }
    ));

    let mut nan_sample = valid_b.clone();
    nan_sample.samples[2] = f64::NAN;
    let v_nan = evaluate_ab_ba(Some(&cal()), &valid_a, &nan_sample, 42);
    assert_eq!(v_nan.exit_code, EXIT_FAIL);
    assert!(matches!(
        v_nan.confound,
        ConfoundStatus::InvalidInput { .. }
    ));

    // Empty samples with Some(cal) must return InvalidInput (exit 1), NOT NeedsAaCalibration (exit 2).
    let empty = arm(&[], 0.0, false);
    let v_empty = evaluate_ab_ba(Some(&cal()), &empty, &empty, 42);
    assert_eq!(v_empty.exit_code, EXIT_FAIL);
    assert!(matches!(
        v_empty.confound,
        ConfoundStatus::InvalidInput { .. }
    ));

    // Mismatched sample lengths must fail closed rather than silently truncating.
    let short = arm(&[100.0; 4], 0.0, false);
    let v_mis = evaluate_ab_ba(Some(&cal()), &short, &valid_b, 42);
    assert_eq!(v_mis.exit_code, EXIT_FAIL);
    assert!(matches!(
        v_mis.confound,
        ConfoundStatus::InvalidInput { .. }
    ));
}

#[test]
fn large_n_ab_ba_and_log_ols_centering_work_accurately() {
    // n = 50 exercises Wilcoxon n > 40 normal approximation end-to-end.
    let a = ArmTelemetry {
        samples: (0..50).map(|i| 100.0 + (i as f64) * 0.05).collect(),
        clocks_mhz: (0..50).map(|i| 1800.0 + (i as f64) * 5.0).collect(),
        sw_power_cap_pct: 5.0,
        thermal_throttled: false,
    };
    let b = ArmTelemetry {
        samples: a.samples.iter().map(|s| s * 1.12).collect(),
        clocks_mhz: a.clocks_mhz.clone(),
        sw_power_cap_pct: 6.0,
        thermal_throttled: false,
    };
    let v = evaluate_ab_ba(Some(&cal()), &a, &b, 99);
    assert_eq!(v.outcome, AbOutcome::StatWin);
    assert_eq!(v.exit_code, EXIT_PASS);
    assert!(v.wilcoxon_p < 1e-6);
}

#[test]
fn zero_negative_and_overflow_samples_fail_closed() {
    let zero_a = arm(&[0.0; 6], 0.0, false);
    let pos_b = arm(&[100.0; 6], 0.0, false);
    let v_zero = evaluate_ab_ba(Some(&cal()), &zero_a, &pos_b, 42);
    assert_eq!(v_zero.exit_code, EXIT_FAIL);
    assert!(matches!(
        v_zero.confound,
        ConfoundStatus::InvalidInput { .. }
    ));

    let neg_a = arm(&[-100.0; 6], 0.0, false);
    let neg_b = arm(&[-120.0; 6], 0.0, false);
    let v_neg = evaluate_ab_ba(Some(&cal()), &neg_a, &neg_b, 42);
    assert_eq!(v_neg.exit_code, EXIT_FAIL);
    assert!(matches!(
        v_neg.confound,
        ConfoundStatus::InvalidInput { .. }
    ));

    let tiny_a = arm(&[1e-14; 6], 0.0, false);
    let huge_b = arm(&[1e295; 6], 0.0, false);
    let v_ovf = evaluate_ab_ba(Some(&cal()), &tiny_a, &huge_b, 42);
    assert_eq!(v_ovf.exit_code, EXIT_FAIL);
    assert!(matches!(
        v_ovf.confound,
        ConfoundStatus::InvalidInput { .. }
    ));
}
