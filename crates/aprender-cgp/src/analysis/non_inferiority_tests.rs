use super::*;

#[test]
fn miller_se_matches_closed_form() {
    let p = PairedOutcomes {
        both_pass: 350,
        a_only: 3,
        b_only: 5,
        both_fail: 42,
    };
    let n = 400.0_f64;
    let b = 5.0_f64;
    let c = 3.0_f64;
    let expected_se = ((b + c) - (b - c).powi(2) / n).sqrt() / n;
    let actual_se = p.discordant_se().expect("valid n=400");
    assert!((actual_se - expected_se).abs() <= 1e-12);

    let rep = p.evaluate(1.0).expect("valid margin");
    assert_eq!(rep.n, 400);
    assert_eq!(rep.verdict, NonInferiorityVerdict::NonInferior);
    assert!(rep.ci95_low_pp >= -1.0);
}

#[test]
fn paired_outcomes_detects_inferior_and_inconclusive() {
    let inferior = PairedOutcomes {
        both_pass: 300,
        a_only: 30,
        b_only: 2,
        both_fail: 68,
    };
    assert_eq!(
        inferior.evaluate(1.0).expect("valid").verdict,
        NonInferiorityVerdict::Inferior
    );

    let inconclusive = PairedOutcomes {
        both_pass: 70,
        a_only: 6,
        b_only: 5,
        both_fail: 19,
    };
    assert_eq!(
        inconclusive.evaluate(1.0).expect("valid").verdict,
        NonInferiorityVerdict::Inconclusive
    );
}

#[test]
fn paired_outcomes_guards_overflow_and_tiny_zero_discordant_sample() {
    let overflow = PairedOutcomes {
        both_pass: u64::MAX,
        a_only: 1,
        b_only: 0,
        both_fail: 0,
    };
    assert!(overflow.checked_total().is_err());
    assert!(overflow.discordant_se().is_err());
    assert!(overflow.evaluate(1.0).is_err());
    assert_eq!(overflow.total(), u64::MAX);

    let tiny = PairedOutcomes {
        both_pass: 0,
        a_only: 0,
        b_only: 0,
        both_fail: 1,
    };
    assert_eq!(
        tiny.evaluate(1.0).expect("valid").verdict,
        NonInferiorityVerdict::Inconclusive
    );
}

#[test]
fn speculative_identity_and_nonpositive_step_error() {
    let base = SpeculativeDecomp::new(3.2, 16.0).expect("valid base");
    assert!((base.tps - 200.0).abs() <= 1e-12);

    let cand = SpeculativeDecomp::new(4.0, 10.0).expect("valid cand");
    assert!((cand.tps - 400.0).abs() <= 1e-12);

    let attr = base.attribute_speedup(&cand).expect("valid attribution");
    assert!((attr.total_speedup - 2.0).abs() <= 1e-12);
    assert!((attr.tau_factor * attr.step_latency_factor - attr.total_speedup).abs() <= 1e-12);
    assert!((attr.tau_share_pct + attr.step_latency_share_pct - 100.0).abs() <= 1e-12);

    assert!(SpeculativeDecomp::new(3.2, 0.0).is_err());
    assert!(SpeculativeDecomp::new(3.2, -1.5).is_err());
    assert!(SpeculativeDecomp::new(0.0, 10.0).is_err());
}

#[test]
fn speculative_decomp_rejects_nan_inf_and_overflow_underflow() {
    // Overflow to +Inf and underflow to 0.0 in new()
    assert!(SpeculativeDecomp::new(1e306, 1e-5).is_err());
    assert!(SpeculativeDecomp::new(1e-320, 1e10).is_err());

    let valid = SpeculativeDecomp::new(3.2, 16.0).expect("valid");
    let bad_nan_tps = SpeculativeDecomp {
        tau_accepted: 3.2,
        t_step_ms: 16.0,
        tps: f64::NAN,
    };
    let bad_inf_tps = SpeculativeDecomp {
        tau_accepted: 3.2,
        t_step_ms: 16.0,
        tps: f64::INFINITY,
    };
    let bad_neg_tau = SpeculativeDecomp {
        tau_accepted: -1.0,
        t_step_ms: 16.0,
        tps: 200.0,
    };
    let bad_zero_step = SpeculativeDecomp {
        tau_accepted: 3.2,
        t_step_ms: 0.0,
        tps: 200.0,
    };
    assert!(valid.attribute_speedup(&bad_nan_tps).is_err());
    assert!(valid.attribute_speedup(&bad_inf_tps).is_err());
    assert!(valid.attribute_speedup(&bad_neg_tau).is_err());
    assert!(valid.attribute_speedup(&bad_zero_step).is_err());
    assert!(bad_nan_tps.attribute_speedup(&valid).is_err());
}
