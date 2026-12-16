//! Falsification tests for CRUX Magnitude M-1 (#8150) interleaved A/B resolution verdicts.

use apr_cli::ab_verdict::{
    evaluate_ab, interleaved_round_order, validate_distinct_refs, AbError, AbSample, AbVerdict,
};

#[test]
fn m1_negative_control_same_ref_refused_before_run() {
    let base = [AbSample {
        value: 100.0,
        half_ci: 1.0,
    }];
    let cand = [AbSample {
        value: 100.0,
        half_ci: 1.0,
    }];
    let err = evaluate_ab("decode_tok_s", "main", " main ", &base, &cand, true)
        .expect_err("identical refs must be refused");
    assert_eq!(err, AbError::SameRef("main".to_string()));
    assert_eq!(
        validate_distinct_refs("", "head"),
        Err(AbError::EmptyRef("base"))
    );
    assert_eq!(
        validate_distinct_refs("main", "  "),
        Err(AbError::EmptyRef("candidate"))
    );
}

#[test]
fn m1_negative_control_planted_20pct_regression_is_worse() {
    // Higher is better (decode tok/s): candidate drops 20% from 100 -> 80 tok/s.
    let base = [
        AbSample {
            value: 99.5,
            half_ci: 0.8,
        },
        AbSample {
            value: 100.0,
            half_ci: 0.7,
        },
        AbSample {
            value: 100.5,
            half_ci: 0.9,
        },
    ];
    let cand = [
        AbSample {
            value: 79.6,
            half_ci: 0.8,
        },
        AbSample {
            value: 80.0,
            half_ci: 0.7,
        },
        AbSample {
            value: 80.4,
            half_ci: 0.9,
        },
    ];
    let cmp = evaluate_ab("decode_tok_s", "v0.78.0", "cand-sleep", &base, &cand, true)
        .expect("valid comparison");
    assert_eq!(cmp.verdict, AbVerdict::Worse);
    assert_eq!(cmp.verdict.exit_code(), 1);
    assert!((cmp.delta + 20.0).abs() < 1e-9);
    assert!(cmp.delta.abs() > cmp.combined_noise);
}

#[test]
fn m1_negative_control_same_commit_two_names_is_below_resolution() {
    // Two builds of the same commit under different names with typical 1% run-to-run jitter.
    let base = [
        AbSample {
            value: 99.0,
            half_ci: 0.5,
        },
        AbSample {
            value: 100.0,
            half_ci: 0.5,
        },
        AbSample {
            value: 101.0,
            half_ci: 0.5,
        },
    ];
    let cand = [
        AbSample {
            value: 99.3,
            half_ci: 0.5,
        },
        AbSample {
            value: 100.4,
            half_ci: 0.5,
        },
        AbSample {
            value: 101.3,
            half_ci: 0.5,
        },
    ];
    let cmp = evaluate_ab("decode_tok_s", "build-a", "build-b", &base, &cand, true)
        .expect("valid comparison");
    assert_eq!(cmp.verdict, AbVerdict::BelowResolution);
    assert_eq!(cmp.verdict.exit_code(), 0);
    // Spread is 2.0 on both sides => noise = max(0.5, 1.0) = 1.0 => combined_noise = 2.0 >= |0.4|.
    assert!((cmp.combined_noise - 2.0).abs() < 1e-9);
}

#[test]
fn m1_lower_is_better_latency_improvement_is_better() {
    let base = [
        AbSample {
            value: 50.0,
            half_ci: 0.4,
        },
        AbSample {
            value: 50.5,
            half_ci: 0.4,
        },
        AbSample {
            value: 51.0,
            half_ci: 0.4,
        },
    ];
    let cand = [
        AbSample {
            value: 42.0,
            half_ci: 0.4,
        },
        AbSample {
            value: 42.5,
            half_ci: 0.4,
        },
        AbSample {
            value: 43.0,
            half_ci: 0.4,
        },
    ];
    let cmp = evaluate_ab("ttft_ms", "base", "opt", &base, &cand, false)
        .expect("valid latency comparison");
    assert_eq!(cmp.verdict, AbVerdict::Better);
    assert_eq!(cmp.verdict.exit_code(), 0);
}

#[test]
fn m1_interleaved_round_order_alternates_even_base_odd_candidate() {
    assert_eq!(
        interleaved_round_order(4),
        vec![(0, true), (1, false), (2, true), (3, false)]
    );
}

#[test]
fn m1_refuses_empty_non_finite_and_negative_ci() {
    let ok = [AbSample {
        value: 10.0,
        half_ci: 0.1,
    }];
    assert_eq!(
        evaluate_ab("m", "a", "b", &[], &ok, true),
        Err(AbError::EmptySamples("base"))
    );
    let nan = [AbSample {
        value: f64::NAN,
        half_ci: 0.1,
    }];
    assert_eq!(
        evaluate_ab("m", "a", "b", &nan, &ok, true),
        Err(AbError::NonFiniteSample("base"))
    );
    let neg_ci = [AbSample {
        value: 10.0,
        half_ci: -0.1,
    }];
    assert_eq!(
        evaluate_ab("m", "a", "b", &ok, &neg_ci, true),
        Err(AbError::InvalidHalfCi("candidate"))
    );
}
