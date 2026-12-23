//! Regression tests for #6532 Find 5 (`GRADNORM-cap-not-checked`).
//!
//! Uses Debug formatting on `report.max_exceeds_cap` so these tests compile
//! against both the old `bool` field and the repaired `Option<bool>` field.

use aprender::metrics::grad_norm::{analyze_history, StepRecord};

#[test]
fn find5_unclipped_history_with_cap_reports_none_not_false() {
    let recs = vec![StepRecord {
        step: 0,
        grad_norm: 1e9,
        grad_norm_clipped: None,
        loss: None,
    }];
    let report = analyze_history(&recs, Some(1.0), 0, 10.0);
    let dbg = format!("{:?}", report.max_exceeds_cap);
    assert_eq!(
        dbg, "None",
        "unclipped history with --max-grad-norm must report None (not checked), not false"
    );
}

#[test]
fn find5_partially_clipped_history_below_cap_reports_none() {
    let recs = vec![
        StepRecord {
            step: 0,
            grad_norm: 2.0,
            grad_norm_clipped: Some(0.5),
            loss: None,
        },
        StepRecord {
            step: 1,
            grad_norm: 2.0,
            grad_norm_clipped: None,
            loss: None,
        },
    ];
    let report = analyze_history(&recs, Some(1.0), 0, 10.0);
    let dbg = format!("{:?}", report.max_exceeds_cap);
    assert_eq!(
        dbg, "None",
        "when any record lacks grad_norm_clipped and none exceeded, cap is not fully checked"
    );
}

#[test]
fn find5_no_cap_given_reports_none() {
    let recs = vec![StepRecord {
        step: 0,
        grad_norm: 2.0,
        grad_norm_clipped: Some(1.0),
        loss: None,
    }];
    let report = analyze_history(&recs, None, 0, 10.0);
    assert_eq!(format!("{:?}", report.max_exceeds_cap), "None");
}

#[test]
fn find5_all_clipped_below_cap_reports_some_false_and_violation_reports_some_true() {
    let ok_recs = vec![StepRecord {
        step: 0,
        grad_norm: 2.0,
        grad_norm_clipped: Some(0.9),
        loss: None,
    }];
    let ok_report = analyze_history(&ok_recs, Some(1.0), 0, 10.0);
    assert_eq!(format!("{:?}", ok_report.max_exceeds_cap), "Some(false)");

    let bad_recs = vec![
        StepRecord {
            step: 0,
            grad_norm: 5.0,
            grad_norm_clipped: Some(2.5),
            loss: None,
        },
        StepRecord {
            step: 1,
            grad_norm: 1.0,
            grad_norm_clipped: None,
            loss: None,
        },
    ];
    let bad_report = analyze_history(&bad_recs, Some(1.0), 0, 10.0);
    assert_eq!(format!("{:?}", bad_report.max_exceeds_cap), "Some(true)");
}
