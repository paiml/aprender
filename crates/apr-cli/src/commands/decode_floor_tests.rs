//! Falsification tests for CRUX Magnitude M-4 (#8150) decode-floor ledger.

use crate::decode_floor::{evaluate_decode_floor, rank_decode_floor_rows};

#[test]
fn m4_negative_control_fraction_above_100pct_is_measurement_error() {
    // 2.0 GB model on 1000 GB/s GPU => floor is 2.0 ms.
    // Measured 1.5 ms => 133.3% of physical bandwidth => MUST be flagged as measurement_error.
    let row = evaluate_decode_floor("rtx4090-qwen35-2b", 2_000_000_000, 1000.0, 1.5)
        .expect("valid inputs");
    assert!(row.fraction_pct > 100.0);
    assert!(row.measurement_error);
    assert!(row.gap_ms < 0.0);
}

#[test]
fn m4_valid_decode_cell_computes_floor_fraction_and_gap() {
    // 2.0 GB model on 1000 GB/s GPU => floor is 2.0 ms; measured 4.0 ms => 50% efficiency, 2.0 ms gap.
    let row = evaluate_decode_floor("rtx4090-qwen35-2b", 2_000_000_000, 1000.0, 4.0)
        .expect("valid inputs");
    assert!(!row.measurement_error);
    assert!((row.floor_ms - 2.0).abs() < 1e-9);
    assert!((row.fraction_pct - 50.0).abs() < 1e-9);
    assert!((row.gap_ms - 2.0).abs() < 1e-9);
}

#[test]
fn m4_ranks_errors_first_then_largest_gap_descending() {
    let small_gap =
        evaluate_decode_floor("fast", 1_000_000_000, 1000.0, 1.5).expect("valid fast row");
    let big_gap =
        evaluate_decode_floor("slow", 1_000_000_000, 1000.0, 8.0).expect("valid slow row");
    let bogus =
        evaluate_decode_floor("bogus", 1_000_000_000, 1000.0, 0.5).expect("valid bogus row");
    let ranked = rank_decode_floor_rows(vec![small_gap, big_gap, bogus]);
    assert_eq!(ranked[0].cell, "bogus");
    assert_eq!(ranked[1].cell, "slow");
    assert_eq!(ranked[2].cell, "fast");
}

#[test]
fn m4_refuses_zero_or_non_finite_inputs() {
    assert!(evaluate_decode_floor("c", 0, 1000.0, 2.0).is_none());
    assert!(evaluate_decode_floor("c", 1000, 0.0, 2.0).is_none());
    assert!(evaluate_decode_floor("c", 1000, 1000.0, -1.0).is_none());
    assert!(evaluate_decode_floor("c", 1000, f64::NAN, 2.0).is_none());
}
