//! Falsification tests for CRUX Magnitude M-3 (#8150) storage-resolution parity yardstick.

use apr_cli::parity_yardstick::{
    evaluate_yardstick, FixedBarRelation, StoragePrecision, DEFAULT_ALPHA,
};

#[test]
fn m3_negative_control_self_comparison_gives_r_zero() {
    let reference = vec![1.0_f32, -2.0, 0.5, 3.25, -0.75, 4.0];
    let rep = evaluate_yardstick(&reference, &reference, StoragePrecision::F16, DEFAULT_ALPHA)
        .expect("valid report");
    assert_eq!(rep.ratio_r, 0.0);
    assert!(rep.passes_alpha);
    assert!((rep.cosine - 1.0).abs() < 1e-12);
}

#[test]
fn m3_negative_control_planted_wrong_weight_row_exceeds_alpha() {
    let reference = vec![1.0_f32, -1.0, 2.0, -2.0, 1.5, -1.5, 0.8, -0.8];
    let mut corrupted = reference.clone();
    // Plant a wrong weight row output on element 2.
    corrupted[2] = -2.0;
    let rep = evaluate_yardstick(&reference, &corrupted, StoragePrecision::F16, DEFAULT_ALPHA)
        .expect("valid report");
    assert!(
        rep.ratio_r > DEFAULT_ALPHA,
        "planted corruption must exceed alpha={}, got r={}",
        DEFAULT_ALPHA,
        rep.ratio_r
    );
    assert!(!rep.passes_alpha);
}

#[test]
fn m3_reports_fixed_cosine_looser_for_f16_and_tighter_for_q4k() {
    let reference = vec![1.0_f32, 2.0, 3.0, 4.0];
    let f16 = evaluate_yardstick(&reference, &reference, StoragePrecision::F16, DEFAULT_ALPHA)
        .expect("f16 report");
    // F16 alpha*eps = 8 * 9.77e-4 ~= 0.0078 << 0.1414 (cosine 0.99 is looser than alpha).
    assert_eq!(f16.fixed_bar_relation, FixedBarRelation::LooserThanAlpha);

    let q4k = evaluate_yardstick(&reference, &reference, StoragePrecision::Q4K, DEFAULT_ALPHA)
        .expect("q4k report");
    // Q4K alpha*eps = 8 * 0.03125 = 0.25 > 0.1414 (cosine 0.99 is tighter than alpha).
    assert_eq!(q4k.fixed_bar_relation, FixedBarRelation::TighterThanAlpha);
}
