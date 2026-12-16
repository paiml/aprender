//! Falsification tests for CRUX Magnitude L-2 (#8150) logits KL quality verdict.

use aprender::verify::logits_kl::{evaluate_logits_quality, LogitsVerdict};

#[test]
fn l2_negative_control_self_comparison_gives_kl_zero_and_within_noise() {
    let r1 = [2.0_f32, 0.5, -1.0, 0.1];
    let r2 = [-0.5_f32, 3.0, 0.2, -0.8];
    let rows: [&[f32]; 2] = [&r1, &r2];
    let rep = evaluate_logits_quality(&rows, &rows, 0.0, 0.01).expect("valid report");
    assert_eq!(rep.mean_kl, 0.0);
    assert!((rep.top1_agreement - 1.0).abs() < 1e-12);
    assert_eq!(rep.verdict, LogitsVerdict::WithinNoise);
}

#[test]
fn l2_negative_control_zeroed_quant_logits_is_regressed() {
    let r1 = [4.0_f32, 0.0, -2.0, -1.0];
    let r2 = [-1.0_f32, 5.0, 0.0, -2.0];
    let z1 = [0.0_f32; 4];
    let z2 = [0.0_f32; 4];
    let refs: [&[f32]; 2] = [&r1, &r2];
    let quants: [&[f32]; 2] = [&z1, &z2];
    let rep = evaluate_logits_quality(&refs, &quants, 0.0, 0.05).expect("valid report");
    assert!(rep.mean_kl > 0.5, "expected large KL, got {}", rep.mean_kl);
    assert_eq!(rep.verdict, LogitsVerdict::Regressed);
}

#[test]
fn l2_refuses_empty_or_mismatched_rows() {
    let r1 = [1.0_f32, 2.0];
    assert!(evaluate_logits_quality(&[], &[], 0.0, 0.01).is_none());
    assert!(evaluate_logits_quality(&[&r1], &[], 0.0, 0.01).is_none());
}
