//! Unit & regression tests for PVHF-001 H6 parity gate (#10101).

use super::*;

fn sample(id: &str, r: &[f32], a: &[f32]) -> ParitySample {
    ParitySample {
        prompt_id: id.to_string(),
        ref_logits: r.to_vec(),
        apr_logits: a.to_vec(),
    }
}

#[test]
fn empty_samples_fails_closed() {
    let v = evaluate_parity(&[], ParityPrecision::Bf16);
    assert!(!v.passed);
    assert_eq!(v.samples_checked, 0);
    assert!(v.failures[0].contains("zero parity samples"));
}

#[test]
fn greedy_bf16_passes_within_1e3_and_100pct_top1() {
    let samples = vec![
        sample("p0", &[0.1, 2.5, -0.4], &[0.1005, 2.4995, -0.4002]),
        sample("p1", &[3.0, 1.0, 0.0], &[2.9992, 1.0001, 0.0]),
    ];
    let v = evaluate_parity(&samples, ParityPrecision::Bf16);
    assert!(v.passed, "{:?}", v.failures);
    assert!(v.max_logit_delta <= MAX_LOGIT_DELTA);
    assert_eq!(v.top1_agreement, 1.0);
}

#[test]
fn logit_delta_over_1e3_fails() {
    let samples = vec![sample("p0", &[1.0, 5.0], &[1.0, 5.002])];
    let v = evaluate_parity(&samples, ParityPrecision::Quantized);
    assert!(!v.passed);
    assert!(v.failures.iter().any(|f| f.contains("exceeds threshold")));
}

#[test]
fn greedy_fp16_refuses_any_top1_mismatch_while_quantized_allows_99_5pct() {
    let mut samples: Vec<ParitySample> = (0..200)
        .map(|i| sample(&format!("p{i}"), &[1.0, 2.0], &[1.0, 2.0]))
        .collect();
    // Flip 1 of 200 samples (99.5% agreement) within 1e-3 delta.
    samples[0] = sample("p0", &[1.0004, 1.0], &[1.0, 1.0004]);

    let v_fp16 = evaluate_parity(&samples, ParityPrecision::Fp16);
    assert!(!v_fp16.passed, "FP16 requires 100% greedy top-1");
    assert!(v_fp16.failures.iter().any(|f| f.contains("100.00%")));

    let v_q = evaluate_parity(&samples, ParityPrecision::Quantized);
    assert!(
        v_q.passed,
        "Quantized passes at 99.5% top-1: {:?}",
        v_q.failures
    );
    assert!((v_q.top1_agreement - 0.995).abs() < 1e-9);
}

#[test]
fn non_finite_logits_fail_closed() {
    let samples = vec![sample("p0", &[1.0, 2.0], &[1.0, f32::NAN])];
    let v = evaluate_parity(&samples, ParityPrecision::Bf16);
    assert!(!v.passed);
    assert_eq!(v.non_finite_count, 1);
    assert!(v.failures.iter().any(|f| f.contains("non-finite")));
}
