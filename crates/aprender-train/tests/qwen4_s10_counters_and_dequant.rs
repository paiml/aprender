//! G9 S10 (#8892): unit tests for CUDA matmul honesty counters, non-tautological launch
//! expectation gates, and QSA Q/gate splitting without silent truncation.

use entrenar::autograd::{
    cuda_matmul_calls_count, is_cuda_matmul_disabled, reset_cuda_matmul_calls,
};

#[test]
fn cuda_matmul_counter_resets_cleanly_and_reports_disabled_without_cuda_feature() {
    reset_cuda_matmul_calls();
    assert_eq!(cuda_matmul_calls_count(), 0);
    #[cfg(not(all(feature = "realizar", feature = "cuda")))]
    assert!(
        is_cuda_matmul_disabled(),
        "without realizar+cuda features, is_cuda_matmul_disabled must return true"
    );
    #[cfg(all(feature = "realizar", feature = "cuda"))]
    let _ = is_cuda_matmul_disabled();
}

#[cfg(feature = "realizar")]
#[test]
fn receipt_gate_rejects_observed_launch_count_below_independent_expected_count() {
    use entrenar::transformer::qwen4_receipt::{
        evaluate_receipt_gates, DeviceVsCpuMetrics, Qwen4BlockReceipt,
    };
    use std::collections::BTreeMap;
    let mut observed = BTreeMap::new();
    observed.insert("gemm".to_string(), 2);
    let mut expected = BTreeMap::new();
    expected.insert("gemm".to_string(), 45);
    let r = Qwen4BlockReceipt {
        git_sha: "abc1234".into(),
        host: "gx10".into(),
        arch: "aarch64".into(),
        device: "cuda".into(),
        g9_acceptance: false,
        layers: vec![0],
        seq: 4,
        cuda_matmul_calls: 2,
        cpu_matmul_calls: 0,
        cuda_matmul_disabled: false,
        jit_compiles_after_prewarm: 0,
        launch_total: 2,
        launches_by_kernel: observed,
        launches_expected: expected,
        bitwise_identical_to_cpu: false,
        loss: 0.06,
        grad_norm_total: 0.42,
        nonzero_grad_params: 12,
        device_vs_cpu: DeviceVsCpuMetrics { fwd_max_abs: 0.0, grad_cos_min: 1.0 },
    };
    assert_eq!(evaluate_receipt_gates(&r), Err((3, "launches_by_kernel != launches_expected")));
}

#[cfg(feature = "realizar")]
#[test]
fn split_q_and_gate_preserves_both_halves_and_refuses_bad_shape() {
    use entrenar::transformer::qwen4_real_qsa_load::split_q_and_gate;

    // Ungated: q_rows * hidden = 6
    let (wq, gate) = split_q_and_gate(vec![1.0; 6], 2, 3, "blk.3.attn_q.weight").expect("ungated");
    assert_eq!(wq.len(), 6);
    assert!(gate.is_none());

    // Gated: 2 * q_rows * hidden = 12 — preserves both Q and gate without silent truncation
    let mut packed = vec![1.0_f32; 6];
    packed.extend(vec![2.0_f32; 6]);
    let (wq2, gate2) = split_q_and_gate(packed, 2, 3, "blk.3.attn_q.weight").expect("gated");
    assert_eq!(wq2.data().as_slice().expect("slice"), &[1.0; 6]);
    let g = gate2.expect("q_gate must be preserved");
    assert_eq!(g.data().as_slice().expect("slice"), &[2.0; 6]);

    // Wrong length refused by name
    let err = split_q_and_gate(vec![0.0; 7], 2, 3, "blk.3.attn_q.weight").expect_err("bad shape");
    assert!(err.to_string().contains("blk.3.attn_q.weight"), "got: {err}");
}
