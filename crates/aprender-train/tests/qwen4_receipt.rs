#![cfg(feature = "realizar")]
//! Integration tests for Qwen4 real-block receipt schema and device-honesty gates.

use std::collections::BTreeMap;

use entrenar::transformer::qwen4_receipt::{
    evaluate_receipt_gates, DeviceVsCpuMetrics, Qwen4BlockReceipt,
};

fn valid_cuda_acceptance_receipt() -> Qwen4BlockReceipt {
    let mut launches = BTreeMap::new();
    launches.insert("q4k_gemv".to_string(), 12);
    launches.insert("gated_delta_net".to_string(), 4);

    Qwen4BlockReceipt {
        git_sha: "0123456789abcdef0123456789abcdef01234567".to_string(),
        host: "lambda-dgx".to_string(),
        arch: "aarch64".to_string(),
        device: "cuda".to_string(),
        g9_acceptance: true,
        layers: vec![0, 3],
        seq: 8,
        cuda_matmul_calls: 64,
        cpu_matmul_calls: 0,
        cuda_matmul_disabled: false,
        jit_compiles_after_prewarm: 0,
        launch_total: 16,
        launches_by_kernel: launches.clone(),
        launches_expected: launches,
        bitwise_identical_to_cpu: false,
        loss: 1.2345,
        grad_norm_total: 0.456,
        nonzero_grad_params: 14,
        device_vs_cpu: DeviceVsCpuMetrics { fwd_max_abs: 2.5e-4, grad_cos_min: 0.9998 },
    }
}

#[test]
fn valid_cuda_acceptance_passes_and_roundtrips_json() {
    let receipt = valid_cuda_acceptance_receipt();
    assert_eq!(evaluate_receipt_gates(&receipt), Ok(()));

    let json = serde_json::to_string(&receipt).expect("serialize receipt");
    let decoded: Qwen4BlockReceipt = serde_json::from_str(&json).expect("deserialize receipt");
    assert_eq!(decoded, receipt);
    assert_eq!(evaluate_receipt_gates(&decoded), Ok(()));
}

#[test]
fn fault_g9_acceptance_with_cpu_device_fails() {
    let mut receipt = valid_cuda_acceptance_receipt();
    receipt.device = "cpu".to_string();

    let err = evaluate_receipt_gates(&receipt).expect_err("must reject cpu for g9_acceptance");
    assert_eq!(err.0, 3);
    assert!(err.1.contains("g9_acceptance"), "unexpected gate msg: {}", err.1);
}

#[test]
fn fault_cpu_matmul_calls_nonzero_on_cuda_fails() {
    let mut receipt = valid_cuda_acceptance_receipt();
    receipt.cpu_matmul_calls = 1;

    let err = evaluate_receipt_gates(&receipt).expect_err("must reject cpu_matmul_calls > 0");
    assert_eq!(err.0, 3);
    assert!(err.1.contains("cpu_matmul_calls"), "unexpected gate msg: {}", err.1);
}

#[test]
fn fault_launches_mismatch_fails() {
    let mut receipt = valid_cuda_acceptance_receipt();
    receipt.launches_by_kernel.insert("q4k_gemv".to_string(), 10);

    let err = evaluate_receipt_gates(&receipt).expect_err("must reject launch mismatch");
    assert_eq!(err.0, 3);
    assert!(err.1.contains("launches_by_kernel"), "unexpected gate msg: {}", err.1);
}

#[test]
fn fault_grad_cos_min_below_threshold_fails() {
    // Simulates --fault-skip-op delta_rule_bptt
    let mut receipt = valid_cuda_acceptance_receipt();
    receipt.device_vs_cpu.grad_cos_min = 0.91;

    let err = evaluate_receipt_gates(&receipt).expect_err("must reject low grad_cos_min");
    assert_eq!(err.0, 3);
    assert!(err.1.contains("grad_cos_min"), "unexpected gate msg: {}", err.1);
}

#[test]
fn fault_bitwise_identical_to_cpu_on_cuda_fails() {
    let mut receipt = valid_cuda_acceptance_receipt();
    receipt.bitwise_identical_to_cpu = true;

    let err = evaluate_receipt_gates(&receipt).expect_err("must reject bitwise_identical_to_cpu");
    assert_eq!(err.0, 3);
    assert!(err.1.contains("bitwise_identical_to_cpu"), "unexpected gate msg: {}", err.1);
}

#[test]
fn fault_nan_loss_and_zero_grad_params_fail() {
    let mut nan_loss = valid_cuda_acceptance_receipt();
    nan_loss.loss = f64::NAN;
    let err = evaluate_receipt_gates(&nan_loss).expect_err("must reject NaN loss");
    assert_eq!(err.0, 3);
    assert!(err.1.contains("loss"), "unexpected gate msg: {}", err.1);

    let mut zero_grads = valid_cuda_acceptance_receipt();
    zero_grads.nonzero_grad_params = 0;
    let err = evaluate_receipt_gates(&zero_grads).expect_err("must reject 0 nonzero_grad_params");
    assert_eq!(err.0, 3);
    assert!(err.1.contains("nonzero_grad_params"), "unexpected gate msg: {}", err.1);
}

#[test]
fn cpu_parity_gate_accepts_within_1e4_and_rejects_above() {
    let mut receipt = valid_cuda_acceptance_receipt();
    receipt.g9_acceptance = false;
    receipt.device = "cpu".to_string();
    receipt.device_vs_cpu.fwd_max_abs = 5e-5;
    assert_eq!(evaluate_receipt_gates(&receipt), Ok(()));

    receipt.device_vs_cpu.fwd_max_abs = 2e-4;
    let err = evaluate_receipt_gates(&receipt).expect_err("must reject cpu fwd_max_abs > 1e-4");
    assert_eq!(err.0, 3);
    assert!(err.1.contains("1e-4"), "unexpected gate msg: {}", err.1);
}

#[test]
fn fault_cuda_honesty_counters_and_device_bounds_fail() {
    let mut r = valid_cuda_acceptance_receipt();
    r.cuda_matmul_calls = 0;
    assert_eq!(evaluate_receipt_gates(&r).expect_err("cuda_matmul_calls == 0").0, 3);

    let mut r = valid_cuda_acceptance_receipt();
    r.launch_total = 0;
    assert_eq!(evaluate_receipt_gates(&r).expect_err("launch_total == 0").0, 3);

    let mut r = valid_cuda_acceptance_receipt();
    r.cuda_matmul_disabled = true;
    assert_eq!(evaluate_receipt_gates(&r).expect_err("cuda_matmul_disabled").0, 3);

    let mut r = valid_cuda_acceptance_receipt();
    r.jit_compiles_after_prewarm = 1;
    assert_eq!(evaluate_receipt_gates(&r).expect_err("jit_compiles_after_prewarm > 0").0, 3);

    let mut r = valid_cuda_acceptance_receipt();
    r.device_vs_cpu.fwd_max_abs = 2e-3;
    assert_eq!(evaluate_receipt_gates(&r).expect_err("cuda fwd_max_abs > 1e-3").0, 3);

    let mut r = valid_cuda_acceptance_receipt();
    r.g9_acceptance = false;
    r.device = "wgpu".to_string();
    assert_eq!(evaluate_receipt_gates(&r).expect_err("unknown device").0, 3);

    let mut r = valid_cuda_acceptance_receipt();
    r.layers = vec![0];
    assert_eq!(evaluate_receipt_gates(&r).expect_err("g9_acceptance layers != [0, 3]").0, 3);
}
