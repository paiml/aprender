//! Qwen4 real-block backward receipt schema and device-honesty gate verifier.
//!
//! Enforces the `contracts/qwen4-real-block-backward-v1.yaml` receipt schema
//! and device-honesty invariants (G9 Slice S7a).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Device-vs-CPU parity metrics recorded in a Qwen4 real-block receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceVsCpuMetrics {
    pub fwd_max_abs: f64,
    pub grad_cos_min: f64,
}

/// Receipt emitted by `qwen4_real_block_backward` and verified by [`evaluate_receipt_gates`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen4BlockReceipt {
    pub git_sha: String,
    pub host: String,
    pub arch: String,
    pub device: String,
    pub g9_acceptance: bool,
    pub layers: Vec<u32>,
    pub seq: usize,
    pub cuda_matmul_calls: u64,
    pub cpu_matmul_calls: u64,
    pub cuda_matmul_disabled: bool,
    pub jit_compiles_after_prewarm: u64,
    pub launch_total: u64,
    pub launches_by_kernel: BTreeMap<String, u64>,
    pub launches_expected: BTreeMap<String, u64>,
    pub bitwise_identical_to_cpu: bool,
    pub loss: f64,
    pub grad_norm_total: f64,
    pub nonzero_grad_params: usize,
    pub device_vs_cpu: DeviceVsCpuMetrics,
}

fn check_all(checks: &[(bool, &'static str)]) -> Result<(), (i32, &'static str)> {
    for &(ok, msg) in checks {
        if !ok {
            return Err((3, msg));
        }
    }
    Ok(())
}

/// Evaluates all receipt and device-honesty gates.
///
/// Returns `Ok(())` only if every gate passes; otherwise returns `Err((3, gate_name))`.
pub fn evaluate_receipt_gates(r: &Qwen4BlockReceipt) -> Result<(), (i32, &'static str)> {
    check_all(&[
        (r.loss.is_finite(), "loss is not finite"),
        (r.grad_norm_total.is_finite(), "grad_norm_total is not finite"),
        (r.nonzero_grad_params > 0, "nonzero_grad_params == 0"),
        (
            !r.g9_acceptance || (r.device == "cuda" && r.layers.as_slice() == [0, 3]),
            "g9_acceptance requires cuda on layers [0, 3]",
        ),
    ])?;

    match r.device.as_str() {
        "cuda" => check_all(&[
            (!r.cuda_matmul_disabled, "cuda_matmul_disabled is true"),
            (r.cpu_matmul_calls == 0, "cpu_matmul_calls > 0 on cuda"),
            (r.cuda_matmul_calls > 0, "cuda_matmul_calls == 0 on cuda"),
            (r.jit_compiles_after_prewarm == 0, "jit_compiles_after_prewarm != 0"),
            (r.launch_total > 0, "launch_total == 0 on cuda"),
            (
                r.launches_by_kernel == r.launches_expected,
                "launches_by_kernel != launches_expected",
            ),
            (!r.bitwise_identical_to_cpu, "bitwise_identical_to_cpu is true on cuda"),
            (r.device_vs_cpu.fwd_max_abs <= 1e-3, "cuda forward parity exceeded 1e-3"),
            (r.device_vs_cpu.grad_cos_min >= 0.999, "cuda grad_cos_min < 0.999"),
        ]),
        "cpu" => {
            check_all(&[(r.device_vs_cpu.fwd_max_abs <= 1e-4, "cpu forward parity exceeded 1e-4")])
        }
        _ => Err((3, "unknown device (expected cuda or cpu)")),
    }
}
