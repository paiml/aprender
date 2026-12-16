//! Unit tests for #8150 U-2 (`HardwareCell`, `MeasurementState`, `HardwareReceipt`).

use super::*;

fn valid_sha() -> CommitSha {
    CommitSha::parse("abcdef0123456789abcdef0123456789abcdef01").expect("valid sha")
}

fn measured_receipt() -> HardwareReceipt {
    HardwareReceipt {
        cell: HardwareCell::CudaX64,
        state: MeasurementState::Measured,
        commit_sha: valid_sha(),
        host_os: "linux-x86_64".to_string(),
        device_name: "RTX 4090".to_string(),
        throughput_tok_s: Some(151.2),
        ttft_ms: Some(18.4),
    }
}

#[test]
fn u2_valid_measured_and_all_nine_cells_validate() {
    let all = [
        HardwareCell::CudaX64,
        HardwareCell::CudaArm64,
        HardwareCell::JetsonUma,
        HardwareCell::MetalArm64,
        HardwareCell::RocmX64,
        HardwareCell::CpuX64,
        HardwareCell::CpuArm64,
        HardwareCell::WasmWebGpu,
        HardwareCell::WasmCpu,
    ];
    assert_eq!(all.len(), 9);
    for cell in all {
        let mut r = measured_receipt();
        r.cell = cell;
        assert_eq!(r.validate(), Ok(()), "cell={cell}");
        assert!(!cell.to_string().is_empty());
    }
    assert_eq!(MeasurementState::Measured.to_string(), "MEASURED");
    assert_eq!(MeasurementState::NotMeasured.to_string(), "NOT_MEASURED");
}

#[test]
fn u2_valid_not_measured_receipt_without_metrics_passes() {
    let r = HardwareReceipt {
        cell: HardwareCell::JetsonUma,
        state: MeasurementState::NotMeasured,
        commit_sha: valid_sha(),
        host_os: "linux-aarch64".to_string(),
        device_name: "Jetson Orin Nano 8GB".to_string(),
        throughput_tok_s: None,
        ttft_ms: None,
    };
    assert_eq!(r.validate(), Ok(()));
}

#[test]
fn u2_all_zero_commit_sha_is_refused() {
    let mut r = measured_receipt();
    r.commit_sha = CommitSha::parse(&"0".repeat(40)).expect("40 zeros parses as hex");
    assert_eq!(r.validate(), Err(HardwareReceiptError::AllZeroCommitSha));
}

#[test]
fn u2_measured_with_missing_zero_negative_nan_or_inf_metric_is_refused() {
    for bad in [
        None,
        Some(0.0),
        Some(-1.5),
        Some(f64::NAN),
        Some(f64::INFINITY),
    ] {
        let mut r = measured_receipt();
        r.throughput_tok_s = bad;
        assert_eq!(
            r.validate(),
            Err(HardwareReceiptError::InvalidMeasuredMetric(
                "throughput_tok_s"
            ))
        );
        let mut r2 = measured_receipt();
        r2.ttft_ms = bad;
        assert_eq!(
            r2.validate(),
            Err(HardwareReceiptError::InvalidMeasuredMetric("ttft_ms"))
        );
    }
}

#[test]
fn u2_not_measured_with_smuggled_metric_is_refused() {
    let r1 = HardwareReceipt {
        cell: HardwareCell::MetalArm64,
        state: MeasurementState::NotMeasured,
        commit_sha: valid_sha(),
        host_os: "macos-arm64".to_string(),
        device_name: "Apple M3 Max".to_string(),
        throughput_tok_s: Some(99.0),
        ttft_ms: None,
    };
    assert_eq!(
        r1.validate(),
        Err(HardwareReceiptError::FabricatedMetricOnNotMeasured(
            "throughput_tok_s"
        ))
    );
    let r2 = HardwareReceipt {
        throughput_tok_s: None,
        ttft_ms: Some(12.0),
        ..r1
    };
    assert_eq!(
        r2.validate(),
        Err(HardwareReceiptError::FabricatedMetricOnNotMeasured(
            "ttft_ms"
        ))
    );
}

#[test]
fn u2_blank_or_non_ascii_host_os_or_device_name_is_refused() {
    for bad in ["", "   ", "RTX\u{200B}4090", "GPU-\u{0430}", "line\nbreak"] {
        let mut r = measured_receipt();
        r.device_name = bad.to_string();
        assert!(matches!(
            r.validate(),
            Err(HardwareReceiptError::InvalidTextField("device_name", _))
        ));
        let mut r2 = measured_receipt();
        r2.host_os = bad.to_string();
        assert!(matches!(
            r2.validate(),
            Err(HardwareReceiptError::InvalidTextField("host_os", _))
        ));
    }
}
