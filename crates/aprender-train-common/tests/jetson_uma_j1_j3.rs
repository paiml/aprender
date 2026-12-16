//! Falsification tests for v0.79.0 Spec J-1..J-3 (Jetson UMA & QLoRA envelope).

use entrenar_common::jetson_uma::{
    check_uma_headroom, classify_jetson_receipt, validate_jetson_qlora, JetsonPlanError,
    JetsonQloraEnvelope, UmaBudget, MIN_UMA_OS_RESERVE_BYTES,
};

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn j1_negative_control_7gib_model_on_8gib_uma_refused_with_exact_deficit() {
    let budget = UmaBudget {
        total_uma_bytes: 8 * GIB,
        os_reserve_bytes: MIN_UMA_OS_RESERVE_BYTES, // 1.5 GiB => 6.5 GiB usable
    };
    let err = check_uma_headroom(budget, 7 * GIB, 0, 0)
        .expect_err("7 GiB on 6.5 GiB usable UMA must fail closed");
    assert_eq!(
        err,
        JetsonPlanError::ExceedsUmaHeadroom {
            requested_bytes: 7 * GIB,
            usable_bytes: 8 * GIB - MIN_UMA_OS_RESERVE_BYTES,
            deficit_bytes: 7 * GIB - (8 * GIB - MIN_UMA_OS_RESERVE_BYTES),
        }
    );
    // 4.0 GiB + 0.5 GiB fits cleanly.
    let remaining = check_uma_headroom(budget, 4 * GIB, GIB / 2, 0).expect("fits");
    assert_eq!(remaining, 2 * GIB);
}

#[test]
fn j2_negative_control_thermal_throttle_and_missing_nvpmodel_ineligible() {
    let ok = classify_jetson_receipt("15W", 624, 58.5);
    assert!(ok.eligible);
    assert!(ok.reason.is_none());

    let hot = classify_jetson_receipt("MAXN", 624, 84.0);
    assert!(!hot.eligible);
    assert!(hot.reason.as_deref().unwrap_or("").contains("thermal"));

    let missing = classify_jetson_receipt("  ", 624, 50.0);
    assert!(!missing.eligible);
}

#[test]
fn j3_negative_control_oversized_seq_or_no_grad_checkpoint_refused() {
    let valid = JetsonQloraEnvelope {
        peak_rss_bytes: 5 * GIB,
        seq_len: 256,
        micro_batch: 1,
        grad_checkpoint: true,
    };
    assert!(validate_jetson_qlora(valid).is_ok());

    let bad_seq = JetsonQloraEnvelope {
        seq_len: 2048,
        ..valid
    };
    assert!(matches!(
        validate_jetson_qlora(bad_seq),
        Err(JetsonPlanError::QloraSeqLenTooLong { .. })
    ));

    let no_ckpt = JetsonQloraEnvelope {
        grad_checkpoint: false,
        ..valid
    };
    assert_eq!(
        validate_jetson_qlora(no_ckpt),
        Err(JetsonPlanError::GradCheckpointingRequired)
    );
}
