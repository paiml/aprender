//! Falsification tests for v0.79.0 Spec J-1..J-3 (Jetson UMA & QLoRA envelope).

use crate::jetson_uma::{
    check_host_uma_headroom, check_uma_headroom, check_uma_headroom_from_meminfo,
    classify_jetson_receipt, parse_proc_meminfo_total_bytes, read_host_total_uma_bytes,
    validate_jetson_qlora, JetsonPlanError, JetsonQloraEnvelope, UmaBudget,
    MIN_UMA_OS_RESERVE_BYTES,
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
fn j1_host_total_is_read_not_passed() {
    let host_total = read_host_total_uma_bytes().expect("live /proc/meminfo readable on Linux");
    assert!(host_total > 0);
    assert!(matches!(
        check_host_uma_headroom(u64::MAX, 0, 0, MIN_UMA_OS_RESERVE_BYTES),
        Err(JetsonPlanError::ExceedsUmaHeadroom { .. })
    ));
    let meminfo_8g = "MemTotal:        8388608 kB\nMemFree:         4000000 kB\n";
    assert_eq!(parse_proc_meminfo_total_bytes(meminfo_8g), Ok(8 * GIB));
    let err = check_uma_headroom_from_meminfo(meminfo_8g, 7 * GIB, 0, 0, MIN_UMA_OS_RESERVE_BYTES)
        .expect_err("7 GiB model on 8 GiB UMA with 1.5 GiB reserve must refuse");
    assert_eq!(
        err,
        JetsonPlanError::ExceedsUmaHeadroom {
            requested_bytes: 7 * GIB,
            usable_bytes: 8 * GIB - MIN_UMA_OS_RESERVE_BYTES,
            deficit_bytes: 536_870_912, // 512 MiB
        }
    );
    let ok =
        check_uma_headroom_from_meminfo(meminfo_8g, 4 * GIB, GIB / 2, 0, MIN_UMA_OS_RESERVE_BYTES)
            .expect("4.5 GiB fits in 6.5 GiB usable UMA");
    assert_eq!(ok.total_uma_bytes, 8 * GIB);
    assert_eq!(ok.remaining_bytes, 2 * GIB);
    for bad in [
        "",
        "MemFree: 1024 kB\n",
        "MemTotal: 0 kB\n",
        "MemTotal: abc kB\n",
        "MemTotal: 8 MB\n",
    ] {
        assert!(matches!(
            parse_proc_meminfo_total_bytes(bad),
            Err(JetsonPlanError::HostUmaUnavailable(_))
        ));
    }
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

#[test]
fn j1_mem_available_caps_usable_headroom_under_pressure() {
    let meminfo = "MemTotal:        8388608 kB\nMemAvailable:    1048576 kB\n";
    let request = 4 * GIB + 512 * 1024 * 1024;
    let err = check_uma_headroom_from_meminfo(meminfo, request, 0, 0, MIN_UMA_OS_RESERVE_BYTES)
        .expect_err("4.5 GiB request must be refused when MemAvailable is only 1 GiB");
    assert_eq!(
        err,
        JetsonPlanError::ExceedsUmaHeadroom {
            requested_bytes: request,
            usable_bytes: GIB,
            deficit_bytes: request - GIB,
        }
    );
}

#[test]
fn j1_from_meminfo_refuses_os_reserve_below_floor() {
    let meminfo_8g = "MemTotal:        8388608 kB\nMemAvailable:    7864320 kB\n";
    let err = check_uma_headroom_from_meminfo(meminfo_8g, 7 * GIB, 0, 0, 0)
        .expect_err("zero os_reserve_bytes must be refused by MIN_UMA_OS_RESERVE_BYTES floor");
    assert_eq!(
        err,
        JetsonPlanError::OsReserveTooSmall {
            provided: 0,
            min_required: MIN_UMA_OS_RESERVE_BYTES,
        }
    );
}
