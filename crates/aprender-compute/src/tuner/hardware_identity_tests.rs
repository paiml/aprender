//! Unit tests for SRL-00a: HardwareIdentity keying (F-DS-03) and synthetic calibration refusal (F-DS-05).

use std::collections::HashMap;

use crate::brick::{BrickId, BrickProfiler};
use crate::tuner::{
    BrickTuner, HardwareIdentity, KernelType, RunConfig, TunerDataCollector, TunerError,
};

fn yoga_rtx4060_laptop() -> HardwareIdentity {
    HardwareIdentity {
        arch: "sm_89".to_string(),
        pci_device_id: 0x28e0,
        sm_count: 24,
        vram_gb: 8,
        mem_bw_gbps: 256,
        driver_major: 570,
        compute_class: "laptop-gpu".to_string(),
    }
}

fn lambda_rtx4090() -> HardwareIdentity {
    HardwareIdentity {
        arch: "sm_89".to_string(),
        pci_device_id: 0x2684,
        sm_count: 128,
        vram_gb: 24,
        mem_bw_gbps: 1008,
        driver_major: 570,
        compute_class: "discrete-gpu".to_string(),
    }
}

fn make_profiler(tokens: u64, ns: u64) -> BrickProfiler {
    let mut profiler = BrickProfiler::new();
    profiler.enable();
    profiler.record_deferred(BrickId::RmsNorm, 0, tokens);
    profiler.finalize(ns);
    profiler
}

#[test]
fn calibrate_refuses_synthetic_and_validate_enforces_f_ds_03() {
    let mut tuner = BrickTuner::with_pretrained();
    let orig_version = tuner.version().to_string();
    let err = tuner.calibrate().expect_err("synthetic calibrate() must fail loudly");
    assert!(
        matches!(err, TunerError::TrainingFailed(ref m) if m.contains("F-DS-05")),
        "unexpected error: {err}"
    );
    assert_eq!(tuner.version(), orig_version);

    let cpu = HardwareIdentity::host_cpu();
    assert_eq!(cpu.arch, std::env::consts::ARCH);
    assert_eq!(cpu.sm_count, 1);
    assert_eq!(cpu.compute_class, "cpu");
    assert!(cpu.validate().is_ok());

    let lambda = lambda_rtx4090();
    let yoga = yoga_rtx4060_laptop();
    assert!(lambda.validate().is_ok());
    assert!(yoga.validate().is_ok());
    assert_ne!(yoga, lambda);
    assert_eq!(yoga.key(), "sm_89:pci=0x28e0:sm=24:vram=8gb:bw=256gbps:drv=570:class=laptop-gpu");
    assert_eq!(
        lambda.key(),
        "sm_89:pci=0x2684:sm=128:vram=24gb:bw=1008gbps:drv=570:class=discrete-gpu"
    );

    // Every one of the 7 fields affects Eq, Hash, and key()
    let mut map = HashMap::new();
    map.insert(lambda.clone(), "lambda");
    assert_eq!(map.get(&yoga), None);
    for v in [
        HardwareIdentity { arch: "sm_90".into(), ..lambda.clone() },
        HardwareIdentity { pci_device_id: 0x2685, ..lambda.clone() },
        HardwareIdentity { sm_count: 120, ..lambda.clone() },
        HardwareIdentity { vram_gb: 16, ..lambda.clone() },
        HardwareIdentity { mem_bw_gbps: 936, ..lambda.clone() },
        HardwareIdentity { driver_major: 560, ..lambda.clone() },
        HardwareIdentity { compute_class: "uma-gpu".into(), ..lambda.clone() },
    ] {
        assert_ne!(v, lambda);
        assert_ne!(v.key(), lambda.key());
        assert_eq!(map.get(&v), None);
    }

    // Invalid GPU and spoofed CPU identities fail closed
    for bad in [
        HardwareIdentity { arch: String::new(), ..lambda.clone() },
        HardwareIdentity { compute_class: String::new(), ..lambda.clone() },
        HardwareIdentity { arch: "sm:89".into(), ..lambda.clone() },
        HardwareIdentity { compute_class: "discrete:gpu".into(), ..lambda.clone() },
        HardwareIdentity { sm_count: 0, ..cpu.clone() },
        HardwareIdentity { arch: "sm_89".into(), ..cpu.clone() },
        HardwareIdentity { arch: "gfx1100".into(), ..cpu.clone() },
        HardwareIdentity { pci_device_id: 0x2684, ..cpu.clone() },
        HardwareIdentity { vram_gb: 24, ..cpu.clone() },
        HardwareIdentity { mem_bw_gbps: 1008, ..cpu.clone() },
        HardwareIdentity { driver_major: 570, ..cpu.clone() },
        HardwareIdentity { pci_device_id: 0, ..lambda.clone() },
        HardwareIdentity { sm_count: 0, ..lambda.clone() },
        HardwareIdentity { vram_gb: 0, ..lambda.clone() },
        HardwareIdentity { mem_bw_gbps: 0, ..lambda.clone() },
        HardwareIdentity { driver_major: 0, ..lambda.clone() },
    ] {
        assert!(bad.validate().is_err(), "bad identity must fail validate: {bad:?}");
        assert!(TunerDataCollector::new().with_hardware_identity(bad).is_err());
    }
}

#[test]
fn collector_keys_samples_filters_training_and_load_verified_fails_closed() {
    let yoga = yoga_rtx4060_laptop();
    let lambda = lambda_rtx4090();
    let profiler = make_profiler(1000, 5_000_000_000);
    let config = RunConfig::default();

    let dir = std::env::temp_dir().join(format!("srl00a_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create test dir");

    // 1. Empty bound collector preserves identity across save_apr / load_verified
    let empty_bound =
        TunerDataCollector::new().with_hardware_identity(lambda.clone()).expect("bind");
    let empty_apr = dir.join("empty_lambda.apr");
    empty_bound.save_apr(&empty_apr).expect("save empty bound");
    let mut loaded_empty =
        TunerDataCollector::load_verified(&empty_apr, &lambda).expect("load_verified matching");
    loaded_empty.record(&profiler, &config, KernelType::TiledQ4K).expect("record");
    assert_eq!(loaded_empty.samples()[0].hardware_id, lambda.key());

    // 2. load_verified fails closed (Err) on: missing file (IO), corrupt file, mismatched driver, and legacy None cache
    assert!(matches!(
        TunerDataCollector::load_verified(&dir.join("missing.apr"), &lambda),
        Err(TunerError::Io(_))
    ));
    let corrupt_apr = dir.join("corrupt.apr");
    std::fs::write(&corrupt_apr, b"BAD_MAGIC_BYTES").expect("write corrupt");
    assert!(matches!(
        TunerDataCollector::load_verified(&corrupt_apr, &lambda),
        Err(TunerError::InvalidFormat(_))
    ));
    let lambda_drv560 = HardwareIdentity { driver_major: 560, ..lambda.clone() };
    assert!(matches!(
        TunerDataCollector::load_verified(&empty_apr, &lambda_drv560),
        Err(TunerError::InvalidFormat(_))
    ));
    let mut legacy = TunerDataCollector::new();
    legacy.record(&profiler, &config, KernelType::TiledQ4K).expect("record legacy");
    let legacy_apr = dir.join("legacy.apr");
    legacy.save_apr(&legacy_apr).expect("save legacy");
    assert!(matches!(
        TunerDataCollector::load_verified(&legacy_apr, &lambda),
        Err(TunerError::InvalidFormat(_))
    ));

    // 2b. load_or_create_at on legacy/mismatched/corrupt cache MUST NOT overwrite existing file bytes
    for bad_path in [&legacy_apr, &corrupt_apr, &empty_apr] {
        let orig_bytes = std::fs::read(bad_path).expect("read orig bytes");
        let mut fallback = TunerDataCollector::load_or_create_at(bad_path, &lambda_drv560);
        assert!(fallback.is_empty());
        let err = fallback
            .record_and_persist_at(bad_path, &profiler, &config, KernelType::TiledQ4K)
            .expect_err("must refuse to overwrite unverified/legacy cache");
        assert!(matches!(err, TunerError::InvalidFormat(_)), "got: {err}");
        assert_eq!(
            std::fs::read(bad_path).expect("read after"),
            orig_bytes,
            "existing cache file bytes must remain untouched"
        );
    }

    // 2c. Positive writable-path test: missing path -> load_or_create_at -> record_and_persist_at succeeds
    let fresh_apr = dir.join("fresh_host.apr");
    let host_cpu = HardwareIdentity::host_cpu();
    let mut fresh = TunerDataCollector::load_or_create_at(&fresh_apr, &host_cpu);
    fresh
        .record_and_persist_at(&fresh_apr, &profiler, &config, KernelType::TiledQ4K)
        .expect("missing path must be writable");
    assert_eq!(
        TunerDataCollector::load_verified(&fresh_apr, &host_cpu).expect("load fresh").len(),
        1
    );

    // 2d. Atomic overwrite-verified test: saving over an existing verified file succeeds and preserves both samples
    let mut verified = TunerDataCollector::load_or_create_at(&fresh_apr, &host_cpu);
    verified
        .record_and_persist_at(&fresh_apr, &profiler, &config, KernelType::CoalescedQ4K)
        .expect("overwrite over verified cache must succeed atomically");
    assert_eq!(
        TunerDataCollector::load_verified(&fresh_apr, &host_cpu)
            .expect("load after atomic replace")
            .len(),
        2
    );

    // 2e. TOCTOU race guard: missing at load_or_create_at, then legacy file appears before save -> refuses overwrite
    let race_apr = dir.join("race_legacy.apr");
    let mut racer = TunerDataCollector::load_or_create_at(&race_apr, &host_cpu);
    legacy.save_apr(&race_apr).expect("legacy file appears during race");
    let race_orig = std::fs::read(&race_apr).expect("read race orig");
    let race_err = racer
        .record_and_persist_at(&race_apr, &profiler, &config, KernelType::TiledQ4K)
        .expect_err("save_apr must re-check existing target and refuse legacy overwrite");
    assert!(matches!(race_err, TunerError::InvalidFormat(_)), "got: {race_err}");
    assert_eq!(std::fs::read(&race_apr).expect("read race after"), race_orig);

    // 3. Mixed-hardware pool + MIN_SAMPLES - 1 vs MIN_SAMPLES boundary
    let mut yoga_c =
        TunerDataCollector::new().with_hardware_identity(yoga.clone()).expect("bind yoga");
    for i in 0..10 {
        let p = make_profiler(500 + i as u64, 5_000_000_000);
        yoga_c.record(&p, &config, KernelType::TiledQ4K).expect("record yoga");
    }
    let mut mixed =
        TunerDataCollector::new().with_hardware_identity(lambda.clone()).expect("bind lambda");
    mixed.merge(&yoga_c);
    for i in 0..(TunerDataCollector::MIN_SAMPLES_FOR_TRAINING - 1) {
        let p = make_profiler(1000 + i as u64, 5_000_000_000);
        mixed.record(&p, &config, KernelType::TiledQ4K).expect("record lambda");
    }
    assert!(mixed.train_if_ready().is_none(), "N-1 matching + 10 foreign must NOT train");

    mixed.record(&profiler, &config, KernelType::TiledQ4K).expect("record Nth lambda");
    let trained = mixed.train_if_ready().expect("N matching lambda must train");
    assert_eq!(trained.sample_count, TunerDataCollector::MIN_SAMPLES_FOR_TRAINING);

    // 4. Unbound mixed-hardware pool fails closed (None)
    let mut unbound_mixed = TunerDataCollector::new();
    unbound_mixed.merge(&mixed);
    assert!(unbound_mixed.train_if_ready().is_none());

    let _ = std::fs::remove_dir_all(&dir);
}
