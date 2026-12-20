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

fn cpu_identity() -> HardwareIdentity {
    HardwareIdentity::host_cpu()
}

fn make_profiler(tokens: u64, ns: u64) -> BrickProfiler {
    let mut profiler = BrickProfiler::new();
    profiler.enable();
    profiler.record_deferred(BrickId::RmsNorm, 0, tokens);
    profiler.finalize(ns);
    profiler
}

#[test]
fn calibrate_refuses_synthetic_and_hardware_identity_validates_all_7_fields() {
    let mut tuner = BrickTuner::with_pretrained();
    let orig_version = tuner.version().to_string();
    let orig_weights = tuner.throughput.weights.clone();
    let err = tuner.calibrate().expect_err("synthetic calibrate() must fail loudly");
    assert!(
        matches!(err, TunerError::TrainingFailed(ref m) if m.contains("F-DS-05")),
        "unexpected error: {err}"
    );
    assert_eq!(tuner.version(), orig_version);
    assert_eq!(tuner.throughput.weights, orig_weights);

    let cpu = cpu_identity();
    assert_eq!(cpu.arch, std::env::consts::ARCH);
    assert_eq!(cpu.pci_device_id, 0);
    assert_eq!(cpu.sm_count, 1);
    assert_eq!(cpu.vram_gb, 0);
    assert_eq!(cpu.mem_bw_gbps, 0);
    assert_eq!(cpu.driver_major, 0);
    assert_eq!(cpu.compute_class, "cpu");
    let expected_cpu_key =
        format!("{}:pci=0x0000:sm=1:vram=0gb:bw=0gbps:drv=0:class=cpu", std::env::consts::ARCH);
    assert_eq!(cpu.key(), expected_cpu_key);
    let lambda = lambda_rtx4090();
    let yoga = yoga_rtx4060_laptop();
    assert!(cpu.validate().is_ok());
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
fn collector_record_stamps_distinct_hardware_identity_keys() {
    let yoga = yoga_rtx4060_laptop();
    let lambda = lambda_rtx4090();
    let profiler = make_profiler(1000, 5_000_000_000);
    let config = RunConfig::default();

    let mut lambda_c =
        TunerDataCollector::new().with_hardware_identity(lambda.clone()).expect("bind lambda");
    lambda_c.record(&profiler, &config, KernelType::TiledQ4K).expect("record lambda");
    assert_eq!(lambda_c.samples()[0].hardware_id, lambda.key());

    let mut yoga_c =
        TunerDataCollector::new().with_hardware_identity(yoga.clone()).expect("bind yoga");
    yoga_c.record(&profiler, &config, KernelType::TiledQ4K).expect("record yoga");
    assert_eq!(yoga_c.samples()[0].hardware_id, yoga.key());
    assert_ne!(lambda_c.samples()[0].hardware_id, yoga_c.samples()[0].hardware_id);

    let mut default_bound = TunerDataCollector::new();
    default_bound.record(&profiler, &config, KernelType::TiledQ4K).expect("record default bound");
    assert_eq!(
        default_bound.samples()[0].hardware_id,
        format!("{}:pci=0x0000:sm=1:vram=0gb:bw=0gbps:drv=0:class=cpu", std::env::consts::ARCH)
    );

    let mut unbound = TunerDataCollector::default();
    unbound.record(&profiler, &config, KernelType::TiledQ4K).expect("record unbound");
    assert_eq!(unbound.samples()[0].hardware_id, "unknown");
}
