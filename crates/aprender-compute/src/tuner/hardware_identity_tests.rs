//! Unit tests for SRL-00: HardwareIdentity keying (F-DS-03) and synthetic calibration refusal (F-DS-05).

use std::collections::HashMap;

use crate::brick::{BrickId, BrickProfiler};
use crate::hardware::{
    CpuCapability, GpuBackend, GpuCapability, HardwareCapability, RooflineParams, SimdWidth,
};
use crate::tuner::{
    BrickTuner, HardwareIdentity, KernelType, QuantType, RunConfig, TunerDataCollector, TunerError,
    TunerFeatures,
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

fn sample_features(batch_size: u32) -> TunerFeatures {
    TunerFeatures::builder()
        .model_params_b(7.0)
        .hidden_dim(4096)
        .num_layers(32)
        .batch_size(batch_size)
        .quant_type(QuantType::Q4K)
        .build()
}

fn make_profiler(tokens: u64, ns: u64) -> BrickProfiler {
    let mut profiler = BrickProfiler::new();
    profiler.enable();
    profiler.record_deferred(BrickId::RmsNorm, 0, tokens);
    profiler.finalize(ns);
    profiler
}

#[test]
fn calibrate_refuses_synthetic_and_empty_or_invalid_observations() {
    let mut tuner = BrickTuner::with_pretrained();
    let orig_version = tuner.version().to_string();
    let err = tuner.calibrate().expect_err("synthetic calibrate() must fail loudly");
    assert!(
        matches!(err, TunerError::TrainingFailed(ref m) if m.contains("F-DS-05") && m.contains("calibrate_with_observations")),
        "unexpected error: {err}"
    );
    assert_eq!(tuner.version(), orig_version);
    assert!(tuner.hardware_identity().is_none());

    let lambda = lambda_rtx4090();
    let empty_err =
        tuner.calibrate_with_observations(&lambda, &[]).expect_err("empty observations must fail");
    assert!(matches!(empty_err, TunerError::InsufficientData(0)), "got: {empty_err}");
    assert!(tuner.hardware_identity().is_none());

    let feat = sample_features(1);
    for bad_tps in [0.0_f32, -12.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bad_err = tuner
            .calibrate_with_observations(&lambda, &[(feat.clone(), bad_tps)])
            .expect_err("non-finite or non-positive tps must fail");
        assert!(
            matches!(bad_err, TunerError::InvalidFeature(ref m) if m.contains("finite and > 0")),
            "bad_tps={bad_tps} got: {bad_err}"
        );
    }

    // Pretrained MAPE == 0.0 must not yield NaN improvement_pct
    let mut zero_mape_tuner = BrickTuner::new();
    zero_mape_tuner.throughput.mape = 0.0;
    let res = zero_mape_tuner
        .calibrate_with_observations(&lambda, &[(feat, 150.0)])
        .expect("valid real observation must calibrate");
    assert_eq!(res.improvement_pct, 0.0);
    assert_eq!(res.hardware_id, lambda.key());
    assert_eq!(res.num_benchmarks, 1);
    assert_eq!(zero_mape_tuner.hardware_identity(), Some(&lambda));
}

#[test]
fn yoga_vs_lambda_sm89_produce_distinct_keys_and_refuse_cross_sku_lookup() {
    let yoga = yoga_rtx4060_laptop();
    let lambda = lambda_rtx4090();

    assert_eq!(yoga.arch, "sm_89");
    assert_eq!(lambda.arch, "sm_89");
    assert_ne!(yoga, lambda);
    assert_eq!(yoga.key(), "sm_89:pci=0x28e0:sm=24:vram=8gb:bw=256gbps:drv=570:class=laptop-gpu");
    assert_eq!(
        lambda.key(),
        "sm_89:pci=0x2684:sm=128:vram=24gb:bw=1008gbps:drv=570:class=discrete-gpu"
    );
    assert_ne!(yoga.key(), lambda.key());

    // Every single one of the 7 fields must affect Eq, Hash, and key()
    let mut map = HashMap::new();
    map.insert(lambda.clone(), "lambda-policy");
    assert_eq!(map.get(&lambda), Some(&"lambda-policy"));
    assert_eq!(map.get(&yoga), None);

    let mut variants = vec![
        HardwareIdentity { arch: "sm_90".to_string(), ..lambda.clone() },
        HardwareIdentity { pci_device_id: 0x2685, ..lambda.clone() },
        HardwareIdentity { sm_count: 120, ..lambda.clone() },
        HardwareIdentity { vram_gb: 16, ..lambda.clone() },
        HardwareIdentity { mem_bw_gbps: 936, ..lambda.clone() },
        HardwareIdentity { driver_major: 560, ..lambda.clone() },
        HardwareIdentity { compute_class: "uma-gpu".to_string(), ..lambda.clone() },
    ];
    for v in variants.drain(..) {
        assert_ne!(v, lambda);
        assert_ne!(v.key(), lambda.key());
        assert_eq!(map.get(&v), None);
    }

    // BrickTuner cross-SKU refusal
    let feat = sample_features(4);
    let mut tuner = BrickTuner::with_pretrained();
    assert!(!tuner.matches_hardware(&lambda));
    assert!(tuner.recommend_for_hardware(&lambda, &feat).is_none());

    tuner
        .calibrate_with_observations(&lambda, &[(sample_features(1), 150.0), (feat.clone(), 420.0)])
        .expect("calibrate for lambda");
    assert!(tuner.matches_hardware(&lambda));
    assert!(tuner.recommend_for_hardware(&lambda, &feat).is_some());
    assert!(!tuner.matches_hardware(&yoga));
    assert!(tuner.recommend_for_hardware(&yoga, &feat).is_none());
}

#[test]
fn data_collector_keys_samples_by_hardware_identity_and_refuses_cross_attribution() {
    let yoga = yoga_rtx4060_laptop();
    let lambda = lambda_rtx4090();
    let profiler = make_profiler(1000, 5_000_000_000);
    let config = RunConfig::default();

    let mut collector = TunerDataCollector::new().with_hardware_identity(lambda.clone());
    collector.record(&profiler, &config, KernelType::TiledQ4K).expect("record sample");
    assert_eq!(collector.samples()[0].hardware_id, lambda.key());
    assert_eq!(collector.samples_for_hardware(&lambda).len(), 1);
    assert!(collector.samples_for_hardware(&yoga).is_empty());

    // Unbound collector stamps "unknown" and never matches a concrete GPU identity
    let mut unbound = TunerDataCollector::new();
    unbound.record(&profiler, &config, KernelType::TiledQ4K).expect("record unbound");
    assert_eq!(unbound.samples()[0].hardware_id, "unknown");
    assert!(unbound.samples_for_hardware(&lambda).is_empty());

    // train_if_ready propagates hardware_identity onto trained BrickTuner
    let mut ready = TunerDataCollector::new().with_hardware_identity(lambda.clone());
    for i in 0..TunerDataCollector::MIN_SAMPLES_FOR_TRAINING {
        let p = make_profiler(1000 + i as u64, 5_000_000_000);
        ready.record(&p, &config, KernelType::TiledQ4K).expect("record");
    }
    let trained = ready.train_if_ready().expect("ready to train");
    assert!(trained.matches_hardware(&lambda));
    assert!(!trained.matches_hardware(&yoga));
}

#[test]
fn from_capability_distinguishes_laptop_discrete_vulkan_and_cpu() {
    let base_cpu = CpuCapability {
        vendor: "AMD".to_string(),
        model: "Ryzen".to_string(),
        cores: 16,
        threads: 32,
        simd: SimdWidth::Avx2,
        base_freq_ghz: 3.5,
        peak_gflops: 500.0,
        memory_bw_gbps: 60.0,
    };
    let roofline =
        RooflineParams { cpu_arithmetic_intensity: 8.3, gpu_arithmetic_intensity: Some(80.0) };
    let make_cap = |gpu: Option<GpuCapability>| HardwareCapability {
        timestamp: "2026-12-20T00:00:00Z".to_string(),
        hostname: "host".to_string(),
        cpu: base_cpu.clone(),
        gpu,
        roofline: roofline.clone(),
        byte_budget: None,
    };

    let yoga_id = HardwareIdentity::from_capability(&make_cap(Some(GpuCapability {
        vendor: "NVIDIA".to_string(),
        model: "NVIDIA GeForce RTX 4060 Laptop GPU".to_string(),
        backend: GpuBackend::Cuda,
        compute_capability: Some("8.9".to_string()),
        peak_tflops_fp32: 15.0,
        peak_tflops_tensor: Some(120.0),
        memory_bw_gbps: 256.0,
        vram_gb: 8.0,
    })));
    assert_eq!(yoga_id.arch, "sm_89");
    assert_eq!(yoga_id.vram_gb, 8);
    assert_eq!(yoga_id.mem_bw_gbps, 256);
    assert_eq!(yoga_id.compute_class, "laptop-gpu");

    let lambda_id = HardwareIdentity::from_capability(&make_cap(Some(GpuCapability {
        vendor: "NVIDIA".to_string(),
        model: "NVIDIA GeForce RTX 4090".to_string(),
        backend: GpuBackend::Cuda,
        compute_capability: Some("8.9".to_string()),
        peak_tflops_fp32: 82.6,
        peak_tflops_tensor: Some(660.0),
        memory_bw_gbps: 1008.0,
        vram_gb: 24.0,
    })));
    assert_eq!(lambda_id.arch, "sm_89");
    assert_eq!(lambda_id.vram_gb, 24);
    assert_eq!(lambda_id.mem_bw_gbps, 1008);
    assert_eq!(lambda_id.compute_class, "discrete-gpu");
    assert_ne!(yoga_id.key(), lambda_id.key());

    let vulkan_id = HardwareIdentity::from_capability(&make_cap(Some(GpuCapability {
        vendor: "AMD".to_string(),
        model: "Radeon RX 7900".to_string(),
        backend: GpuBackend::Vulkan,
        compute_capability: None,
        peak_tflops_fp32: 61.0,
        peak_tflops_tensor: None,
        memory_bw_gbps: 960.0,
        vram_gb: 24.0,
    })));
    assert_eq!(vulkan_id.arch, "vulkan");
    assert_eq!(vulkan_id.compute_class, "discrete-gpu");

    let cpu_id = HardwareIdentity::from_capability(&make_cap(None));
    assert_eq!(cpu_id.arch, "avx2");
    assert_eq!(cpu_id.sm_count, 16);
    assert_eq!(cpu_id.vram_gb, 0);
    assert_eq!(cpu_id.mem_bw_gbps, 0);
    assert_eq!(cpu_id.compute_class, "cpu");
}
