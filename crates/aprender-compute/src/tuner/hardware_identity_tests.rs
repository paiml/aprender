//! Unit tests for SRL-00: HardwareIdentity keying (F-DS-03) and synthetic calibration refusal (F-DS-05).

use std::collections::HashMap;

use crate::brick::{BrickId, BrickProfiler};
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

fn cpu_identity() -> HardwareIdentity {
    HardwareIdentity {
        arch: "avx2".to_string(),
        pci_device_id: 0,
        sm_count: 16,
        vram_gb: 0,
        mem_bw_gbps: 0,
        driver_major: 0,
        compute_class: "cpu".to_string(),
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
fn calibrate_refuses_synthetic_empty_nan_features_and_incomplete_gpu_identity() {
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

    // Non-finite or non-positive throughput rejected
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

    // Non-finite feature vectors (NaN / +Inf / -Inf) rejected
    for bad_feat_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad_feat = sample_features(1);
        bad_feat.batch_size_norm = bad_feat_val;
        let bad_err = tuner
            .calibrate_with_observations(&lambda, &[(bad_feat, 150.0)])
            .expect_err("non-finite feature must fail");
        assert!(
            matches!(bad_err, TunerError::InvalidFeature(ref m) if m.contains("features must be finite")),
            "bad_feat_val={bad_feat_val} got: {bad_err}"
        );
    }

    // GPU HardwareIdentity with ANY zeroed F-DS-03 discriminator or empty arch/class must fail closed
    let invalid_ids = [
        HardwareIdentity { arch: String::new(), ..lambda.clone() },
        HardwareIdentity { compute_class: String::new(), ..lambda.clone() },
        HardwareIdentity { pci_device_id: 0, ..lambda.clone() },
        HardwareIdentity { sm_count: 0, ..lambda.clone() },
        HardwareIdentity { vram_gb: 0, ..lambda.clone() },
        HardwareIdentity { mem_bw_gbps: 0, ..lambda.clone() },
        HardwareIdentity { driver_major: 0, ..lambda.clone() },
    ];
    for bad_id in invalid_ids {
        let err = tuner
            .calibrate_with_observations(&bad_id, &[(feat.clone(), 150.0)])
            .expect_err("incomplete GPU identity must fail closed");
        assert!(matches!(err, TunerError::InvalidFeature(_)), "bad_id={bad_id:?} got: {err}");
    }

    // CPU identity with zero PCI/VRAM/driver is valid
    let mut cpu_tuner = BrickTuner::new();
    let cpu = cpu_identity();
    let cpu_res = cpu_tuner
        .calibrate_with_observations(&cpu, &[(feat.clone(), 22.0)])
        .expect("CPU identity valid");
    assert_eq!(cpu_res.hardware_id, cpu.key());

    // Pretrained MAPE == 0.0 yields 0.0 improvement_pct (not NaN) and updates weights
    let mut zero_mape_tuner = BrickTuner::new();
    let before = zero_mape_tuner.throughput.weights.clone();
    zero_mape_tuner.throughput.mape = 0.0;
    let res = zero_mape_tuner
        .calibrate_with_observations(&lambda, &[(feat, 150.0)])
        .expect("valid real observation must calibrate");
    assert_eq!(res.improvement_pct, 0.0);
    assert_ne!(res.throughput_weights, before);
    assert!(res.local_mape.is_finite() && res.local_mape >= 0.0);
    assert_eq!(res.hardware_id, lambda.key());
    assert_eq!(res.num_benchmarks, 1);
    assert_eq!(zero_mape_tuner.hardware_identity(), Some(&lambda));
}

#[test]
fn yoga_vs_lambda_sm89_produce_distinct_keys_parse_roundtrip_and_refuse_cross_sku() {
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
    assert_eq!(HardwareIdentity::parse_key(&yoga.key()), Some(yoga.clone()));
    assert_eq!(HardwareIdentity::parse_key(&lambda.key()), Some(lambda.clone()));
    assert_eq!(HardwareIdentity::parse_key("unknown"), None);
    assert_eq!(HardwareIdentity::parse_key("sm_89:pci=0x2684:sm=128"), None);
    assert_eq!(
        HardwareIdentity::parse_key(
            "sm_89:pci=0x2684:sm=128:vram=24gb:bw=1008gbps:drv=570:class=discrete-gpu:extra"
        ),
        None
    );

    // Every single one of the 7 fields must affect Eq, Hash, and key()
    let mut map = HashMap::new();
    map.insert(lambda.clone(), "lambda-policy");
    assert_eq!(map.get(&lambda), Some(&"lambda-policy"));
    assert_eq!(map.get(&yoga), None);

    let variants = [
        HardwareIdentity { arch: "sm_90".to_string(), ..lambda.clone() },
        HardwareIdentity { pci_device_id: 0x2685, ..lambda.clone() },
        HardwareIdentity { sm_count: 120, ..lambda.clone() },
        HardwareIdentity { vram_gb: 16, ..lambda.clone() },
        HardwareIdentity { mem_bw_gbps: 936, ..lambda.clone() },
        HardwareIdentity { driver_major: 560, ..lambda.clone() },
        HardwareIdentity { compute_class: "uma-gpu".to_string(), ..lambda.clone() },
    ];
    for v in variants {
        assert_ne!(v, lambda);
        assert_ne!(v.key(), lambda.key());
        assert_eq!(map.get(&v), None);
    }

    // BrickTuner cross-SKU refusal
    let feat = sample_features(4);
    let mut tuner = BrickTuner::with_pretrained();
    assert!(tuner.recommend_for_hardware(&lambda, &feat).is_none());

    tuner
        .calibrate_with_observations(&lambda, &[(sample_features(1), 150.0), (feat.clone(), 420.0)])
        .expect("calibrate for lambda");
    assert!(tuner.recommend_for_hardware(&lambda, &feat).is_some());
    assert!(tuner.recommend_for_hardware(&yoga, &feat).is_none());
}

#[test]
fn data_collector_filters_mixed_hardware_enforces_min_samples_and_persists_identity() {
    let yoga = yoga_rtx4060_laptop();
    let lambda = lambda_rtx4090();
    let profiler = make_profiler(1000, 5_000_000_000);
    let config = RunConfig::default();

    // 1. APR and JSON round-trip MUST preserve bound hardware_identity across reloads
    let dir = std::env::temp_dir().join(format!("srl00_hw_id_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create test dir");
    let apr_path = dir.join("lambda.apr");
    let mut c = TunerDataCollector::new().with_hardware_identity(lambda.clone());
    c.record(&profiler, &config, KernelType::TiledQ4K).expect("record 1");
    c.save_apr(&apr_path).expect("save_apr");

    let mut reloaded_apr = TunerDataCollector::load_apr(&apr_path).expect("load_apr");
    reloaded_apr.record(&profiler, &config, KernelType::TiledQ4K).expect("record 2");
    assert_eq!(reloaded_apr.samples_for_hardware(&lambda).len(), 2);
    assert!(reloaded_apr.samples_for_hardware(&yoga).is_empty());

    let json = c.to_json().expect("to_json");
    let mut reloaded_json = TunerDataCollector::from_json(&json).expect("from_json");
    reloaded_json.record(&profiler, &config, KernelType::TiledQ4K).expect("record json 2");
    assert_eq!(reloaded_json.samples_for_hardware(&lambda).len(), 2);

    // 2. Mixed-hardware pool + exact MIN_SAMPLES boundary (N-1 vs N)
    let mut yoga_c = TunerDataCollector::new().with_hardware_identity(yoga.clone());
    for i in 0..10 {
        let p = make_profiler(500 + i as u64, 5_000_000_000);
        yoga_c.record(&p, &config, KernelType::TiledQ4K).expect("record yoga");
    }
    let mut mixed = TunerDataCollector::new().with_hardware_identity(lambda.clone());
    mixed.merge(&yoga_c);
    // Add MIN_SAMPLES - 1 lambda samples: total len is MIN_SAMPLES + 9, but matched lambda is N-1 -> MUST return None
    for i in 0..(TunerDataCollector::MIN_SAMPLES_FOR_TRAINING - 1) {
        let p = make_profiler(1000 + i as u64, 5_000_000_000);
        mixed.record(&p, &config, KernelType::TiledQ4K).expect("record lambda");
    }
    assert_eq!(
        mixed.samples_for_hardware(&lambda).len(),
        TunerDataCollector::MIN_SAMPLES_FOR_TRAINING - 1
    );
    assert!(
        mixed.train_if_ready().is_none(),
        "N-1 matching samples + 10 foreign samples must NOT trigger training"
    );

    // Add the Nth lambda sample -> trains ONLY on the N lambda samples, excluding the 10 yoga samples
    mixed.record(&profiler, &config, KernelType::TiledQ4K).expect("record Nth lambda");
    let trained = mixed.train_if_ready().expect("N matching lambda samples must train");
    assert_eq!(trained.hardware_identity(), Some(&lambda));
    assert_eq!(
        trained.sample_count,
        TunerDataCollector::MIN_SAMPLES_FOR_TRAINING,
        "foreign yoga samples must be excluded from training"
    );
    let feat = sample_features(1);
    assert!(trained.recommend_for_hardware(&lambda, &feat).is_some());
    assert!(trained.recommend_for_hardware(&yoga, &feat).is_none());

    // Reloading a mixed-hardware file must fail closed (identity = None, next record = "unknown")
    let mixed_path = dir.join("mixed.apr");
    mixed.save_apr(&mixed_path).expect("save mixed");
    let mut reloaded_mixed = TunerDataCollector::load_apr(&mixed_path).expect("load mixed");
    reloaded_mixed
        .record(&profiler, &config, KernelType::TiledQ4K)
        .expect("record after mixed load");
    assert_eq!(reloaded_mixed.samples().last().unwrap().hardware_id, "unknown");
    let _ = std::fs::remove_dir_all(&dir);
}
