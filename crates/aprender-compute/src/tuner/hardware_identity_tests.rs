//! Unit tests for SRL-00: HardwareIdentity keying (F-DS-03) and synthetic calibration refusal (F-DS-05).

use std::collections::HashMap;

use crate::brick::{BrickId, BrickProfiler};
use crate::tuner::{
    BrickTuner, HardwareIdentity, KernelType, OnlineLearner, QuantType, RunConfig,
    TunerDataCollector, TunerError, TunerFeatures,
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
fn calibrate_refuses_synthetic_empty_subnormal_nan_and_invalid_identities() {
    let mut tuner = BrickTuner::with_pretrained();
    let orig_version = tuner.version().to_string();
    let err = tuner.calibrate().expect_err("synthetic calibrate() must fail loudly");
    assert!(
        matches!(err, TunerError::TrainingFailed(ref m) if m.contains("F-DS-05") && m.contains("calibrate_with_observations")),
        "unexpected error: {err}"
    );
    assert_eq!(tuner.version(), orig_version);

    let lambda = lambda_rtx4090();
    let empty_err =
        tuner.calibrate_with_observations(&lambda, &[]).expect_err("empty observations must fail");
    assert!(matches!(empty_err, TunerError::InsufficientData(0)), "got: {empty_err}");

    // N1: Subnormal (1e-40), below-floor (9e-7), zero, negative, NaN, +/-Inf throughput rejected
    let feat = sample_features(1);
    for bad_tps in [0.0_f32, -12.5, 1e-40_f32, 9e-7_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
    {
        let bad_err = tuner
            .calibrate_with_observations(&lambda, &[(feat.clone(), bad_tps)])
            .expect_err("invalid tps must fail");
        assert!(
            matches!(bad_err, TunerError::InvalidFeature(ref m) if m.contains(">= 1e-6")),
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
            matches!(bad_err, TunerError::InvalidFeature(ref m) if m.contains("finite features")),
            "bad_feat_val={bad_feat_val} got: {bad_err}"
        );
    }

    // N2: Invalid GPU and spoofed CPU identities rejected
    let cpu = HardwareIdentity::local_cpu();
    assert!(cpu.sm_count >= 1, "local_cpu sm_count must be >= 1");
    assert!(cpu.validate().is_ok());
    let invalid_ids = [
        HardwareIdentity { sm_count: 0, ..cpu.clone() },
        HardwareIdentity { arch: String::new(), ..lambda.clone() },
        HardwareIdentity { compute_class: String::new(), ..lambda.clone() },
        HardwareIdentity { arch: "sm:89".to_string(), ..lambda.clone() },
        HardwareIdentity { compute_class: "discrete:gpu".to_string(), ..lambda.clone() },
        HardwareIdentity { pci_device_id: 0, ..lambda.clone() },
        HardwareIdentity { sm_count: 0, ..lambda.clone() },
        HardwareIdentity { vram_gb: 0, ..lambda.clone() },
        HardwareIdentity { mem_bw_gbps: 0, ..lambda.clone() },
        HardwareIdentity { driver_major: 0, ..lambda.clone() },
        HardwareIdentity { arch: "sm_89".to_string(), ..cpu.clone() },
        HardwareIdentity { arch: "gfx1100".to_string(), ..cpu.clone() },
        HardwareIdentity { pci_device_id: 0x2684, ..cpu.clone() },
        HardwareIdentity { vram_gb: 24, ..cpu.clone() },
        HardwareIdentity { mem_bw_gbps: 1008, ..cpu.clone() },
        HardwareIdentity { driver_major: 570, ..cpu.clone() },
    ];
    for bad_id in invalid_ids {
        assert!(
            tuner.calibrate_with_observations(&bad_id, &[(feat.clone(), 150.0)]).is_err(),
            "bad_id={bad_id:?} must fail closed"
        );
    }

    // N6: Pin exact weights & MAPE (including 0.0 prior MAPE -> 0.0 improvement_pct)
    let mut ref_learner = OnlineLearner::new().with_learning_rate(0.01);
    for _ in 0..10 {
        ref_learner.observe(&feat.to_vector(), 150.0);
    }
    let expected_weights = ref_learner.weights().to_vec();
    let expected_mape = ((ref_learner.predict(&feat.to_vector()) - 150.0) / 150.0).abs();

    let mut zero_mape_tuner = BrickTuner::new();
    zero_mape_tuner.throughput.mape = 0.0;
    let res = zero_mape_tuner
        .calibrate_with_observations(&lambda, &[(feat.clone(), 150.0)])
        .expect("valid real observation must calibrate");
    assert_eq!(res.throughput_weights, expected_weights);
    assert_eq!(res.local_mape, expected_mape);
    assert_eq!(res.improvement_pct, 0.0);
    assert_eq!(res.hardware_id, lambda.key());
    assert_eq!(res.num_benchmarks, 1);

    // Normal floor boundary 1e-6 succeeds with finite MAPE
    let floor_res = zero_mape_tuner
        .calibrate_with_observations(&cpu, &[(feat, 1e-6_f32)])
        .expect("1e-6 floor must succeed");
    assert!(floor_res.local_mape.is_finite());
}

#[test]
fn yoga_vs_lambda_sm89_distinct_keys_strict_parse_key_and_cross_sku_refusal() {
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

    // All 7 fields affect Eq, Hash, and key()
    let mut map = HashMap::new();
    map.insert(lambda.clone(), "lambda-policy");
    assert_eq!(map.get(&lambda), Some(&"lambda-policy"));
    assert_eq!(map.get(&yoga), None);

    for v in [
        HardwareIdentity { arch: "sm_90".to_string(), ..lambda.clone() },
        HardwareIdentity { pci_device_id: 0x2685, ..lambda.clone() },
        HardwareIdentity { sm_count: 120, ..lambda.clone() },
        HardwareIdentity { vram_gb: 16, ..lambda.clone() },
        HardwareIdentity { mem_bw_gbps: 936, ..lambda.clone() },
        HardwareIdentity { driver_major: 560, ..lambda.clone() },
        HardwareIdentity { compute_class: "uma-gpu".to_string(), ..lambda.clone() },
    ] {
        assert_ne!(v, lambda);
        assert_ne!(v.key(), lambda.key());
        assert_eq!(map.get(&v), None);
    }

    // BrickTuner cross-SKU refusal + live BrickProfiler caller
    let feat = sample_features(4);
    let mut tuner = BrickTuner::with_pretrained();
    assert!(tuner.recommend_for_hardware(&lambda, &feat).is_none());
    tuner
        .calibrate_with_observations(&lambda, &[(sample_features(1), 150.0), (feat.clone(), 420.0)])
        .expect("calibrate for lambda");
    assert!(tuner.recommend_for_hardware(&lambda, &feat).is_some());
    assert!(tuner.recommend_for_hardware(&yoga, &feat).is_none());

    let profiler = make_profiler(1000, 5_000_000_000);
    let cfg = RunConfig::default();
    assert!(profiler.recommend_for(&cfg, &tuner, &lambda).is_some());
    assert!(profiler.recommend_for(&cfg, &tuner, &yoga).is_none());
    assert!(profiler.recommend_for(&cfg, &tuner, &HardwareIdentity::local_cpu()).is_none());
}

#[test]
fn data_collector_persists_empty_identity_filters_mixed_and_refuses_mixed_unbound_training() {
    let yoga = yoga_rtx4060_laptop();
    let lambda = lambda_rtx4090();
    let profiler = make_profiler(1000, 5_000_000_000);
    let config = RunConfig::default();

    let dir = std::env::temp_dir().join(format!("srl00_r2_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create test dir");

    // N3: Empty bound collector MUST preserve identity across save_apr/load_apr AND to_json/from_json
    let empty_bound =
        TunerDataCollector::new().with_hardware_identity(lambda.clone()).expect("bind");
    let empty_apr = dir.join("empty_lambda.apr");
    empty_bound.save_apr(&empty_apr).expect("save empty bound apr");
    let mut reloaded_empty_apr = TunerDataCollector::load_apr(&empty_apr).expect("load empty apr");
    reloaded_empty_apr
        .record(&profiler, &config, KernelType::TiledQ4K)
        .expect("record after empty apr");
    assert_eq!(reloaded_empty_apr.samples_for_hardware(&lambda).len(), 1);
    assert!(reloaded_empty_apr.samples_for_hardware(&yoga).is_empty());

    let empty_json = empty_bound.to_json().expect("empty bound json");
    let mut reloaded_empty_json =
        TunerDataCollector::from_json(&empty_json).expect("load empty json");
    reloaded_empty_json
        .record(&profiler, &config, KernelType::TiledQ4K)
        .expect("record after empty json");
    assert_eq!(reloaded_empty_json.samples_for_hardware(&lambda).len(), 1);

    // Mixed-hardware pool + exact MIN_SAMPLES boundary (N-1 vs N)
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
    let feat = sample_features(1);
    assert!(trained.recommend_for_hardware(&lambda, &feat).is_some());
    assert!(trained.recommend_for_hardware(&yoga, &feat).is_none());

    // N5: Unbound mixed-hardware collector MUST fail closed (refuse training across mixed SKUs)
    let mut unbound_mixed = TunerDataCollector::new();
    unbound_mixed.merge(&mixed);
    assert!(
        unbound_mixed.train_if_ready().is_none(),
        "unbound mixed-hardware pool must refuse training (F-DS-03)"
    );

    // Host-mismatch verification in load_verified (driver 560 cache refused on driver 570 host)
    let lambda_drv560 = HardwareIdentity { driver_major: 560, ..lambda.clone() };
    let mut drv560_c =
        TunerDataCollector::new().with_hardware_identity(lambda_drv560.clone()).expect("bind 560");
    drv560_c.record(&profiler, &config, KernelType::TiledQ4K).expect("record 560");
    let drv560_apr = dir.join("drv560.apr");
    drv560_c.save_apr(&drv560_apr).expect("save 560");
    let mismatched = TunerDataCollector::load_verified(&drv560_apr, &lambda);
    assert!(mismatched.is_empty(), "mismatched host identity must reset to empty collector");
    let matched = TunerDataCollector::load_verified(&drv560_apr, &lambda_drv560);
    assert_eq!(matched.samples_for_hardware(&lambda_drv560).len(), 1);

    // Legacy unbound cache (hardware_identity: None) must ALSO fail closed (reset to empty)
    let mut legacy = TunerDataCollector::new();
    legacy.record(&profiler, &config, KernelType::TiledQ4K).expect("record legacy");
    let legacy_apr = dir.join("legacy_unbound.apr");
    legacy.save_apr(&legacy_apr).expect("save legacy");
    let legacy_loaded = TunerDataCollector::load_verified(&legacy_apr, &lambda);
    assert!(legacy_loaded.is_empty(), "legacy unbound cache (None identity) must reset to empty");

    // Golden byte & CRC32 stability for typed f32 serialization (shortest repr 0.1, not f64 widening)
    let mut golden =
        TunerDataCollector::new().with_hardware_identity(lambda.clone()).expect("bind");
    let p_tenth = make_profiler(1, 10_000_000_000); // 1 tok / 10s = 0.1 f32 tok/s
    golden.record(&p_tenth, &config, KernelType::TiledQ4K).expect("record 0.1");
    let golden_json = golden.to_json().expect("golden json");
    assert!(
        golden_json.contains("\"throughput_tps\": 0.1,"),
        "typed f32 serialization must emit shortest repr 0.1 (no f64 widening), got: {golden_json}"
    );
    let golden_apr = dir.join("golden.apr");
    golden.save_apr(&golden_apr).expect("save golden apr");
    let raw = std::fs::read(&golden_apr).expect("read golden apr");
    assert_eq!(&raw[0..4], b"APR2");
    let payload_len = u32::from_le_bytes(raw[4..8].try_into().expect("len")) as usize;
    let payload = &raw[8..8 + payload_len];
    let stored_crc =
        u32::from_le_bytes(raw[8 + payload_len..12 + payload_len].try_into().expect("crc"));
    assert_eq!(stored_crc, crate::tuner::helpers::crc32_hash(payload));
    assert!(
        std::str::from_utf8(payload).expect("utf8").contains("\"throughput_tps\":0.1,"),
        "compact APR2 payload must contain shortest f32 repr 0.1"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
