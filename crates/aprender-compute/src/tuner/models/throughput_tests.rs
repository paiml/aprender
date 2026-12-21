use super::ThroughputRegressor;
use crate::tuner::data_collector::{TrainingSample, TunerDataCollector};
use crate::tuner::error::TunerError;
use crate::tuner::features::TunerFeatures;
use crate::tuner::types::{BottleneckClass, KernelType};

fn valid_dataset(n: usize, target: f32) -> Vec<(TunerFeatures, f32)> {
    (0..n).map(|_| (TunerFeatures::default(), target)).collect()
}

#[test]
fn train_enforces_min_samples_updates_mape_and_is_invariant_to_duplicate_count() {
    let mut reg = ThroughputRegressor::new();
    let initial_weights = reg.weights.clone();

    let err = reg.train(&valid_dataset(9, 100.0)).expect_err("9 samples must fail");
    assert!(matches!(err, TunerError::InsufficientData(9)));
    assert_eq!(reg.weights, initial_weights);
    assert_eq!(reg.sample_count, 0);

    // 10 vs 20 identical samples with zero initial weights & target=0.5:
    // predict_raw stays clamped at 1.0 => error=+0.5 every epoch => exact w[0]=-0.5, mape=0.5 (kills n -> n + 1)
    let mut reg10 = ThroughputRegressor::new();
    reg10.weights.fill(0.0);
    reg10.train(&valid_dataset(10, 0.5)).expect("10 valid samples must succeed");
    let mut reg20 = ThroughputRegressor::new();
    reg20.weights.fill(0.0);
    reg20.train(&valid_dataset(20, 0.5)).expect("20 valid samples must succeed");
    assert_eq!(reg10.sample_count, 10);
    assert_eq!(reg20.sample_count, 20);
    assert!((reg10.weights[0] - (-0.5_f32)).abs() < 1e-5);
    assert!((reg10.weights[0] - reg20.weights[0]).abs() < 1e-5);
    assert!((reg10.mape - 0.5_f32).abs() < 1e-5);
    assert!((reg10.mape - reg20.mape).abs() < 1e-5);

    // Non-default starting weights: kills MAPE loop using old self.weights, deleting self.mape = next_mape,
    // AND GD epoch loop using &self.weights instead of &next_weights (N1: true w[0]~-44.5 vs mutant ~-4994.5)
    let mut reg_nondefault = ThroughputRegressor::new();
    reg_nondefault.weights[0] = 5.0;
    reg_nondefault.mape = 0.99;
    let x = TunerFeatures::default().to_vector();
    let old_pred = reg_nondefault.predict_raw(&x);
    let old_mape = ((old_pred - 0.5_f32) / 1.0_f32).abs();

    // target = 0.5 exercises target.max(1.0) == 1.0 (kills removing .max(1.0))
    reg_nondefault.train(&valid_dataset(10, 0.5)).expect("target=0.5 must succeed");
    assert!(
        reg_nondefault.weights[0] > -100.0,
        "GD must read next_weights each epoch, got w[0]={}",
        reg_nondefault.weights[0]
    );
    let new_pred = reg_nondefault.predict_raw(&x);
    let expected_mape = ((new_pred - 0.5_f32) / 1.0_f32).abs();
    assert!((reg_nondefault.mape - expected_mape).abs() < 1e-5);
    assert!((reg_nondefault.mape - old_mape).abs() > 1e-2);
    assert!((reg_nondefault.mape - 0.99).abs() > 1e-2);

    // Unclamped predict_raw_with scale constant (* 1000.0) pinned directly (kills N2)
    let mut reg_scale = ThroughputRegressor::new();
    reg_scale.weights[0] = 0.5;
    assert_eq!(reg_scale.predict_raw(&[]), 500.0);

    // S1: non-clamped feature-weighted prediction (kills weights[i]*xi, -=, *->+)
    let mut reg_feat = ThroughputRegressor::new();
    reg_feat.weights.fill(0.0);
    reg_feat.weights[1] = 0.01;
    assert_eq!(reg_feat.predict_raw(&[0.5]), 5.0);

    // S2: feature-scaled gradient (model_params_b = 2.0 => x[0] = 2.0, target = 0.5 => w[1] = -1.0)
    let mut reg_grad = ThroughputRegressor::new();
    reg_grad.weights.fill(0.0);
    let mut feat_s2 = TunerFeatures::default();
    feat_s2.model_params_b = 2.0;
    let data_s2: Vec<_> = (0..10).map(|_| (feat_s2.clone(), 0.5_f32)).collect();
    reg_grad.train(&data_s2).expect("s2 train must succeed");
    assert!((reg_grad.weights[1] - (-1.0_f32)).abs() < 1e-5);

    // S3: subnormal positive target f32::from_bits(1) must be accepted by train()
    let mut reg_sub = ThroughputRegressor::new();
    reg_sub.train(&valid_dataset(10, f32::from_bits(1))).expect("subnormal target must succeed");

    // S4: deterministic negative residual (pred clamped at 1.0, target 5.0 => MAPE == 0.8, kills removing .abs())
    let mut reg_neg_res = ThroughputRegressor::new();
    reg_neg_res.weights[0] = -1000.0;
    reg_neg_res.train(&valid_dataset(10, 5.0)).expect("target=5.0 must succeed");
    assert!((reg_neg_res.mape - 0.8_f32).abs() < 1e-5);
}

#[test]
fn train_rejects_non_finite_non_positive_and_overflow_atomically() {
    let mut reg = ThroughputRegressor::new();
    let initial_weights = reg.weights.clone();
    let initial_mape = reg.mape;

    // Non-finite and non-positive targets rejected with exact error message
    for bad_target in [0.0_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut data = valid_dataset(10, 100.0);
        data[9].1 = bad_target;
        let err = reg.train(&data).expect_err("bad target must fail");
        assert!(
            matches!(err, TunerError::TrainingFailed(ref m) if m == "non-finite or non-positive target throughput"),
            "got {err:?}"
        );
        assert_eq!(reg.weights, initial_weights);
        assert_eq!(reg.mape, initial_mape);
        assert_eq!(reg.sample_count, 0);
    }

    // Non-finite feature at index 0 (model_params_b) kills .skip(1) mutant
    let mut data_idx0 = valid_dataset(10, 100.0);
    data_idx0[9].0.model_params_b = f32::NAN;
    let err0 = reg.train(&data_idx0).expect_err("non-finite index-0 feature must fail");
    assert!(
        matches!(err0, TunerError::TrainingFailed(ref m) if m == "non-finite feature value"),
        "got {err0:?}"
    );
    assert_eq!(reg.weights, initial_weights);

    // Non-finite feature at index 7 (seq_len_log) rejected with exact error message
    for bad_feat in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut data = valid_dataset(10, 100.0);
        data[9].0.seq_len_log = bad_feat;
        let err = reg.train(&data).expect_err("non-finite feature must fail");
        assert!(
            matches!(err, TunerError::TrainingFailed(ref m) if m == "non-finite feature value"),
            "got {err:?}"
        );
        assert_eq!(reg.weights, initial_weights);
        assert_eq!(reg.mape, initial_mape);
        assert_eq!(reg.sample_count, 0);
    }

    // Divergent/overflowing GD (f32::MAX target) fails atomically with exact error message
    let err = reg.train(&valid_dataset(10, f32::MAX)).expect_err("overflow must fail");
    assert!(
        matches!(err, TunerError::TrainingFailed(ref m) if m == "non-finite weights during training"),
        "got {err:?}"
    );
    assert_eq!(reg.weights, initial_weights);
    assert_eq!(reg.mape, initial_mape);
    assert_eq!(reg.sample_count, 0);
}

#[test]
fn data_collector_filters_invalid_samples_and_counts_valid_for_ready_to_train() {
    let mut collector = TunerDataCollector::new();
    let sample = |tps: f32, feat: TunerFeatures| TrainingSample {
        features: feat,
        throughput_tps: tps,
        best_kernel: KernelType::TiledQ4K,
        bottleneck: BottleneckClass::MemoryBound,
        timestamp: "2026-12-21T00:00:00Z".to_string(),
        hardware_id: "test".to_string(),
    };

    let min_samples = TunerDataCollector::MIN_SAMPLES_FOR_TRAINING;
    for _ in 0..(min_samples - 1) {
        collector.samples.push(sample(150.0, TunerFeatures::default()));
    }
    // Inject poisoned samples (0.0, negative, NaN, +Inf throughput, index-0 NaN & index-7 +Inf features)
    collector.samples.push(sample(0.0, TunerFeatures::default()));
    collector.samples.push(sample(-5.0, TunerFeatures::default()));
    collector.samples.push(sample(f32::NAN, TunerFeatures::default()));
    collector.samples.push(sample(f32::INFINITY, TunerFeatures::default()));
    let mut bad_feat0 = TunerFeatures::default();
    bad_feat0.model_params_b = f32::NAN;
    collector.samples.push(sample(150.0, bad_feat0));
    let mut bad_feat7 = TunerFeatures::default();
    bad_feat7.seq_len_log = f32::INFINITY;
    collector.samples.push(sample(150.0, bad_feat7));

    // Raw len is min_samples + 5, but only min_samples - 1 are valid -> not ready yet
    assert!(!collector.ready_to_train());
    assert!(collector.train_if_ready().is_none());

    // S3: Adding 1 valid subnormal sample f32::from_bits(1) reaches min_samples (kills >= MIN_POSITIVE)
    collector.samples.push(sample(f32::from_bits(1), TunerFeatures::default()));
    assert!(collector.ready_to_train());
    assert_eq!(collector.prepare_training_data().len(), min_samples);

    let trained = collector.train_if_ready().expect("valid samples must still train");
    assert_eq!(trained.sample_count, min_samples);

    // auto_retrain() (via prepare_weighted_training_data in drift.rs) also filters poisoned samples
    collector.enable_online_learning();
    let mut tuner = crate::tuner::BrickTuner::new();
    assert!(collector.auto_retrain(&mut tuner), "auto_retrain must succeed after filtering");
    assert_eq!(tuner.sample_count, min_samples);

    // Collector-level f32::MAX overflow: train_if_ready -> None, auto_retrain -> false, weights untouched
    let mut ovf_collector = TunerDataCollector::new();
    for _ in 0..min_samples {
        ovf_collector.samples.push(sample(f32::MAX, TunerFeatures::default()));
    }
    assert!(ovf_collector.train_if_ready().is_none());
    ovf_collector.enable_online_learning();
    let mut ovf_tuner = crate::tuner::BrickTuner::new();
    let orig_weights = ovf_tuner.throughput.weights.clone();
    assert!(!ovf_collector.auto_retrain(&mut ovf_tuner));
    assert_eq!(ovf_tuner.throughput.weights, orig_weights);
}
