use super::ThroughputRegressor;
use crate::tuner::data_collector::{TrainingSample, TunerDataCollector};
use crate::tuner::error::TunerError;
use crate::tuner::features::TunerFeatures;
use crate::tuner::types::{BottleneckClass, KernelType};

fn valid_dataset(n: usize, target: f32) -> Vec<(TunerFeatures, f32)> {
    (0..n).map(|_| (TunerFeatures::default(), target)).collect()
}

#[test]
fn train_enforces_min_samples_and_updates_weights_on_valid_data() {
    let mut reg = ThroughputRegressor::new();
    let initial_weights = reg.weights.clone();

    let err = reg.train(&valid_dataset(9, 100.0)).expect_err("9 samples must fail");
    assert!(matches!(err, TunerError::InsufficientData(9)));
    assert_eq!(reg.weights, initial_weights);
    assert_eq!(reg.sample_count, 0);

    reg.train(&valid_dataset(10, 100.0)).expect("10 valid samples must succeed");
    assert_eq!(reg.sample_count, 10);
    assert_ne!(reg.weights, initial_weights);
    assert!(reg.weights.iter().all(|w| w.is_finite()));
    assert!(reg.mape.is_finite());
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

    // Non-finite feature value (at index 0 and index >= 1) rejected with exact error message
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
        matches!(err, TunerError::TrainingFailed(ref m) if m == "non-finite weights or MAPE during training"),
        "got {err:?}"
    );
    assert_eq!(reg.weights, initial_weights);
    assert_eq!(reg.mape, initial_mape);
    assert_eq!(reg.sample_count, 0);
}

#[test]
fn data_collector_filters_invalid_samples_so_train_if_ready_succeeds() {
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
    for _ in 0..min_samples {
        collector.samples.push(sample(150.0, TunerFeatures::default()));
    }
    // Inject poisoned samples (zero/NaN throughput and NaN feature)
    collector.samples.push(sample(0.0, TunerFeatures::default()));
    collector.samples.push(sample(f32::NAN, TunerFeatures::default()));
    let mut bad_feat = TunerFeatures::default();
    bad_feat.seq_len_log = f32::INFINITY;
    collector.samples.push(sample(150.0, bad_feat));

    assert_eq!(collector.prepare_training_data().len(), min_samples);
    let trained = collector.train_if_ready().expect("valid samples must still train");
    assert_eq!(trained.sample_count, min_samples);

    // auto_retrain() (via prepare_weighted_training_data in drift.rs) also filters poisoned samples
    collector.enable_online_learning();
    let mut tuner = crate::tuner::BrickTuner::new();
    assert!(collector.auto_retrain(&mut tuner), "auto_retrain must succeed after filtering");
    assert_eq!(tuner.sample_count, min_samples);
}
