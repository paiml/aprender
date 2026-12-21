use super::ThroughputRegressor;
use crate::tuner::error::TunerError;
use crate::tuner::features::TunerFeatures;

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

    // Non-finite and non-positive targets rejected without mutating state
    for bad_target in [0.0_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut data = valid_dataset(10, 100.0);
        data[9].1 = bad_target;
        let err = reg.train(&data).expect_err("bad target must fail");
        assert!(matches!(err, TunerError::TrainingFailed(_)), "got {err:?}");
        assert_eq!(reg.weights, initial_weights);
        assert_eq!(reg.mape, initial_mape);
        assert_eq!(reg.sample_count, 0);
    }

    // Non-finite feature value rejected without mutating state
    for bad_feat in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut data = valid_dataset(10, 100.0);
        data[9].0.model_params_b = bad_feat;
        let err = reg.train(&data).expect_err("non-finite feature must fail");
        assert!(matches!(err, TunerError::TrainingFailed(_)), "got {err:?}");
        assert_eq!(reg.weights, initial_weights);
        assert_eq!(reg.mape, initial_mape);
        assert_eq!(reg.sample_count, 0);
    }

    // Divergent/overflowing GD (f32::MAX target) fails atomically without mutating state
    let err = reg.train(&valid_dataset(10, f32::MAX)).expect_err("overflow must fail");
    assert!(matches!(err, TunerError::TrainingFailed(_)), "got {err:?}");
    assert_eq!(reg.weights, initial_weights);
    assert_eq!(reg.mape, initial_mape);
    assert_eq!(reg.sample_count, 0);
}
