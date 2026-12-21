use super::OnlineLearner;

#[test]
fn with_learning_rate_ignores_non_positive_and_non_finite() {
    let default_lr = OnlineLearner::new().learning_rate;
    assert_eq!(default_lr, 0.001);

    for bad_lr in [0.0_f32, -0.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let learner = OnlineLearner::new().with_learning_rate(bad_lr);
        assert_eq!(learner.learning_rate, default_lr, "bad lr {bad_lr} must be ignored");
    }

    let valid = OnlineLearner::new().with_learning_rate(0.05);
    assert_eq!(valid.learning_rate, 0.05);
}

#[test]
fn observe_rejects_non_finite_and_overflow_atomically() {
    let mut learner = OnlineLearner::new();
    let n_features = learner.weights().len() - 1;
    let valid_features = vec![0.5_f32; n_features];

    let initial_weights = learner.weights().to_vec();
    let initial_ema = learner.ema_loss();

    // Non-finite targets leave state untouched
    for bad_target in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        learner.observe(&valid_features, bad_target);
        assert_eq!(learner.weights(), initial_weights.as_slice());
        assert_eq!(learner.ema_loss(), initial_ema);
        assert_eq!(learner.num_updates(), 0);
    }

    // Non-finite feature at any index leaves state untouched
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad_features = valid_features.clone();
        bad_features[n_features - 1] = bad_val;
        learner.observe(&bad_features, 1.0);
        assert_eq!(learner.weights(), initial_weights.as_slice());
        assert_eq!(learner.ema_loss(), initial_ema);
        assert_eq!(learner.num_updates(), 0);
    }

    // Overflowing SGD update (2.0 * error = -inf) leaves ALL weights/velocity/ema/replay_buffer/num_updates untouched
    learner.observe(&valid_features, f32::MAX);
    assert_eq!(learner.weights(), initial_weights.as_slice());
    assert_eq!(learner.velocity, vec![0.0; initial_weights.len()]);
    assert_eq!(learner.ema_loss(), initial_ema);
    assert_eq!(learner.num_updates(), 0);
    assert!(learner.replay_buffer.is_empty());

    // Overflowing weight index >= 1 (weights[2] = +0.05 -> error ~5e28, bias grad finite, grad[2] = +inf) leaves ALL state untouched
    let mut big_feat = vec![0.0_f32; n_features];
    big_feat[1] = 1e30_f32;
    learner.observe(&big_feat, 1.0);
    assert_eq!(learner.weights(), initial_weights.as_slice());
    assert_eq!(learner.velocity, vec![0.0; initial_weights.len()]);
    assert_eq!(learner.ema_loss(), initial_ema);
    assert_eq!(learner.num_updates(), 0);
    assert!(learner.replay_buffer.is_empty());

    // replay_step() also rejects overflowing updates atomically without mutating state
    let mut replay_learner = OnlineLearner::new();
    let replay_initial = replay_learner.weights().to_vec();
    let replay_velocity = replay_learner.velocity.clone();
    let replay_ema = replay_learner.ema_loss();
    replay_learner.replay_buffer.push((big_feat, 1.0));
    replay_learner.replay_step();
    assert_eq!(replay_learner.weights(), replay_initial.as_slice());
    assert_eq!(replay_learner.velocity, replay_velocity);
    assert_eq!(replay_learner.ema_loss(), replay_ema);
    assert_eq!(replay_learner.num_updates(), 0);

    // Valid finite observation still updates normally
    learner.observe(&valid_features, 1.0);
    assert_eq!(learner.num_updates(), 1);
    assert_eq!(learner.replay_buffer.len(), 1);
    assert!(learner.weights().iter().all(|w| w.is_finite()));
    assert!(learner.ema_loss().is_finite());
}

#[test]
fn default_empty_learner_predict_returns_zero_without_panic() {
    let empty = OnlineLearner::default();
    assert_eq!(empty.predict(&[]), 0.0);
    assert_eq!(empty.predict(&[1.0, 2.0]), 0.0);
}
