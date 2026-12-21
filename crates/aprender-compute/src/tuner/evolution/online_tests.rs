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
fn observe_and_replay_reject_non_finite_and_overflow_atomically() {
    let mut learner = OnlineLearner::new();
    let n_features = learner.weights().len() - 1;
    let valid_features = vec![0.5_f32; n_features];

    // Seed nonzero velocity, ema_loss, num_updates, and replay_buffer before rejection checks
    learner.observe(&valid_features, 10.0);
    assert_eq!(learner.num_updates(), 1);
    assert_eq!(learner.replay_buffer.len(), 1);
    assert!(learner.ema_loss() > 0.0);
    assert!(learner.velocity.iter().any(|&v| v != 0.0));

    let seeded_weights = learner.weights().to_vec();
    let seeded_velocity = learner.velocity.clone();
    let seeded_ema = learner.ema_loss();

    // Dimension mismatch (too few or too many features) leaves nonzero state untouched
    for bad_dims in [vec![], vec![0.5_f32; n_features + 1]] {
        learner.observe(&bad_dims, 1.0);
        assert_eq!(learner.weights(), seeded_weights.as_slice());
        assert_eq!(learner.velocity, seeded_velocity);
        assert_eq!(learner.ema_loss(), seeded_ema);
        assert_eq!(learner.num_updates(), 1);
        assert_eq!(learner.replay_buffer.len(), 1);
    }

    // Non-finite targets leave nonzero state untouched
    for bad_target in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        learner.observe(&valid_features, bad_target);
        assert_eq!(learner.weights(), seeded_weights.as_slice());
        assert_eq!(learner.velocity, seeded_velocity);
        assert_eq!(learner.ema_loss(), seeded_ema);
        assert_eq!(learner.num_updates(), 1);
        assert_eq!(learner.replay_buffer.len(), 1);
    }

    // Non-finite feature at any index leaves nonzero state untouched
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad_features = valid_features.clone();
        bad_features[n_features - 1] = bad_val;
        learner.observe(&bad_features, 1.0);
        assert_eq!(learner.weights(), seeded_weights.as_slice());
        assert_eq!(learner.velocity, seeded_velocity);
        assert_eq!(learner.ema_loss(), seeded_ema);
        assert_eq!(learner.num_updates(), 1);
        assert_eq!(learner.replay_buffer.len(), 1);
    }

    // Overflowing SGD update (2.0 * error = -inf) leaves ALL nonzero state untouched
    learner.observe(&valid_features, f32::MAX);
    assert_eq!(learner.weights(), seeded_weights.as_slice());
    assert_eq!(learner.velocity, seeded_velocity);
    assert_eq!(learner.ema_loss(), seeded_ema);
    assert_eq!(learner.num_updates(), 1);
    assert_eq!(learner.replay_buffer.len(), 1);

    // Overflowing weight index >= 1 (weights[2] = +0.05 -> bias grad finite, grad[2] = +inf)
    let mut big_feat = vec![0.0_f32; n_features];
    big_feat[1] = 1e30_f32;
    learner.observe(&big_feat, 1.0);
    assert_eq!(learner.weights(), seeded_weights.as_slice());
    assert_eq!(learner.velocity, seeded_velocity);
    assert_eq!(learner.ema_loss(), seeded_ema);
    assert_eq!(learner.num_updates(), 1);
    assert_eq!(learner.replay_buffer.len(), 1);

    // replay_step() with nonzero velocity/ema_loss also rejects overflow atomically
    let mut replay_learner = OnlineLearner::new();
    replay_learner.observe(&valid_features, 10.0);
    assert!(replay_learner.ema_loss() > 0.0);
    assert!(replay_learner.velocity.iter().any(|&v| v != 0.0));
    replay_learner.replay_buffer[0] = (big_feat, 1.0);
    let replay_weights = replay_learner.weights().to_vec();
    let replay_velocity = replay_learner.velocity.clone();
    let replay_ema = replay_learner.ema_loss();

    replay_learner.replay_step();
    assert_eq!(replay_learner.weights(), replay_weights.as_slice());
    assert_eq!(replay_learner.velocity, replay_velocity);
    assert_eq!(replay_learner.ema_loss(), replay_ema);
    assert_eq!(replay_learner.num_updates(), 1);
    assert_eq!(replay_learner.replay_buffer.len(), 1);

    // Subsequent valid finite observation still updates normally
    learner.observe(&valid_features, 1.0);
    assert_eq!(learner.num_updates(), 2);
    assert_eq!(learner.replay_buffer.len(), 2);
    assert!(learner.weights().iter().all(|w| w.is_finite()));
    assert!(learner.ema_loss().is_finite());
}

#[test]
fn default_empty_learner_predict_returns_zero_without_panic() {
    let empty = OnlineLearner::default();
    assert_eq!(empty.predict(&[]), 0.0);
    assert_eq!(empty.predict(&[1.0, 2.0]), 0.0);
}

#[test]
fn valid_observe_and_replay_step_commit_exact_weight_updates() {
    // weights[0]=0.36, weights[1]=-0.18, weights[2]=0.05; features=[1.0, 2.0, 0.0, ...] => pred=0.28
    // target=1.28 => error=-1.0, grad[0]=-2, grad[1]=-2, grad[2]=-4 (x[1]=2.0 != 1.0), lr=0.001
    let mut learner = OnlineLearner::new();
    let n_features = learner.weights().len() - 1;
    let mut features = vec![0.0_f32; n_features];
    features[0] = 1.0;
    features[1] = 2.0;

    learner.observe(&features, 1.28);
    assert!((learner.weights()[0] - 0.362_f32).abs() < 1e-6);
    assert!((learner.weights()[1] - (-0.178_f32)).abs() < 1e-6);
    assert!((learner.weights()[2] - 0.054_f32).abs() < 1e-6);
    assert!((learner.velocity[0] - 0.002_f32).abs() < 1e-6);
    assert!((learner.velocity[1] - 0.002_f32).abs() < 1e-6);
    assert!((learner.velocity[2] - 0.004_f32).abs() < 1e-6);

    // replay_step replays oldest entry (replay_buffer[0], not last) with replay_lr=0.0001
    // => delta = +0.0002 on weights[0..=1] and +0.0004 on weights[2]
    let mut replay_learner = OnlineLearner::new();
    replay_learner.replay_buffer.push((features, 1.28));
    replay_learner.replay_buffer.push((vec![0.0_f32; n_features], 100.0));
    replay_learner.replay_step();
    assert!((replay_learner.weights()[0] - 0.3602_f32).abs() < 1e-6);
    assert!((replay_learner.weights()[1] - (-0.1798_f32)).abs() < 1e-6);
    assert!((replay_learner.weights()[2] - 0.0504_f32).abs() < 1e-6);
}

#[test]
fn predict_clamps_negative_and_observe_handles_replay_and_eviction() {
    // 1. predict() clamps negative raw dot product (0.36 + (-0.18)*10.0 = -1.44 -> 0.0)
    let learner = OnlineLearner::new();
    assert_eq!(learner.predict(&[10.0]), 0.0);
    assert!((learner.predict(&[1.0]) - 0.18_f32).abs() < 1e-6);

    // 2. Periodic replay fires on 10th update (num_updates % 10 == 0)
    let mut periodic = OnlineLearner::new();
    let n_features = periodic.weights().len() - 1;
    let mut features = vec![0.0_f32; n_features];
    features[0] = 1.0;
    for _ in 0..9 {
        periodic.observe(&features, 1.28);
    }
    let pred_before_10 = periodic.predict(&features);
    let err_10 = pred_before_10 - 1.28;
    let expected_v0_no_replay = 0.9 * periodic.velocity[0] - 0.001 * (2.0 * err_10);
    let expected_w0_no_replay = periodic.weights()[0] + expected_v0_no_replay;
    periodic.observe(&features, 1.28);
    assert_eq!(periodic.num_updates(), 10);
    assert!(
        (periodic.weights()[0] - expected_w0_no_replay).abs() > 1e-5,
        "10th observe must trigger replay_step changing weights[0]"
    );

    // 3. Replay buffer caps at 100 entries and evicts oldest (remove(0))
    let mut capped = OnlineLearner::new();
    for i in 1..=101 {
        capped.observe(&features, i as f32);
    }
    assert_eq!(capped.replay_buffer.len(), 100);
    assert_eq!(capped.replay_buffer[0].1, 2.0);
    assert_eq!(capped.replay_buffer[99].1, 101.0);
}
