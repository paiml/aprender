use super::*;

fn make_model(entries: &[(&str, Vec<f32>)]) -> Model {
    let mut model = HashMap::new();
    for (name, vals) in entries {
        model.insert((*name).to_string(), Tensor::from_vec(vals.clone(), false));
    }
    model
}

fn neg_l2_score(candidate: &Model, target: &Model) -> Result<f64, MergeError> {
    let mut sq_err = 0.0f64;
    for (name, target_t) in target {
        let cand_t = candidate
            .get(name)
            .ok_or_else(|| MergeError::IncompatibleArchitectures(format!("Missing {name}")))?;
        for (&a, &b) in cand_t.data().iter().zip(target_t.data().iter()) {
            let d = f64::from(a) - f64::from(b);
            sq_err += d * d;
        }
    }
    Ok(-sq_err)
}

#[test]
fn test_evo_config_validation_and_sigma_bound() {
    assert!(EvoMergeConfig::new(EvoMergeStrategy::Linear, 8, 10, 42).is_ok());
    assert!(EvoMergeConfig::new(EvoMergeStrategy::Linear, 0, 10, 42).is_err());
    assert!(EvoMergeConfig::new(EvoMergeStrategy::Linear, 8, 0, 42).is_err());

    let base_cfg = EvoMergeConfig::new(EvoMergeStrategy::Linear, 8, 10, 42).expect("valid");
    assert!(base_cfg.clone().with_initial_sigma(0.0).is_err());
    assert!(base_cfg.clone().with_initial_sigma(-0.5).is_err());
    assert!(base_cfg.clone().with_initial_sigma(f64::NAN).is_err());
    assert!(base_cfg.clone().with_initial_sigma(f64::INFINITY).is_err());
    assert!(base_cfg.clone().with_initial_sigma(1e5).is_err());
    assert!(base_cfg.with_initial_sigma(1e4).is_ok());
}

#[test]
fn test_evo_linear_monotonic_improvement_and_target_recovery() {
    let m1 = make_model(&[("l1", vec![10.0, 0.0, -5.0]), ("l2", vec![0.0, 10.0])]);
    let m2 = make_model(&[("l1", vec![0.0, 10.0, 5.0]), ("l2", vec![10.0, 0.0])]);
    let target = make_model(&[("l1", vec![8.0, 2.0, -3.0]), ("l2", vec![8.5, 1.5])]);

    let cfg = EvoMergeConfig::new(EvoMergeStrategy::Linear, 12, 30, 1234)
        .expect("valid config")
        .with_per_layer(true);

    let result =
        evolutionary_merge(&[m1, m2], None, &cfg, |m| neg_l2_score(m, &target)).expect("evo ok");
    assert_eq!(result.history.len(), 30);
    for w in result.history.windows(2) {
        assert!(w[1] >= w[0]);
    }
    assert!(result.best_score > result.history[0]);
    assert!(result.best_score > -0.1);
}

#[test]
fn test_evo_determinism_by_seed() {
    let m1 = make_model(&[("w", vec![1.0, 2.0, 3.0])]);
    let m2 = make_model(&[("w", vec![4.0, -1.0, 0.0])]);
    let target = make_model(&[("w", vec![2.0, 1.0, 2.0])]);

    let cfg = EvoMergeConfig::new(EvoMergeStrategy::Linear, 8, 12, 777).expect("valid config");
    let r1 =
        evolutionary_merge(&[m1.clone(), m2.clone()], None, &cfg, |m| neg_l2_score(m, &target))
            .expect("run 1 ok");
    let r2 =
        evolutionary_merge(&[m1, m2], None, &cfg, |m| neg_l2_score(m, &target)).expect("run 2 ok");

    assert_eq!(r1.best_score.to_bits(), r2.best_score.to_bits());
    assert_eq!(r1.best_params, r2.best_params);
    assert_eq!(r1.history, r2.history);
    assert_eq!(r1.best_model["w"].data(), r2.best_model["w"].data());
}

#[test]
fn test_evo_rejects_invalid_inputs_and_non_finite_scores() {
    let m1 = make_model(&[("w", vec![1.0, 2.0])]);
    let m2 = make_model(&[("w", vec![3.0, 4.0])]);
    let cfg = EvoMergeConfig::new(EvoMergeStrategy::Linear, 6, 5, 1).expect("valid");

    assert!(matches!(
        evolutionary_merge(&[], None, &cfg, |_| Ok(0.0)),
        Err(MergeError::InsufficientModels { min: 1, got: 0 })
    ));
    assert!(matches!(
        evolutionary_merge(&[m1.clone()], None, &cfg, |_| Ok(0.0)),
        Err(MergeError::InsufficientModels { min: 2, got: 1 })
    ));
    assert!(matches!(
        evolutionary_merge(&[m1.clone(), m2.clone()], None, &cfg, |_| Ok(f64::NAN)),
        Err(MergeError::InvalidConfig(_))
    ));
    assert!(matches!(
        evolutionary_merge(&[m1.clone(), m2.clone()], None, &cfg, |_| Ok(f64::INFINITY)),
        Err(MergeError::InvalidConfig(_))
    ));

    let nan_model = make_model(&[("w", vec![f32::NAN, 1.0])]);
    assert!(matches!(
        evolutionary_merge(&[nan_model, m2], None, &cfg, |_| Ok(0.0)),
        Err(MergeError::InvalidConfig(_))
    ));
}

#[test]
fn test_evo_supports_ties_dare_della_strategies_and_per_layer() {
    let base = make_model(&[("w", vec![0.0, 0.0, 0.0, 0.0])]);
    let m1 = make_model(&[("w", vec![2.0, 0.5, -1.0, 3.0])]);
    let m2 = make_model(&[("w", vec![1.0, -0.2, -2.0, 2.0])]);
    let target = make_model(&[("w", vec![1.5, 0.3, -1.5, 2.5])]);
    let models = vec![m1.clone(), m2.clone()];

    for strategy in [EvoMergeStrategy::Ties, EvoMergeStrategy::Dare, EvoMergeStrategy::Della] {
        let cfg = EvoMergeConfig::new(strategy, 6, 8, 99).expect("valid config");
        let res = evolutionary_merge(&models, Some(&base), &cfg, |m| neg_l2_score(m, &target))
            .expect("strategy merge ok");
        assert_eq!(res.history.len(), 8);
        assert!(res.best_score.is_finite());

        // Missing base must fail closed
        assert!(matches!(
            evolutionary_merge(&models, None, &cfg, |_| Ok(0.0)),
            Err(MergeError::InvalidConfig(_))
        ));
    }

    // Per-layer TIES recovery of single model m1 (verifies no k-fold overshoot)
    let ties_cfg = EvoMergeConfig::new(EvoMergeStrategy::Ties, 10, 25, 17)
        .expect("valid")
        .with_per_layer(true);
    let recovered =
        evolutionary_merge(&[m1.clone(), m2], Some(&base), &ties_cfg, |m| neg_l2_score(m, &m1))
            .expect("ties recovery ok");
    assert!(
        recovered.best_score > -0.5,
        "expected close single-model recovery without k-fold overshoot, got {}",
        recovered.best_score
    );
}
