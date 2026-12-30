use super::*;

fn make_model(entries: &[(&str, Vec<f32>)]) -> Model {
    let mut model = HashMap::new();
    for (name, vals) in entries {
        model.insert((*name).to_string(), Tensor::from_vec(vals.clone(), false));
    }
    model
}

#[test]
fn test_della_config_validation_and_window_invariant() {
    assert!(DellaConfig::new(0.5, 0.2, 42).is_ok());
    assert!(DellaConfig::new(0.0, 0.0, 0).is_ok());
    assert!(DellaConfig::new(0.5, 0.8, 7).is_ok());

    // Violates [p - eps/2, p + eps/2] ⊂ [0, 1)
    assert!(DellaConfig::new(0.0, 1.0, 1).is_err());
    assert!(DellaConfig::new(0.0, 0.01, 1).is_err());
    assert!(DellaConfig::new(0.9, 0.5, 1).is_err());
    assert!(DellaConfig::new(0.99, 0.1, 1).is_err());
    assert!(DellaConfig::new(0.5, 1.0, 1).is_err());

    // Invalid drop_rate
    assert!(DellaConfig::new(-0.01, 0.0, 1).is_err());
    assert!(DellaConfig::new(1.0, 0.0, 1).is_err());
    assert!(DellaConfig::new(f32::NAN, 0.1, 1).is_err());
    assert!(DellaConfig::new(f32::INFINITY, 0.1, 1).is_err());

    // Invalid epsilon
    assert!(DellaConfig::new(0.5, -0.1, 1).is_err());
    assert!(DellaConfig::new(0.5, 1.1, 1).is_err());
    assert!(DellaConfig::new(0.5, f32::NAN, 1).is_err());

    // Invalid lambda
    let valid = DellaConfig::new(0.5, 0.2, 1).expect("valid config");
    assert!(valid.clone().with_lambda(0.0).is_err());
    assert!(valid.clone().with_lambda(-1.0).is_err());
    assert!(valid.clone().with_lambda(f32::NAN).is_err());
    assert!(valid.with_lambda(f32::INFINITY).is_err());
}

#[test]
fn test_della_determinism_by_seed() {
    let base = make_model(&[("w1", vec![0.0; 16]), ("w2", vec![1.0; 8])]);
    let m1 = make_model(&[
        ("w1", (1..=16).map(|i| i as f32 * 0.5).collect()),
        ("w2", (1..=8).map(|i| 1.0 + i as f32 * 0.25).collect()),
    ]);
    let m2 = make_model(&[
        ("w1", (1..=16).map(|i| -(i as f32) * 0.3 + 2.0).collect()),
        ("w2", (1..=8).map(|i| 1.0 + (9 - i) as f32 * 0.2).collect()),
    ]);

    let cfg_a = DellaConfig::new(0.5, 0.4, 12345).expect("valid config");
    let cfg_b = DellaConfig::new(0.5, 0.4, 12345).expect("valid config");
    let cfg_diff = DellaConfig::new(0.5, 0.4, 99999).expect("valid config");

    let r1 = della_merge(&[m1.clone(), m2.clone()], &base, &cfg_a).expect("merge ok");
    let r2 = della_merge(&[m1.clone(), m2.clone()], &base, &cfg_b).expect("merge ok");
    let r3 = della_merge(&[m1, m2], &base, &cfg_diff).expect("merge ok");

    for key in ["w1", "w2"] {
        assert_eq!(r1[key].data(), r2[key].data(), "identical seed must match bit-for-bit");
    }
    assert_ne!(r1["w1"].data(), r3["w1"].data(), "different seeds should diverge");
}

#[test]
fn test_della_high_magnitude_preservation_bias() {
    let n = 100;
    let base = make_model(&[("w", vec![0.0; n])]);
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        if i < n / 2 {
            vals.push(10.0 + i as f32);
        } else {
            vals.push(0.01 * (i - n / 2 + 1) as f32);
        }
    }
    let model = make_model(&[("w", vals)]);

    let mut high_kept = 0usize;
    let mut low_kept = 0usize;
    let trials = 200u64;

    for seed in 0..trials {
        let cfg = DellaConfig::new(0.5, 0.8, seed).expect("valid config");
        let merged = della_merge(&[model.clone()], &base, &cfg).expect("merge ok");
        let data = merged["w"].data();
        for i in 0..n / 2 {
            if data[i] != 0.0 {
                high_kept += 1;
            }
        }
        for i in n / 2..n {
            if data[i] != 0.0 {
                low_kept += 1;
            }
        }
    }

    let high_rate = high_kept as f64 / ((n / 2) as f64 * trials as f64);
    let low_rate = low_kept as f64 / ((n / 2) as f64 * trials as f64);
    assert!(
        high_rate > low_rate + 0.25,
        "expected strong high-magnitude survival bias: high_rate={high_rate:.3}, low_rate={low_rate:.3}"
    );
}

#[test]
fn test_della_zero_drop_recovers_sign_elected_mean() {
    let base = make_model(&[("w", vec![1.0, 2.0, 3.0])]);
    let m1 = make_model(&[("w", vec![3.0, 4.0, 1.0])]);
    let m2 = make_model(&[("w", vec![5.0, 1.0, 2.0])]);

    let cfg = DellaConfig::new(0.0, 0.0, 7).expect("valid config");
    let merged = della_merge(&[m1, m2], &base, &cfg).expect("merge ok");
    let w = merged["w"].data();

    assert!((w[0] - 4.0).abs() < 1e-6);
    assert!((w[1] - 4.0).abs() < 1e-6);
    assert!((w[2] - 1.5).abs() < 1e-6);
}

#[test]
fn test_della_rejects_delta_overflow_and_invalid_inputs() {
    let base = make_model(&[("w", vec![0.0, 0.0])]);
    let good = make_model(&[("w", vec![1.0, 2.0])]);
    let cfg = DellaConfig::default();

    // Empty models
    assert!(matches!(
        della_merge(&[], &base, &cfg),
        Err(MergeError::InsufficientModels { min: 1, got: 0 })
    ));

    // Delta subtraction overflow (model - base -> +Inf) must fail even if dropped
    let neg_max_base = make_model(&[("w", vec![-f32::MAX, 0.0])]);
    let pos_max_model = make_model(&[("w", vec![f32::MAX, 1.0])]);
    assert!(matches!(
        della_merge(&[pos_max_model], &neg_max_base, &cfg),
        Err(MergeError::InvalidConfig(_))
    ));

    // NaN in model
    let nan_model = make_model(&[("w", vec![f32::NAN, 1.0])]);
    assert!(matches!(della_merge(&[nan_model], &base, &cfg), Err(MergeError::InvalidConfig(_))));

    // Inf in base
    let inf_base = make_model(&[("w", vec![f32::INFINITY, 0.0])]);
    assert!(matches!(della_merge(&[good], &inf_base, &cfg), Err(MergeError::InvalidConfig(_))));

    // Shape mismatch
    let bad_shape = make_model(&[("w", vec![1.0, 2.0, 3.0])]);
    assert!(matches!(della_merge(&[bad_shape], &base, &cfg), Err(MergeError::ShapeMismatch(_))));

    // Key mismatch (extra key)
    let extra_key = make_model(&[("w", vec![1.0, 2.0]), ("extra", vec![0.0])]);
    assert!(matches!(
        della_merge(&[extra_key], &base, &cfg),
        Err(MergeError::IncompatibleArchitectures(_))
    ));
}
