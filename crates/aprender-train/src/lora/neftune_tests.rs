use super::*;

#[test]
fn test_default_config_is_valid() {
    let cfg = NeftuneConfig::default();
    assert!(cfg.validate().is_ok());
    assert!((cfg.alpha - 5.0).abs() < f32::EPSILON);
    assert!(cfg.enabled);
}

#[test]
fn test_config_validation_rejects_invalid_alpha() {
    for alpha in [-0.1, -5.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cfg = NeftuneConfig::new(alpha);
        assert!(cfg.validate().is_err(), "expected error for alpha={alpha}");
        assert!(Neftune::new(cfg).is_err());
    }
    assert!(NeftuneConfig::new(0.0).validate().is_ok());
}

#[test]
fn test_noise_bound_strictly_respected() {
    let alpha = 5.0;
    let seq_len = 16;
    let hidden_dim = 64;
    let mag = (f64::from(alpha) / ((seq_len * hidden_dim) as f64).sqrt()) as f32;

    let neftune = Neftune::new(NeftuneConfig::new(alpha)).expect("valid");
    let input = vec![0.25_f32; seq_len * hidden_dim];
    let output = neftune.apply(&input, seq_len, hidden_dim, true, 12345).expect("apply");

    let mut max_delta = 0.0_f32;
    for (&orig, &noisy) in input.iter().zip(output.iter()) {
        let delta = (noisy - orig).abs();
        assert!(delta <= mag + 1e-6, "noise magnitude {delta} exceeded bound {mag}");
        max_delta = max_delta.max(delta);
    }
    assert!(max_delta > 0.5 * mag, "expected non-trivial noise up to bound {mag}");
}

#[test]
fn test_batched_uses_per_sequence_scale() {
    let alpha = 5.0;
    let batch_size = 4;
    let seq_len = 16;
    let hidden_dim = 64;
    let expected_mag = (f64::from(alpha) / ((seq_len * hidden_dim) as f64).sqrt()) as f32;

    let neftune = Neftune::new(NeftuneConfig::new(alpha)).expect("valid");
    let zeros = vec![0.0_f32; batch_size * seq_len * hidden_dim];
    let noisy =
        neftune.apply_batched(&zeros, batch_size, seq_len, hidden_dim, true, 42).expect("batched");

    let max_abs = noisy.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    assert!(max_abs <= expected_mag + 1e-6);
    assert!(
        max_abs > 0.75 * expected_mag,
        "batched scale must use per-sequence L*d ({expected_mag}), got max {max_abs}"
    );
}

#[test]
fn test_noise_scale_f64_precision_large_dims() {
    let cfg = NeftuneConfig::new(5.0);
    let scale = cfg.noise_scale(8192, 4096).expect("valid large dims");
    let expected = (5.0_f64 / (8192.0_f64 * 4096.0_f64).sqrt()) as f32;
    assert_eq!(scale.to_bits(), expected.to_bits());
}

#[test]
fn test_deterministic_repeatability_by_seed() {
    let neftune = Neftune::new(NeftuneConfig::default()).expect("valid");
    let input = vec![1.0_f32; 8 * 16];

    let out_a = neftune.apply(&input, 8, 16, true, 99).expect("run a");
    let out_b = neftune.apply(&input, 8, 16, true, 99).expect("run b");
    let out_c = neftune.apply(&input, 8, 16, true, 100).expect("run c");

    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&out_a), bits(&out_b));
    assert_ne!(bits(&out_a), bits(&out_c));
}

#[test]
fn test_eval_disabled_and_zero_alpha_are_exact_noop() {
    let input: Vec<f32> = (0..32).map(|i| (i as f32) * 0.125 - 1.5).collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

    let active = Neftune::new(NeftuneConfig::new(5.0)).expect("valid");
    let eval_out = active.apply(&input, 4, 8, false, 42).expect("eval");
    assert_eq!(bits(&eval_out), bits(&input));

    let disabled = Neftune::new(NeftuneConfig::disabled()).expect("valid");
    let disabled_out = disabled.apply(&input, 4, 8, true, 42).expect("disabled");
    assert_eq!(bits(&disabled_out), bits(&input));

    let zero = Neftune::new(NeftuneConfig::new(0.0)).expect("valid");
    let zero_out = zero.apply(&input, 4, 8, true, 42).expect("zero alpha");
    assert_eq!(bits(&zero_out), bits(&input));
}

#[test]
fn test_empirical_variance_matches_uniform_theory() {
    let alpha = 5.0;
    let seq_len = 128;
    let hidden_dim = 128;
    let n = seq_len * hidden_dim;
    let mag = (f64::from(alpha) / (n as f64).sqrt()) as f32;
    let expected_var = (f64::from(mag) * f64::from(mag)) / 3.0;

    let neftune = Neftune::new(NeftuneConfig::new(alpha)).expect("valid");
    let zeros = vec![0.0_f32; n];
    let noise = neftune.apply(&zeros, seq_len, hidden_dim, true, 777).expect("apply");

    let mean = noise.iter().map(|&x| f64::from(x)).sum::<f64>() / (n as f64);
    let var = noise
        .iter()
        .map(|&x| {
            let d = f64::from(x) - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);

    assert!(mean.abs() < 0.05 * f64::from(mag), "mean {mean} too far from 0");
    let rel_err = (var - expected_var).abs() / expected_var;
    assert!(
        rel_err < 0.05,
        "empirical variance {var} diverged from theoretical {expected_var} (rel_err={rel_err})"
    );
}

#[test]
fn test_refuses_invalid_shapes_non_finite_and_bad_deserialization() {
    let neftune = Neftune::new(NeftuneConfig::default()).expect("valid");

    assert!(neftune.apply(&[], 0, 8, true, 1).is_err());
    assert!(neftune.apply(&[], 8, 0, true, 1).is_err());
    assert!(neftune.apply_batched(&[], 0, 4, 4, true, 1).is_err());
    assert!(neftune.apply(&[0.0; 10], 4, 4, true, 1).is_err());

    let mut bad = vec![0.0_f32; 16];
    bad[7] = f32::NAN;
    assert!(neftune.apply(&bad, 4, 4, true, 1).is_err());
    assert!(neftune.apply(&bad, 4, 4, false, 1).is_err());

    bad[7] = f32::INFINITY;
    assert!(neftune.apply(&bad, 4, 4, true, 1).is_err());

    let bad_json = r#"{"config":{"alpha":-1.0,"enabled":true}}"#;
    assert!(serde_json::from_str::<Neftune>(bad_json).is_err());
}
