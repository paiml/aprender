use super::*;

fn make_model(entries: &[(&str, Vec<f32>)]) -> Model {
    let mut model = HashMap::new();
    for (name, vals) in entries {
        model.insert((*name).to_string(), Tensor::from_vec(vals.clone(), false));
    }
    model
}

fn fit_ols(samples: &[&[f32]], targets: &[f32]) -> (Vec<f32>, GramMatrix) {
    let gram = GramMatrix::from_activations(samples).expect("valid activations");
    let d = gram.dim();
    let mut xty = vec![0.0f64; d];
    for (row, &y) in samples.iter().zip(targets.iter()) {
        for j in 0..d {
            xty[j] += f64::from(row[j]) * f64::from(y);
        }
    }
    let g64: Vec<f64> = gram.data().iter().map(|&v| f64::from(v)).collect();
    let w64 = cholesky_solve(d, &g64, &xty).expect("invertible test Gram");
    let w32: Vec<f32> = w64.into_iter().map(|v| v as f32).collect();
    (w32, gram)
}

#[test]
fn test_regmean_config_validation() {
    assert!(RegMeanConfig::new(0.0).is_ok()); // diagonal baseline
    assert!(RegMeanConfig::new(0.9).is_ok());
    assert!(RegMeanConfig::new(1.0).is_ok());
    assert!(RegMeanConfig::new(-0.01).is_err());
    assert!(RegMeanConfig::new(1.01).is_err());
    assert!(RegMeanConfig::new(f32::NAN).is_err());
    assert!(RegMeanConfig::new(f32::INFINITY).is_err());
}

#[test]
fn test_regmean_exact_closed_form_multi_domain_linear_regression() {
    let w_true = [2.5f32, -1.5, 0.75];
    let x1_rows: Vec<[f32; 3]> = vec![
        [4.0, 0.1, 0.2],
        [-3.5, 0.2, -0.1],
        [2.0, -0.1, 0.3],
        [-5.0, 0.05, 0.4],
        [3.0, 0.15, -0.2],
    ];
    let noise1 = [0.2f32, -0.3, 0.1, 0.25, -0.15];
    let x2_rows: Vec<[f32; 3]> = vec![
        [0.1, 5.0, -0.2],
        [-0.2, -4.0, 0.3],
        [0.15, 3.5, 1.5],
        [-0.1, -2.5, -2.0],
        [0.05, 4.5, 2.5],
    ];
    let noise2 = [-0.25f32, 0.2, -0.1, 0.15, 0.05];

    let x1_refs: Vec<&[f32]> = x1_rows.iter().map(|r| r.as_slice()).collect();
    let x2_refs: Vec<&[f32]> = x2_rows.iter().map(|r| r.as_slice()).collect();
    let y1: Vec<f32> = x1_rows
        .iter()
        .zip(noise1.iter())
        .map(|(r, &e)| r[0] * w_true[0] + r[1] * w_true[1] + r[2] * w_true[2] + e)
        .collect();
    let y2: Vec<f32> = x2_rows
        .iter()
        .zip(noise2.iter())
        .map(|(r, &e)| r[0] * w_true[0] + r[1] * w_true[1] + r[2] * w_true[2] + e)
        .collect();

    let (w1, g1) = fit_ols(&x1_refs, &y1);
    let (w2, g2) = fit_ols(&x2_refs, &y2);

    let mut x_joint: Vec<&[f32]> = Vec::new();
    x_joint.extend_from_slice(&x1_refs);
    x_joint.extend_from_slice(&x2_refs);
    let mut y_joint = Vec::new();
    y_joint.extend_from_slice(&y1);
    y_joint.extend_from_slice(&y2);
    let (w_joint, _) = fit_ols(&x_joint, &y_joint);

    let m1 = make_model(&[("linear.weight", w1.clone()), ("linear.bias", vec![1.0])]);
    let m2 = make_model(&[("linear.weight", w2.clone()), ("linear.bias", vec![3.0])]);
    let mut grams1 = HashMap::new();
    grams1.insert("linear.weight".to_string(), g1);
    let mut grams2 = HashMap::new();
    grams2.insert("linear.weight".to_string(), g2);

    let cfg = RegMeanConfig::new(1.0).expect("valid config");
    let merged = regmean_merge(&[m1, m2], &[grams1, grams2], &cfg).expect("merge ok");
    let w_merged = merged["linear.weight"].data();
    for i in 0..3 {
        assert!((w_merged[i] - w_joint[i]).abs() < 1e-4);
    }
    assert!((merged["linear.bias"].data()[0] - 2.0).abs() < 1e-6);
}

#[test]
fn test_regmean_small_scale_gram_and_alpha_regularization() {
    // Small-scale activations (1e-7 -> Gram ~ 1e-14) must succeed, not falsely fail.
    let s1 = [1e-7f32, 0.0];
    let s2 = [0.0f32, 1e-7];
    let g_small = GramMatrix::from_activations(&[&s1[..], &s2[..]]).expect("small gram");
    let m1 = make_model(&[("w", vec![2.0, 4.0])]);
    let m2 = make_model(&[("w", vec![6.0, 8.0])]);
    let mut gm = HashMap::new();
    gm.insert("w".to_string(), g_small);
    let merged = regmean_merge(
        &[m1.clone(), m2.clone()],
        &[gm.clone(), gm],
        &RegMeanConfig::new(1.0).expect("cfg"),
    )
    .expect("small-scale merge ok");
    assert!((merged["w"].data()[0] - 4.0).abs() < 1e-5);
    assert!((merged["w"].data()[1] - 6.0).abs() < 1e-5);

    // Rank-1 Gram [[1, 1], [1, 1]] is singular at alpha=1.0, SPD at alpha=0.8.
    let rank1 = GramMatrix::new(2, vec![1.0, 1.0, 1.0, 1.0]).expect("valid PSD gram");
    let mut g1 = HashMap::new();
    g1.insert("w".to_string(), rank1.clone());
    let mut g2 = HashMap::new();
    g2.insert("w".to_string(), rank1);
    assert!(regmean_merge(
        &[m1.clone(), m2.clone()],
        &[g1.clone(), g2.clone()],
        &RegMeanConfig::new(1.0).expect("cfg")
    )
    .is_err());
    let reg = regmean_merge(&[m1, m2], &[g1, g2], &RegMeanConfig::new(0.8).expect("cfg"))
        .expect("regularized ok");
    assert!((reg["w"].data()[0] - 4.0).abs() < 1e-5);
    assert!((reg["w"].data()[1] - 6.0).abs() < 1e-5);
}

#[test]
fn test_regmean_rejects_invalid_inputs() {
    let m1 = make_model(&[("w", vec![1.0, 2.0])]);
    let g_eye = GramMatrix::new(2, vec![1.0, 0.0, 0.0, 1.0]).expect("valid gram");
    let mut gm = HashMap::new();
    gm.insert("w".to_string(), g_eye);
    let cfg = RegMeanConfig::default();

    assert!(matches!(
        regmean_merge(&[], &[], &cfg),
        Err(MergeError::InsufficientModels { min: 1, got: 0 })
    ));
    assert!(matches!(regmean_merge(&[m1.clone()], &[], &cfg), Err(MergeError::InvalidConfig(_))));
    let nan_model = make_model(&[("w", vec![f32::NAN, 1.0])]);
    assert!(matches!(regmean_merge(&[nan_model], &[gm], &cfg), Err(MergeError::InvalidConfig(_))));

    let mut gm_zero = HashMap::new();
    gm_zero.insert("w".to_string(), GramMatrix::new(2, vec![0.0; 4]).expect("zero gram"));
    assert!(matches!(regmean_merge(&[m1], &[gm_zero], &cfg), Err(MergeError::InvalidConfig(_))));
}
