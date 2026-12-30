use super::*;

#[test]
fn test_lasso_multivariate() {
    // y = 1 + 2*x1 + 3*x2
    let x = Matrix::from_vec(
        6,
        2,
        vec![1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
    )
    .expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[6.0, 8.0, 9.0, 11.0, 16.0, 21.0]);

    let mut model = Lasso::new(0.01);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let r2 = model.score(&x, &y);
    assert!(r2 > 0.95, "R² should be > 0.95, got {r2}");
}

#[test]
fn test_lasso_no_intercept() {
    // y = 2x
    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[2.0, 4.0, 6.0, 8.0]);

    let mut model = Lasso::new(0.01).with_intercept(false);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    assert!((model.intercept() - 0.0).abs() < 1e-6);
}

#[test]
fn test_lasso_dimension_mismatch_error() {
    let x = Matrix::from_vec(3, 2, vec![1.0; 6]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[1.0, 2.0]); // Wrong length

    let mut model = Lasso::new(1.0);
    let result = model.fit(&x, &y);
    assert!(result.is_err());
}

#[test]
fn test_lasso_empty_data_error() {
    let x = Matrix::from_vec(0, 2, vec![]).expect("Valid matrix dimensions for test");
    let y = Vector::from_vec(vec![]);

    let mut model = Lasso::new(1.0);
    let result = model.fit(&x, &y);
    assert!(result.is_err());
}

#[test]
fn test_lasso_clone() {
    let x = Matrix::from_vec(3, 1, vec![1.0, 2.0, 3.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[2.0, 4.0, 6.0]);

    let mut model = Lasso::new(0.5);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let cloned = model.clone();
    assert!(cloned.is_fitted());
    assert!((cloned.alpha() - model.alpha()).abs() < 1e-6);
    assert!((cloned.intercept() - model.intercept()).abs() < 1e-6);
}

#[test]
fn test_lasso_save_load() {
    use std::fs;
    use std::path::Path;

    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut model = Lasso::new(0.1);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let path = Path::new("/tmp/test_lasso.bin");
    model.save(path).expect("Failed to save model");

    let loaded = Lasso::load(path).expect("Failed to load model");

    assert!((loaded.alpha() - model.alpha()).abs() < 1e-6);
    let original_pred = model.predict(&x);
    let loaded_pred = loaded.predict(&x);

    for i in 0..original_pred.len() {
        assert!((original_pred[i] - loaded_pred[i]).abs() < 1e-6);
    }

    fs::remove_file(path).ok();
}

#[test]
fn test_lasso_with_intercept_builder() {
    let model = Lasso::new(1.0).with_intercept(false);

    let x = Matrix::from_vec(3, 1, vec![1.0, 2.0, 3.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[2.0, 4.0, 6.0]);

    let mut model = model;
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let x_zero = Matrix::from_vec(1, 1, vec![0.0]).expect("Valid matrix dimensions for test");
    let pred = model.predict(&x_zero);

    assert!(
        pred[0].abs() < 1e-6,
        "Lasso without intercept should predict 0 at x=0"
    );
}

#[test]
fn test_lasso_coefficients_length() {
    let x = Matrix::from_vec(5, 3, vec![1.0; 15]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]);

    let mut model = Lasso::new(0.1);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    assert_eq!(model.coefficients().len(), 3);
}

#[test]
fn test_lasso_with_max_iter() {
    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut model = Lasso::new(0.1).with_max_iter(100);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    assert!(model.is_fitted());
}

#[test]
fn test_lasso_with_tol() {
    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut model = Lasso::new(0.1).with_tol(1e-6);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    assert!(model.is_fitted());
}

// PMAT-848: Lasso/ElasticNet must match scikit-learn's `alpha` convention, i.e.
// minimize (1/(2*n_samples))*||y - Xb||^2 + alpha*||b||_1. The coordinate-descent
// update must threshold rho at n_samples*alpha. Reference values produced with
// `uv run --with scikit-learn python3` (scikit-learn 1.x).
#[test]
fn test_lasso_sklearn_alpha_parity() {
    // X=[[1],[2],[3],[4],[5]], y=[2,4,6,8,10] (perfect y = 2x line).
    // sklearn Lasso(alpha=1.0): coef_=[1.5], intercept_=1.5.
    // Pre-fix (missing 1/n) this returned coef~1.90, intercept~0.30, i.e.
    // alpha was ~n times too weak.
    let x = Matrix::from_vec(5, 1, vec![1.0, 2.0, 3.0, 4.0, 5.0])
        .expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[2.0, 4.0, 6.0, 8.0, 10.0]);

    let mut model = Lasso::new(1.0);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let coef = model.coefficients()[0];
    let intercept = model.intercept();
    assert!(
        (coef - 1.5).abs() < 0.05,
        "Lasso(1.0) coef must match sklearn 1.5, got {coef}"
    );
    assert!(
        (intercept - 1.5).abs() < 0.05,
        "Lasso(1.0) intercept must match sklearn 1.5, got {intercept}"
    );
}

#[test]
fn test_elastic_net_sklearn_alpha_parity() {
    // X=[[1],[2],[3],[4],[5]], y=[2,4,6,8,10].
    // sklearn ElasticNet(alpha=1.0, l1_ratio=0.5): coef_=[1.4], intercept_=1.8.
    let x = Matrix::from_vec(5, 1, vec![1.0, 2.0, 3.0, 4.0, 5.0])
        .expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[2.0, 4.0, 6.0, 8.0, 10.0]);

    let mut model = ElasticNet::new(1.0, 0.5);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let coef = model.coefficients()[0];
    let intercept = model.intercept();
    assert!(
        (coef - 1.4).abs() < 0.05,
        "ElasticNet(1.0, 0.5) coef must match sklearn 1.4, got {coef}"
    );
    assert!(
        (intercept - 1.8).abs() < 0.05,
        "ElasticNet(1.0, 0.5) intercept must match sklearn 1.8, got {intercept}"
    );
}

#[test]
fn test_lasso_soft_threshold() {
    // Test the soft-thresholding function
    assert!((Lasso::soft_threshold(5.0, 2.0) - 3.0).abs() < 1e-6);
    assert!((Lasso::soft_threshold(-5.0, 2.0) - (-3.0)).abs() < 1e-6);
    assert!((Lasso::soft_threshold(1.0, 2.0) - 0.0).abs() < 1e-6);
    assert!((Lasso::soft_threshold(-1.0, 2.0) - 0.0).abs() < 1e-6);
}

// ==================== ElasticNet Tests ====================

#[test]
fn test_elastic_net_new() {
    let model = ElasticNet::new(1.0, 0.5);
    assert!(!model.is_fitted());
    assert!((model.alpha() - 1.0).abs() < 1e-6);
    assert!((model.l1_ratio() - 0.5).abs() < 1e-6);
}

#[test]
fn test_elastic_net_simple() {
    // y = 2x + 1
    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut model = ElasticNet::new(0.01, 0.5);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    assert!(model.is_fitted());

    // Should recover approximately y = 2x + 1
    let coef = model.coefficients();
    assert!((coef[0] - 2.0).abs() < 0.5); // Some regularization effect
    assert!((model.intercept() - 1.0).abs() < 1.0);
}

#[test]
fn test_elastic_net_multivariate() {
    // y = 2*x1 + 3*x2
    let x = Matrix::from_vec(4, 2, vec![1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0])
        .expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[5.0, 7.0, 8.0, 10.0]);

    let mut model = ElasticNet::new(0.01, 0.5);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let predictions = model.predict(&x);
    for i in 0..4 {
        assert!((predictions[i] - y[i]).abs() < 1.0);
    }
}

#[test]
fn test_elastic_net_l1_ratio_pure_l1() {
    // l1_ratio=1.0 should behave like Lasso
    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut elastic = ElasticNet::new(0.1, 1.0);
    elastic
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let mut lasso = Lasso::new(0.1);
    lasso
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    // Should have similar coefficients
    let elastic_coef = elastic.coefficients();
    let lasso_coef = lasso.coefficients();
    assert!((elastic_coef[0] - lasso_coef[0]).abs() < 0.1);
}

#[test]
fn test_elastic_net_l1_ratio_pure_l2() {
    // l1_ratio=0.0 should behave like Ridge
    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut elastic = ElasticNet::new(0.1, 0.0);
    elastic
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let mut ridge = Ridge::new(0.1);
    ridge
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    // Should have similar coefficients
    let elastic_coef = elastic.coefficients();
    let ridge_coef = ridge.coefficients();
    assert!((elastic_coef[0] - ridge_coef[0]).abs() < 0.5);
}

#[test]
fn test_elastic_net_dimension_mismatch() {
    let x = Matrix::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[1.0, 2.0]); // Wrong length

    let mut model = ElasticNet::new(0.1, 0.5);
    let result = model.fit(&x, &y);
    assert!(result.is_err());
}

#[test]
fn test_elastic_net_empty_data() {
    let x = Matrix::from_vec(0, 2, vec![]).expect("Valid matrix dimensions for test");
    let y = Vector::from_vec(vec![]);

    let mut model = ElasticNet::new(0.1, 0.5);
    let result = model.fit(&x, &y);
    assert!(result.is_err());
}

#[test]
#[should_panic(expected = "Model not fitted")]
fn test_elastic_net_predict_not_fitted() {
    let model = ElasticNet::new(0.1, 0.5);
    let x = Matrix::from_vec(1, 1, vec![1.0]).expect("Valid matrix dimensions for test");
    let _ = model.predict(&x);
}

#[test]
fn test_elastic_net_score() {
    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut model = ElasticNet::new(0.01, 0.5);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let r2 = model.score(&x, &y);
    assert!(r2 > 0.9); // Should fit well with small alpha
}

#[test]
fn test_elastic_net_clone() {
    let x = Matrix::from_vec(3, 1, vec![1.0, 2.0, 3.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[2.0, 4.0, 6.0]);

    let mut model = ElasticNet::new(0.5, 0.5);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let cloned = model.clone();
    assert!(cloned.is_fitted());
    assert!((cloned.alpha() - model.alpha()).abs() < 1e-6);
    assert!((cloned.l1_ratio() - model.l1_ratio()).abs() < 1e-6);
    assert!((cloned.intercept() - model.intercept()).abs() < 1e-6);
}

#[test]
fn test_elastic_net_save_load() {
    use std::fs;
    use std::path::Path;

    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut model = ElasticNet::new(0.1, 0.5);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let path = Path::new("/tmp/test_elastic_net.bin");
    model.save(path).expect("Failed to save model");

    let loaded = ElasticNet::load(path).expect("Failed to load model");

    assert!((loaded.alpha() - model.alpha()).abs() < 1e-6);
    assert!((loaded.l1_ratio() - model.l1_ratio()).abs() < 1e-6);
    let original_pred = model.predict(&x);
    let loaded_pred = loaded.predict(&x);

    for i in 0..original_pred.len() {
        assert!((original_pred[i] - loaded_pred[i]).abs() < 1e-6);
    }

    fs::remove_file(path).ok();
}

#[test]
fn test_elastic_net_with_intercept_builder() {
    let model = ElasticNet::new(1.0, 0.5).with_intercept(false);

    let x = Matrix::from_vec(3, 1, vec![1.0, 2.0, 3.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[2.0, 4.0, 6.0]);

    let mut model = model;
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    let x_zero = Matrix::from_vec(1, 1, vec![0.0]).expect("Valid matrix dimensions for test");
    let pred = model.predict(&x_zero);
    assert!((pred[0] - 0.0).abs() < 1e-6); // No intercept
}

#[test]
fn test_elastic_net_multivariate_coefficients() {
    let x = Matrix::from_vec(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        .expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[6.0, 15.0, 24.0]);

    let mut model = ElasticNet::new(0.1, 0.5);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    assert_eq!(model.coefficients().len(), 3);
}

#[test]
fn test_elastic_net_with_max_iter() {
    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut model = ElasticNet::new(0.1, 0.5).with_max_iter(100);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    assert!(model.is_fitted());
}

#[test]
fn test_elastic_net_with_tol() {
    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut model = ElasticNet::new(0.1, 0.5).with_tol(1e-6);
    model
        .fit(&x, &y)
        .expect("Fit should succeed with valid test data");

    assert!(model.is_fitted());
}

// =========================================================================
// Coverage boost tests: SafeTensors and binary serialization
// =========================================================================

#[test]
fn test_linear_regression_save_load_binary() {
    let x =
        Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).expect("Valid matrix dimensions for test");
    let y = Vector::from_slice(&[3.0, 5.0, 7.0, 9.0]);

    let mut model = LinearRegression::new();
    model.fit(&x, &y).expect("Fit should succeed");

    let path = "/tmp/test_lr_binary.bin";
    model.save(path).expect("Save should succeed");

    let loaded = LinearRegression::load(path).expect("Load should succeed");
    assert!(loaded.is_fitted());
    assert!((loaded.intercept() - model.intercept()).abs() < 1e-6);

    fs::remove_file(path).ok();
}

// =========================================================================
// Numerical equivalence & SIMD speedup verification vs naive coordinate descent
// =========================================================================

/// Deterministic synthetic regression problem generator (xorshift64).
fn synthetic_regression_data(
    n_samples: usize,
    n_features: usize,
    seed: u64,
    zero_var_col: Option<usize>,
) -> (Matrix<f32>, Vector<f32>) {
    let mut state = seed | 1;
    let mut next_f32 = || -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    };

    let mut x_data = vec![0.0f32; n_samples * n_features];
    for i in 0..n_samples {
        let common = next_f32();
        for j in 0..n_features {
            if zero_var_col == Some(j) {
                x_data[i * n_features + j] = 3.5;
            } else {
                // Mix independent + correlated signal to exercise multi-iteration CD.
                x_data[i * n_features + j] = 0.7 * next_f32() + 0.3 * common + (j as f32 * 0.05);
            }
        }
    }

    // Sparse ground-truth weights (every 5th feature active).
    let mut true_beta = vec![0.0f32; n_features];
    for (j, b) in true_beta.iter_mut().enumerate() {
        if j % 5 == 0 && zero_var_col != Some(j) {
            *b = if j % 10 == 0 { 2.5 } else { -1.75 };
        }
    }

    let mut y_data = vec![0.0f32; n_samples];
    for i in 0..n_samples {
        let mut y_val = 1.25f32;
        for j in 0..n_features {
            y_val += x_data[i * n_features + j] * true_beta[j];
        }
        y_data[i] = y_val + 0.1 * next_f32();
    }

    (
        Matrix::from_vec(n_samples, n_features, x_data).expect("valid matrix"),
        Vector::from_vec(y_data),
    )
}

/// Naive centering helper for reference coordinate descent.
fn naive_center(
    x: &Matrix<f32>,
    y: &Vector<f32>,
    fit_intercept: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, f32) {
    let (n, p) = x.shape();
    let mut x_mean = vec![0.0f32; p];
    let mut y_mean = 0.0f32;
    if fit_intercept {
        for i in 0..n {
            for j in 0..p {
                x_mean[j] += x.get(i, j);
            }
            y_mean += y[i];
        }
        for m in &mut x_mean {
            *m /= n as f32;
        }
        y_mean /= n as f32;
    }
    let mut xc = vec![0.0f32; n * p];
    let mut yc = vec![0.0f32; n];
    for i in 0..n {
        for j in 0..p {
            xc[i * p + j] = x.get(i, j) - x_mean[j];
        }
        yc[i] = y[i] - y_mean;
    }
    (xc, yc, x_mean, y_mean)
}

/// Naive `x_j . (y - X_{-j} beta_{-j})` partial-residual correlation.
fn naive_partial_rho(xc: &[f32], yc: &[f32], beta: &[f32], n: usize, p: usize, j: usize) -> f32 {
    let mut rho = 0.0f32;
    for i in 0..n {
        let mut pred = 0.0f32;
        for (k, &bk) in beta.iter().enumerate() {
            if k != j {
                pred += xc[i * p + k] * bk;
            }
        }
        rho += xc[i * p + j] * (yc[i] - pred);
    }
    rho
}

/// Exact naive O(max_iter * n * p^2) reference coordinate descent (pre-optimization).
fn naive_reference_cd(
    x: &Matrix<f32>,
    y: &Vector<f32>,
    alpha: f32,
    l1_ratio: f32,
    fit_intercept: bool,
    max_iter: usize,
    tol: f32,
) -> (Vec<f32>, f32) {
    let (n, p) = x.shape();
    let (xc, yc, x_mean, y_mean) = naive_center(x, y, fit_intercept);
    let col_norms_sq: Vec<f32> = (0..p)
        .map(|j| (0..n).map(|i| xc[i * p + j] * xc[i * p + j]).sum())
        .collect();

    let l1 = n as f32 * alpha * l1_ratio;
    let l2 = n as f32 * alpha * (1.0 - l1_ratio);
    let mut beta = vec![0.0f32; p];

    for _ in 0..max_iter {
        let mut max_change = 0.0f32;
        for j in 0..p {
            if col_norms_sq[j] < 1e-10 {
                continue;
            }
            let rho = naive_partial_rho(&xc, &yc, &beta, n, p, j);
            let old_b = beta[j];
            beta[j] = Lasso::soft_threshold(rho, l1) / (col_norms_sq[j] + l2);
            max_change = max_change.max((beta[j] - old_b).abs());
        }
        if max_change < tol {
            break;
        }
    }

    let mut intercept = if fit_intercept { y_mean } else { 0.0 };
    if fit_intercept {
        for (b, m) in beta.iter().zip(&x_mean) {
            intercept -= b * m;
        }
    }
    (beta, intercept)
}

#[test]
fn test_lasso_gram_path_matches_naive_reference() {
    // p <= n exercises the precomputed Gram + incremental gradient path.
    let (x, y) = synthetic_regression_data(120, 25, 42, Some(7));
    for fit_intercept in [true, false] {
        for alpha in [0.01f32, 0.25, 1.5] {
            let (ref_beta, ref_int) =
                naive_reference_cd(&x, &y, alpha, 1.0, fit_intercept, 500, 1e-5);
            let mut model = Lasso::new(alpha)
                .with_intercept(fit_intercept)
                .with_max_iter(500)
                .with_tol(1e-5);
            model.fit(&x, &y).expect("Lasso fit succeeds");

            assert!(
                (model.intercept() - ref_int).abs() < 1e-4,
                "Gram path intercept mismatch (fit_intercept={fit_intercept}, alpha={alpha}): got {}, ref {ref_int}",
                model.intercept()
            );
            let coef = model.coefficients();
            for j in 0..ref_beta.len() {
                assert!(
                    (coef[j] - ref_beta[j]).abs() < 1e-4,
                    "Gram path coef[{j}] mismatch (fit_intercept={fit_intercept}, alpha={alpha}): got {}, ref {}",
                    coef[j],
                    ref_beta[j]
                );
            }
            // Zero-variance column is centered to 0 when fit_intercept is true.
            if fit_intercept {
                assert_eq!(coef[7], 0.0);
            }
        }
    }
}

#[test]
fn test_lasso_residual_path_matches_naive_reference() {
    // p > n exercises the column-major incremental residual path.
    let (x, y) = synthetic_regression_data(30, 50, 99, Some(11));
    for fit_intercept in [true, false] {
        for alpha in [0.05f32, 0.5] {
            let (ref_beta, ref_int) =
                naive_reference_cd(&x, &y, alpha, 1.0, fit_intercept, 500, 1e-5);
            let mut model = Lasso::new(alpha)
                .with_intercept(fit_intercept)
                .with_max_iter(500)
                .with_tol(1e-5);
            model.fit(&x, &y).expect("Lasso fit succeeds");

            assert!(
                (model.intercept() - ref_int).abs() < 1e-4,
                "Residual path intercept mismatch (fit_intercept={fit_intercept}, alpha={alpha}): got {}, ref {ref_int}",
                model.intercept()
            );
            let coef = model.coefficients();
            for j in 0..ref_beta.len() {
                assert!(
                    (coef[j] - ref_beta[j]).abs() < 1e-4,
                    "Residual path coef[{j}] mismatch (fit_intercept={fit_intercept}, alpha={alpha}): got {}, ref {}",
                    coef[j],
                    ref_beta[j]
                );
            }
            if fit_intercept {
                assert_eq!(coef[11], 0.0);
            }
        }
    }
}

#[test]
fn test_elastic_net_both_paths_match_naive_reference() {
    for (n, p, seed) in [(100usize, 20usize, 7u64), (25, 40, 13)] {
        let (x, y) = synthetic_regression_data(n, p, seed, None);
        let (ref_beta, ref_int) = naive_reference_cd(&x, &y, 0.1, 0.5, true, 500, 1e-5);
        let mut model = ElasticNet::new(0.1, 0.5).with_max_iter(500).with_tol(1e-5);
        model.fit(&x, &y).expect("ElasticNet fit succeeds");

        assert!(
            (model.intercept() - ref_int).abs() < 1e-4,
            "ElasticNet ({n}x{p}) intercept mismatch: got {}, ref {ref_int}",
            model.intercept()
        );
        let coef = model.coefficients();
        for j in 0..p {
            assert!(
                (coef[j] - ref_beta[j]).abs() < 1e-4,
                "ElasticNet ({n}x{p}) coef[{j}] mismatch: got {}, ref {}",
                coef[j],
                ref_beta[j]
            );
        }
    }
}

#[test]
fn test_lasso_simd_speedup_vs_naive() {
    use std::time::Instant;

    let (x, y) = synthetic_regression_data(400, 50, 1234, None);

    let t0 = Instant::now();
    let (ref_beta, ref_int) = naive_reference_cd(&x, &y, 0.1, 1.0, true, 200, 1e-4);
    let naive_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let mut model = Lasso::new(0.1).with_max_iter(200).with_tol(1e-4);
    model.fit(&x, &y).expect("Lasso fit succeeds");
    let opt_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let max_coef_diff = model
        .coefficients()
        .as_slice()
        .iter()
        .zip(&ref_beta)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let int_diff = (model.intercept() - ref_int).abs();

    eprintln!(
        "[Lasso 400x50] naive={naive_ms:.3}ms opt={opt_ms:.3}ms speedup={:.1}x max_coef_diff={max_coef_diff:.2e} int_diff={int_diff:.2e}",
        naive_ms / opt_ms.max(1e-9)
    );

    assert!(max_coef_diff < 1e-4, "max_coef_diff={max_coef_diff}");
    assert!(int_diff < 1e-4, "int_diff={int_diff}");
    #[cfg(not(debug_assertions))]
    assert!(
        opt_ms * 5.0 < naive_ms,
        "Expected >=5x speedup in release mode: naive={naive_ms:.3}ms, opt={opt_ms:.3}ms"
    );
}
