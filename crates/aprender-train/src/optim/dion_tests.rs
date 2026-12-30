use super::*;
use approx::assert_abs_diff_eq;
use ndarray::Array1;

#[test]
fn test_dion_deterministic_seed_reproducibility() {
    let (rows, cols) = (6, 4);
    let grad: Vec<f32> = (0..(rows * cols)).map(|i| ((i as f32) * 0.31).sin()).collect();
    let cfg = DionConfig { seed: 999, weight_decay: 0.01, ..DionConfig::new(0.02, 2) };
    let mut opt_a = Dion::new(cfg).expect("opt_a");
    let mut opt_b = Dion::new(cfg).expect("opt_b");
    let (mut w_a, mut w_b) = (vec![1.0_f32; rows * cols], vec![1.0_f32; rows * cols]);
    for _ in 0..5 {
        opt_a.step_matrix_2d(0, &mut w_a, &grad, rows, cols).expect("step a");
        opt_b.step_matrix_2d(0, &mut w_b, &grad, rows, cols).expect("step b");
    }
    assert_eq!(w_a, w_b);
}

#[test]
fn test_dion_quadratic_convergence() {
    let (rows, cols) = (4, 4);
    let w_target: Vec<f32> = (0..(rows * cols)).map(|i| (i as f32) * 0.3 - 2.0).collect();
    let b_target: Vec<f32> = vec![1.5, -1.0, 2.0, -0.5];
    let mut params = vec![
        Tensor::from_vec(vec![0.0; rows * cols], true),
        Tensor::from_vec(vec![0.0; rows], true),
    ];
    let cfg = DionConfig { momentum: 0.9, weight_decay: 0.0, seed: 77, ..DionConfig::new(0.03, 2) };
    let mut opt = Dion::new(cfg).expect("valid config");
    opt.register_matrix_shape(0, rows, cols).expect("valid shape");

    let init_loss_w: f32 = w_target.iter().map(|x| 0.5 * x * x).sum();
    let init_loss_b: f32 = b_target.iter().map(|x| 0.5 * x * x).sum();
    for _ in 0..160 {
        let g_w: Vec<f32> =
            params[0].data().iter().zip(w_target.iter()).map(|(&w, &wt)| w - wt).collect();
        let g_b: Vec<f32> =
            params[1].data().iter().zip(b_target.iter()).map(|(&b, &bt)| b - bt).collect();
        params[0].set_grad(Array1::from(g_w));
        params[1].set_grad(Array1::from(g_b));
        opt.try_step(&mut params).expect("step succeeds");
    }
    let final_loss_w: f32 = params[0]
        .data()
        .iter()
        .zip(w_target.iter())
        .map(|(&w, &wt)| 0.5 * (w - wt) * (w - wt))
        .sum();
    let final_loss_b: f32 = params[1]
        .data()
        .iter()
        .zip(b_target.iter())
        .map(|(&b, &bt)| 0.5 * (b - bt) * (b - bt))
        .sum();
    assert!(final_loss_w < 0.05 * init_loss_w);
    assert!(final_loss_b < 0.05 * init_loss_b);
    assert_eq!(opt.step_count(), 160);
}

#[test]
fn test_dion_zero_grad_applies_only_decoupled_weight_decay() {
    let cfg = DionConfig { weight_decay: 0.2, ..DionConfig::new(0.1, 2) };
    let mut opt = Dion::new(cfg).expect("valid config");
    let mut weights = vec![2.0, -4.0, 6.0, -8.0];
    opt.step_matrix_2d(0, &mut weights, &[0.0; 4], 2, 2).expect("zero grad step");
    for (&got, &exp) in weights.iter().zip([1.96_f32, -3.92, 5.88, -7.84].iter()) {
        assert_abs_diff_eq!(got, exp, epsilon = 1e-6);
    }
}

#[test]
fn test_dion_try_step_is_atomic_on_later_param_overflow() {
    let mut opt = Dion::new(DionConfig::new(0.01, 2)).expect("valid config");
    opt.register_matrix_shape(0, 2, 2).expect("valid shape");

    let mut params = vec![
        Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], true),
        Tensor::from_vec(vec![5.0, 6.0], true),
    ];
    let orig0 = params[0].data().to_vec();
    let orig1 = params[1].data().to_vec();

    params[0].set_grad(Array1::from(vec![0.1, 0.2, 0.3, 0.4]));
    params[1].set_grad(Array1::from(vec![1e25_f32, 0.1]));

    let res = opt.try_step(&mut params);
    assert!(matches!(res, Err(DionError::NonFiniteOutput { .. })));
    assert!(opt.last_error().is_some());
    assert_eq!(params[0].data().to_vec(), orig0);
    assert_eq!(params[1].data().to_vec(), orig1);
    assert_eq!(opt.step_count(), 0);
}

#[test]
fn test_dion_refuses_invalid_config_sparse_index_and_tiny_grad_updates() {
    assert!(Dion::new(DionConfig::new(0.0, 2)).is_err());
    assert!(Dion::new(DionConfig::new(0.01, 0)).is_err());
    assert!(Dion::new(DionConfig { weight_decay: 1.0, ..DionConfig::new(1.0, 2) }).is_err());

    let mut opt = Dion::new(DionConfig { weight_decay: 0.0, ..DionConfig::new(0.01, 2) })
        .expect("valid config");
    let orig = vec![1.0_f32, 2.0, 3.0, 4.0];
    let mut weights = orig.clone();
    // Tiny gradient 1e-12 << eps = 1e-7 must still update weights (no hard freeze).
    opt.step_matrix_2d(usize::MAX, &mut weights, &[1e-12, -2e-12, 3e-12, 1e-12], 2, 2)
        .expect("tiny grad sparse idx");
    assert_ne!(weights, orig);

    // set_lr validates and clears last_error on valid lr.
    opt.set_lr(f32::NAN);
    assert!(opt.last_error().is_some());
    opt.set_lr(0.02);
    assert_abs_diff_eq!(opt.lr(), 0.02, epsilon = 1e-7);
    assert!(opt.last_error().is_none());
}
