use super::*;
use approx::assert_abs_diff_eq;
use ndarray::Array1;

#[test]
fn test_muon_quadratic_convergence_2d_and_1d_hybrid() {
    let (rows, cols) = (4, 3);
    let w_target: Vec<f32> = (0..(rows * cols)).map(|i| (i as f32) * 0.25 - 1.5).collect();
    let b_target: Vec<f32> = vec![1.0, -2.0, 0.5, 1.5];

    let mut params = vec![
        Tensor::from_vec(vec![0.0; rows * cols], true),
        Tensor::from_vec(vec![0.0; rows], true),
    ];
    let config = MuonConfig { beta: 0.5, weight_decay: 0.0, ..MuonConfig::new(0.1) };
    let mut opt = Muon::new(config).expect("valid config");
    opt.register_matrix_shape(0, rows, cols).expect("valid shape");

    let init_loss_w: f32 = w_target.iter().map(|x| 0.5 * x * x).sum();
    let init_loss_b: f32 = b_target.iter().map(|x| 0.5 * x * x).sum();

    let total_steps = 200;
    for step in 0..total_steps {
        let frac = step as f32 / total_steps as f32;
        opt.set_lr(0.1 * (1.0 - 0.98 * frac));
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
    assert_eq!(opt.step_count(), total_steps as u64);
}

#[test]
fn test_muon_zero_grad_applies_only_decoupled_weight_decay() {
    let cfg = MuonConfig { weight_decay: 0.2, ..MuonConfig::new(0.1) };
    let mut opt = Muon::new(cfg).expect("valid config");
    let mut weights = vec![1.0, -2.0, 3.0, -4.0];
    opt.step_matrix_2d(0, &mut weights, &[0.0; 4], 2, 2).expect("zero grad step");
    for (&got, &exp) in weights.iter().zip([0.98_f32, -1.96, 2.94, -3.92].iter()) {
        assert_abs_diff_eq!(got, exp, epsilon = 1e-6);
    }
}

#[test]
fn test_muon_try_step_is_atomic_on_later_param_overflow() {
    let mut opt = Muon::new(MuonConfig::new(0.02)).expect("valid config");
    opt.register_matrix_shape(0, 2, 2).expect("valid shape");

    let mut params = vec![
        Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], true),
        Tensor::from_vec(vec![5.0, 6.0], true),
    ];
    let orig0 = params[0].data().to_vec();
    let orig1 = params[1].data().to_vec();

    // Param 0 has a valid finite grad; Param 1 has a finite large grad that overflows g^2 in AdamW.
    params[0].set_grad(Array1::from(vec![0.1, 0.2, 0.3, 0.4]));
    params[1].set_grad(Array1::from(vec![1e25_f32, 0.1]));

    let res = opt.try_step(&mut params);
    assert!(matches!(res, Err(MuonError::NonFiniteOutput { .. })));
    assert!(opt.last_error().is_some());
    // Atomic guarantee: param 0 MUST remain untouched and step_count MUST stay 0.
    assert_eq!(params[0].data().to_vec(), orig0);
    assert_eq!(params[1].data().to_vec(), orig1);
    assert_eq!(opt.step_count(), 0);
}

#[test]
fn test_muon_refuses_invalid_config_non_finite_and_sparse_index() {
    assert!(Muon::new(MuonConfig::new(0.0)).is_err());
    assert!(Muon::new(MuonConfig::new(f32::NAN)).is_err());
    assert!(Muon::new(MuonConfig { beta: 1.0, ..MuonConfig::new(0.01) }).is_err());
    assert!(Muon::new(MuonConfig { ns_steps: 0, ..MuonConfig::new(0.01) }).is_err());
    assert!(Muon::new(MuonConfig { weight_decay: 1.0, ..MuonConfig::new(1.0) }).is_err());

    let mut opt = Muon::new(MuonConfig::new(0.02)).expect("valid config");
    let mut weights = vec![1.0_f32, 2.0, 3.0, 4.0];
    // Sparse param_idx = usize::MAX does not panic/OOM.
    opt.step_matrix_2d(usize::MAX, &mut weights, &[0.1; 4], 2, 2).expect("sparse idx");

    // Re-registering shape clears stale buffers cleanly.
    opt.register_matrix_shape(0, 2, 2).expect("reg 2x2");
    opt.step_matrix_2d(0, &mut weights, &[0.1; 4], 2, 2).expect("step 2x2");
    opt.register_matrix_shape(0, 2, 3).expect("re-reg 2x3");
    let mut w6 = vec![1.0_f32; 6];
    opt.step_matrix_2d(0, &mut w6, &[0.1; 6], 2, 3).expect("step 2x3 after shape change");

    // set_lr rejects NaN/invalid without corrupting lr, and clears last_error on valid lr.
    opt.set_lr(f32::NAN);
    assert_abs_diff_eq!(opt.lr(), 0.02, epsilon = 1e-7);
    assert!(opt.last_error().is_some());
    opt.set_lr(0.01);
    assert_abs_diff_eq!(opt.lr(), 0.01, epsilon = 1e-7);
    assert!(opt.last_error().is_none());
}
