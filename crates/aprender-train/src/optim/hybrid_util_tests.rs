use super::*;
use approx::assert_abs_diff_eq;

#[test]
fn test_decay_factor_rejects_sign_flip_and_overflow() {
    assert_abs_diff_eq!(check_decay_factor(0.1, 0.2).expect("valid"), 0.98, epsilon = 1e-6);
    assert!(check_decay_factor(1.0, 1.0).is_err());
    assert!(check_decay_factor(2.0, 0.6).is_err());
    assert!(check_decay_factor(f32::MAX, 2.0).is_err());
}

#[test]
fn test_finite_input_vs_output_distinction() {
    let bad = [1.0_f32, f32::INFINITY, 2.0];
    assert!(matches!(
        validate_finite_input(&bad, "in"),
        Err(HybridError::NonFiniteInput("in", 1, _))
    ));
    assert!(matches!(
        validate_finite_output(&bad, "out"),
        Err(HybridError::NonFiniteOutput("out", 1, _))
    ));
}

#[test]
fn test_adamw_1d_sparse_index_and_overflow_reports_non_finite_output() {
    let mut state = AdamW1dState::default();
    let cfg = AdamW1dConfig { lr: 0.01, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01 };

    // Sparse param_idx = usize::MAX does not panic or OOM (HashMap-backed).
    let staged = state
        .prepare_step(usize::MAX, &[1.0, -2.0], &[0.5, -0.5], cfg)
        .expect("sparse index succeeds");
    state.commit_step(usize::MAX, staged);

    // Finite large gradient overflowing v = g^2 in f32 reports NonFiniteOutput, not NonFiniteInput.
    let res = state.prepare_step(0, &[1.0], &[1e25_f32], cfg);
    assert!(matches!(res, Err(HybridError::NonFiniteOutput("adamw fallback second moment", 0, _))));
}

#[test]
fn test_adamw_1d_step1_matches_bias_corrected_eps() {
    let state = AdamW1dState::default();
    let cfg = AdamW1dConfig { lr: 0.1, beta1: 0.9, beta2: 0.999, eps: 1e-2, weight_decay: 0.0 };
    let staged = state.prepare_step(0, &[1.0], &[1.0], cfg).expect("step 1");
    // Step 1: m_hat = 1.0, v_hat = 1.0 -> update = 0.1 * 1.0 / (1.0 + 0.01)
    let expected = 1.0 - 0.1 / 1.01;
    assert_abs_diff_eq!(staged.next_w[0], expected, epsilon = 1e-6);
}
