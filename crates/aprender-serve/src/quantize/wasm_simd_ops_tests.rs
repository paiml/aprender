use super::*;

#[test]
fn test_fast_exp_f32_accuracy_over_full_normal_range() {
    let mut max_rel_err = 0.0f32;
    // Sweep [-87.0, 87.75] in 0.25 increments (700 points) + boundary 87.99
    for step in -348..=351 {
        let x = step as f32 * 0.25;
        let got = fast_exp_f32(x);
        let want = x.exp();
        let rel = (got - want).abs() / want.max(f32::MIN_POSITIVE);
        if rel > max_rel_err {
            max_rel_err = rel;
        }
        assert!(
            rel < 1e-6,
            "fast_exp_f32({x})={got} vs exp={want} (rel={rel})"
        );
    }
    assert!(max_rel_err < 1e-6);
}

#[test]
fn test_fast_exp_f32_special_and_boundary_values() {
    assert_eq!(fast_exp_f32(0.0), 1.0);
    assert!(fast_exp_f32(f32::NAN).is_nan());
    // Exact underflow boundary EXP_MIN and below
    assert_eq!(fast_exp_f32(EXP_MIN), 0.0);
    assert_eq!(fast_exp_f32(-100.0), 0.0);
    assert_eq!(fast_exp_f32(f32::NEG_INFINITY), 0.0);
    // Just above EXP_MIN must be positive and finite (kills <= -> < or wrong EXP_MIN)
    let above_min = fast_exp_f32(-87.0);
    assert!(above_min > 0.0 && above_min.is_finite());
    // Exact overflow boundary literal 88.0 (kills reverting EXP_MAX to 88.72) and above
    assert_eq!(fast_exp_f32(88.0), f32::INFINITY);
    assert_eq!(fast_exp_f32(88.2), f32::INFINITY);
    assert_eq!(fast_exp_f32(EXP_MAX), f32::INFINITY);
    assert_eq!(fast_exp_f32(100.0), f32::INFINITY);
    assert_eq!(fast_exp_f32(f32::INFINITY), f32::INFINITY);
    // Just below EXP_MAX (88.0) must be finite, positive, and within <1e-6 rel err (k=127, no pow2k overflow)
    let below_max = fast_exp_f32(87.99);
    let want_max = 87.99f32.exp();
    assert!(below_max.is_finite() && (below_max - want_max).abs() / want_max < 1e-6);
}

#[test]
fn test_fast_exp_f32_cody_waite_high_k_precision() {
    // At x = ±50.0 (k = ±72), dropping LN2_LO degrades rel_err from <1e-6 to >1e-4
    for x in [-50.0f32, -25.3, 25.3, 50.0, 75.7] {
        let got = fast_exp_f32(x);
        let want = x.exp();
        let rel = (got - want).abs() / want;
        assert!(rel < 1e-6, "Cody-Waite drift at x={x}: rel={rel}");
    }
}

#[test]
fn test_fast_exp_f32_swiglu_and_softmax_parity() {
    // Verify SwiGLU and Softmax using fast_exp_f32 match std f32::exp within 1e-6
    let gate = [-10.0f32, -2.5, -0.5, 0.0, 0.5, 2.5, 10.0, 88.0];
    let up = [0.5f32, -1.2, 3.0, 1.0, -0.7, 2.2, -0.3, 1.5];
    for (&g, &u) in gate.iter().zip(&up) {
        let got = (g / (1.0 + fast_exp_f32(-g))) * u;
        let want = (g / (1.0 + (-g).exp())) * u;
        assert!(
            (got - want).abs() <= 1e-5 * want.abs().max(1.0),
            "SwiGLU mismatch at g={g}: {got} vs {want}"
        );
    }

    let logits = [-3.0f32, -1.0, 0.0, 1.5, 4.2, 2.1, -0.5, 0.8];
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let fast_exps: Vec<f32> = logits.iter().map(|&v| fast_exp_f32(v - max)).collect();
    let ref_exps: Vec<f32> = logits.iter().map(|&v| (v - max).exp()).collect();
    let fast_sum: f32 = fast_exps.iter().sum();
    let ref_sum: f32 = ref_exps.iter().sum();
    for (fe, re) in fast_exps.iter().zip(&ref_exps) {
        assert!((fe / fast_sum - re / ref_sum).abs() < 1e-6);
    }
}
