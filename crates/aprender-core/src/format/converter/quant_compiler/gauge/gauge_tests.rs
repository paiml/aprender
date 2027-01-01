//! Unit and falsification tests for ecosystem-safe bilinear gauges.

use crate::error::AprenderError;

use super::*;

fn matvec(w: &[f64], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows];
    for r in 0..rows {
        let mut acc = 0.0_f64;
        for c in 0..cols {
            acc += w[r * cols + c] * x[c];
        }
        out[r] = acc;
    }
    out
}

fn silu(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

#[test]
fn falsify_nq_003_bilinear_gauge_invariance_and_law1() {
    let mut cfg = GaugeConfig::default();
    assert!(cfg.validate().is_ok());

    cfg.fold_rmsnorm_into_2bit = true;
    assert!(matches!(
        cfg.validate(),
        Err(AprenderError::ValidationError { .. })
    ));
    cfg.fold_rmsnorm_into_2bit = false;

    cfg.post_norm_orthogonal_rot = true;
    assert!(matches!(
        cfg.validate(),
        Err(AprenderError::ValidationError { .. })
    ));
    cfg.post_norm_orthogonal_rot = false;

    cfg.enable_residual_perm = true;
    assert!(matches!(
        cfg.validate(),
        Err(AprenderError::ValidationError { .. })
    ));
    cfg.ack_breaks_ecosystem = true;
    assert!(cfg.validate().is_ok());

    let d_ff = 6;
    let d_model = 4;
    let x = [0.7, -1.2, 0.35, 2.1];
    let w_gate: Vec<f64> = (0..d_ff * d_model)
        .map(|i| ((i as f64) * 0.17 - 1.1).sin())
        .collect();
    let mut w_up: Vec<f64> = (0..d_ff * d_model)
        .map(|i| ((i as f64) * 0.23 + 0.4).cos())
        .collect();
    let mut w_down: Vec<f64> = (0..d_model * d_ff)
        .map(|i| ((i as f64) * 0.31 - 0.8).sin())
        .collect();

    let swiglu_forward = |w_u: &[f64], w_d: &[f64]| -> Vec<f64> {
        let g = matvec(&w_gate, &x, d_ff, d_model);
        let u = matvec(w_u, &x, d_ff, d_model);
        let hidden: Vec<f64> = g
            .iter()
            .zip(u.iter())
            .map(|(&gv, &uv)| silu(gv) * uv)
            .collect();
        matvec(w_d, &hidden, d_model, d_ff)
    };

    let y_before = swiglu_forward(&w_up, &w_down);
    let scales = [0.78, 1.25, 0.91, 1.31, 0.82, 1.12];
    apply_swiglu_bilinear_gauge(
        &mut w_up,
        &mut w_down,
        d_ff,
        d_model,
        &scales,
        GaugeBounds::default(),
    )
    .unwrap();
    let y_after = swiglu_forward(&w_up, &w_down);
    assert!(max_abs_diff(&y_before, &y_after) < 1e-13);

    let n_kv_heads = 2;
    let n_q_heads = 4;
    let head_dim = 3;
    let gqa_ratio = n_q_heads / n_kv_heads;
    let v_out = n_kv_heads * head_dim;
    let o_in = n_q_heads * head_dim;

    let mut w_v: Vec<f64> = (0..v_out * d_model)
        .map(|i| ((i as f64) * 0.29 + 0.1).sin())
        .collect();
    let mut w_o: Vec<f64> = (0..d_model * o_in)
        .map(|i| ((i as f64) * 0.19 - 0.5).cos())
        .collect();

    let xs = [[0.5, -0.8, 1.2, 0.3], [-1.1, 0.4, 0.7, -0.9]];
    let alphas = [[0.3, 0.7], [0.8, 0.2], [0.45, 0.55], [0.1, 0.9]];

    let gqa_forward = |wv: &[f64], wo: &[f64]| -> Vec<f64> {
        let v0 = matvec(wv, &xs[0], v_out, d_model);
        let v1 = matvec(wv, &xs[1], v_out, d_model);
        let mut concat = vec![0.0_f64; o_in];
        for h in 0..n_kv_heads {
            for g in 0..gqa_ratio {
                let qh = h * gqa_ratio + g;
                for c in 0..head_dim {
                    let vi = h * head_dim + c;
                    concat[qh * head_dim + c] = alphas[qh][0] * v0[vi] + alphas[qh][1] * v1[vi];
                }
            }
        }
        matvec(wo, &concat, d_model, o_in)
    };

    let gqa_before = gqa_forward(&w_v, &w_o);
    let vo_scales = [0.80, 1.20, 0.95, 1.30, 0.77, 1.08];
    let perm = [2, 0, 1];
    apply_gqa_vo_bilinear_gauge(
        &mut w_v,
        &mut w_o,
        n_kv_heads,
        n_q_heads,
        head_dim,
        d_model,
        &vo_scales,
        Some(&perm),
        GaugeBounds::default(),
    )
    .unwrap();
    let gqa_after = gqa_forward(&w_v, &w_o);
    assert!(max_abs_diff(&gqa_before, &gqa_after) < 1e-13);
}

#[test]
fn test_prenorm_diagonal_gauge_exact_invariance_and_guards() {
    let d_model = 4;
    let x_normed = [1.1, -0.6, 0.9, -1.4];
    let mut gamma = [0.95, 1.15, 0.85, 1.05];
    let mut w_q: Vec<f64> = (0..3 * d_model).map(|i| (i as f64) * 0.25 - 0.9).collect();
    let mut w_k: Vec<f64> = (0..2 * d_model).map(|i| (i as f64) * 0.35 - 0.5).collect();

    let prenorm_out = |g: &[f64], w: &[f64], rows: usize| -> Vec<f64> {
        let scaled_x: Vec<f64> = x_normed.iter().zip(g.iter()).map(|(a, b)| a * b).collect();
        matvec(w, &scaled_x, rows, d_model)
    };

    let q_before = prenorm_out(&gamma, &w_q, 3);
    let k_before = prenorm_out(&gamma, &w_k, 2);

    let scales = [0.80, 1.25, 0.90, 1.15];
    let cfg = GaugeConfig::default();

    // Empty linear_weights must fail closed without mutating gamma.
    let gamma_snap = gamma;
    let mut empty: [&mut [f64]; 0] = [];
    assert!(apply_prenorm_diagonal_gauge(&mut gamma, &mut empty, d_model, &scales, &cfg).is_err());
    assert_eq!(gamma, gamma_snap);

    // Prohibited GaugeConfig must fail closed.
    let mut bad_cfg = GaugeConfig::default();
    bad_cfg.fold_rmsnorm_into_2bit = true;
    {
        let mut weights: [&mut [f64]; 1] = [&mut w_q];
        assert!(
            apply_prenorm_diagonal_gauge(&mut gamma, &mut weights, d_model, &scales, &bad_cfg)
                .is_err()
        );
    }

    // Valid call preserves forward outputs exactly.
    {
        let mut weights: [&mut [f64]; 2] = [&mut w_q, &mut w_k];
        apply_prenorm_diagonal_gauge(&mut gamma, &mut weights, d_model, &scales, &cfg).unwrap();
    }

    let q_after = prenorm_out(&gamma, &w_q, 3);
    let k_after = prenorm_out(&gamma, &w_k, 2);
    assert!(max_abs_diff(&q_before, &q_after) < 1e-13);
    assert!(max_abs_diff(&k_before, &k_after) < 1e-13);
}

#[test]
fn test_cauchy_schwarz_scale_clamping_and_zero_safety() {
    let act = [16.0, 0.01, 0.0, 4.0];
    let wt = [1.0, 10.0, 2.0, 0.0];
    let bounds = GaugeBounds::default();
    let scales = compute_cauchy_schwarz_scale(&act, &wt, bounds).unwrap();
    assert!((scales[0] - 1.33).abs() < 1e-12);
    assert!((scales[1] - 0.75).abs() < 1e-12);
    assert!((scales[2] - 1.0).abs() < 1e-12);
    assert!((scales[3] - 1.0).abs() < 1e-12);

    let err = compute_cauchy_schwarz_scale(&[f64::NAN], &[1.0], bounds).unwrap_err();
    assert!(matches!(err, AprenderError::InvalidHyperparameter { .. }));
}

#[test]
fn test_invalid_bounds_and_permutation_refused() {
    let bad_bounds = GaugeBounds {
        s_min: 1.1,
        s_max: 1.5,
    };
    assert!(bad_bounds.validate().is_err());

    let mut w_v = vec![1.0; 2 * 3 * 4];
    let mut w_o = vec![1.0; 4 * 4 * 3];
    let scales = [1.0; 6];
    let bad_perm = [0, 0, 2];
    let err = apply_gqa_vo_bilinear_gauge(
        &mut w_v,
        &mut w_o,
        2,
        4,
        3,
        4,
        &scales,
        Some(&bad_perm),
        GaugeBounds::default(),
    )
    .unwrap_err();
    assert!(matches!(err, AprenderError::ValidationError { .. }));
}
