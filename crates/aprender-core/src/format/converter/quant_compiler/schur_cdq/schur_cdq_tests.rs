//! Unit and falsification tests for Schur-CDQ, Ledoit-Wolf shrinkage, KKT scales, and Pareto guard.

use super::*;

#[test]
fn falsify_nq_004_lw_shrinkage_exact_identity_and_validation() {
    let h = vec![4.0, 2.0, -1.0, 2.0, 5.0, 3.0, -1.0, 3.0, 6.0];
    let shrunk = apply_lw_shrinkage(&h, 3, OMEGA_LW_ETA).unwrap();
    let keep = 1.0 - OMEGA_LW_ETA;

    for r in 0..3 {
        for c in 0..3 {
            let idx = r * 3 + c;
            let expected = if r == c { h[idx] } else { keep * h[idx] };
            assert!((shrunk[idx] - expected).abs() < 1e-12);
        }
    }

    assert_eq!(apply_lw_shrinkage(&h, 3, 0.0).unwrap(), h);
    let diag_only = apply_lw_shrinkage(&h, 3, 1.0).unwrap();
    for r in 0..3 {
        for c in 0..3 {
            let expected = if r == c { h[r * 3 + c] } else { 0.0 };
            assert!((diag_only[r * 3 + c] - expected).abs() < 1e-15);
        }
    }

    // Reject invalid dims, eta, non-finite, asymmetric, and negative diagonal Hessians.
    assert!(apply_lw_shrinkage(&h, 0, 0.28).is_err());
    assert!(apply_lw_shrinkage(&h, 2, 0.28).is_err());
    assert!(apply_lw_shrinkage(&h, 3, -0.01).is_err());
    assert!(apply_lw_shrinkage(&h, 3, 1.01).is_err());
    assert!(apply_lw_shrinkage(&h, 3, f64::NAN).is_err());
    assert!(apply_lw_shrinkage(&[1.0, f64::INFINITY, 0.0, 1.0], 2, 0.28).is_err());
    assert!(apply_lw_shrinkage(&[1.0, 2.0, 0.0, 1.0], 2, 0.28).is_err());
    assert!(apply_lw_shrinkage(&[-1.0, 0.0, 0.0, 1.0], 2, 0.28).is_err());
}

#[test]
fn falsify_nq_004_f16_bracketing_exact_and_1d_hessian_ray() {
    for exact in [0.0, 1.0, -2.5, 0.5, 65_504.0, -65_504.0, 2.0_f64.powi(-24)] {
        let (lo, hi) = f64_to_f16_bracketing_pair(exact);
        assert_eq!(lo, exact);
        assert_eq!(hi, exact);
    }

    let ulp = 2.0_f64.powi(-10);
    let mid = 1.0 + 0.37 * ulp;
    let (lo, hi) = f64_to_f16_bracketing_pair(mid);
    assert_eq!(lo, 1.0);
    assert_eq!(hi, 1.0 + ulp);

    let neg_mid = -(1.0 + 0.63 * ulp);
    let (nlo, nhi) = f64_to_f16_bracketing_pair(neg_mid);
    assert_eq!(nlo, -(1.0 + ulp));
    assert_eq!(nhi, -1.0);

    let sub_ulp = 2.0_f64.powi(-24);
    let (slo, shi) = f64_to_f16_bracketing_pair(1.4 * sub_ulp);
    assert_eq!(slo, sub_ulp);
    assert_eq!(shi, 2.0 * sub_ulp);

    let a = 12.5;
    let b = a * (1.0 + 0.72 * ulp);
    let (best_d, reduction) = hessian_ray_scale_f16(a, b).unwrap();
    assert_eq!(best_d, 1.0 + ulp);
    assert!(reduction >= 0.0);

    assert!(hessian_ray_scale_f16(0.0, 1.0).is_err());
    assert!(hessian_ray_scale_f16(-1.0, 1.0).is_err());
    assert!(hessian_ray_scale_f16(1.0, f64::NAN).is_err());
    assert!(hessian_ray_scale_f16(f64::INFINITY, 1.0).is_err());
    // Overflowing d_star = b / a or objective must fail closed rather than returning Ok((inf, 0.0)).
    assert!(hessian_ray_scale_f16(1e-308, 1e308).is_err());
    assert!(hessian_ray_scale_f16(1e308, 1e308).is_err());
}

#[test]
fn falsify_nq_005_bilinear_2d_kkt_beats_independent_rne() {
    let ulp = 2.0_f64.powi(-10);
    let d_star = 1.0 + 0.45 * ulp;
    let m_star = 1.0 + 0.55 * ulp;

    let (p11, p12, p22) = (100.0, -99.0, 100.0);
    let b1 = p11 * d_star + p12 * m_star;
    let b2 = p12 * d_star + p22 * m_star;

    let (best_d, best_m, best_obj) = bilinear_2d_d_dmin_kkt(p11, p12, p22, b1, b2).unwrap();
    let (rne_d, rne_m) = (1.0, 1.0 + ulp);
    let rne_obj = p11 * rne_d * rne_d + 2.0 * p12 * rne_d * rne_m + p22 * rne_m * rne_m
        - 2.0 * b1 * rne_d
        - 2.0 * b2 * rne_m;

    assert!(best_obj < rne_obj - 1e-6);
    assert!((best_d - best_m).abs() < 1e-15);

    assert!(bilinear_2d_d_dmin_kkt(1.0, 1.0, 1.0, 1.0, 1.0).is_err());
    assert!(bilinear_2d_d_dmin_kkt(-1.0, 0.0, 1.0, 1.0, 1.0).is_err());
    assert!(bilinear_2d_d_dmin_kkt(1.0, 0.0, 0.0, 1.0, 1.0).is_err());
    assert!(bilinear_2d_d_dmin_kkt(1.0, 2.0, 1.0, 1.0, 1.0).is_err());
    assert!(bilinear_2d_d_dmin_kkt(f64::NAN, 0.0, 1.0, 1.0, 1.0).is_err());
    assert!(bilinear_2d_d_dmin_kkt(1.0, 0.0, f64::INFINITY, 1.0, 1.0).is_err());
    // Overflowing determinant (inf - inf = NaN or +inf), optimum, or objective must fail closed.
    assert!(bilinear_2d_d_dmin_kkt(1e200, 1e200, 1e200, 1.0, 1.0).is_err());
    assert!(bilinear_2d_d_dmin_kkt(1e200, 0.0, 1e200, 1.0, 1.0).is_err());
    assert!(bilinear_2d_d_dmin_kkt(1e-200, 0.0, 1e-100, 1e200, 1e200).is_err());
    assert!(bilinear_2d_d_dmin_kkt(1e308, 0.0, 1.0, 1e308, 1.0).is_err());
}

#[test]
fn falsify_nq_005_margin_criticality_and_softcap_fisher() {
    assert_eq!(
        margin_weighted_token_criticality(0.1).unwrap(),
        MARGIN_CLIP_MAX
    );
    assert_eq!(
        margin_weighted_token_criticality(1e-200).unwrap(),
        MARGIN_CLIP_MAX
    );
    assert_eq!(
        margin_weighted_token_criticality(10.0).unwrap(),
        MARGIN_CLIP_MIN
    );
    assert_eq!(
        margin_weighted_token_criticality(1e200).unwrap(),
        MARGIN_CLIP_MIN
    );
    assert!((margin_weighted_token_criticality(1.0).unwrap() - 1.0).abs() < 1e-15);
    assert!(margin_weighted_token_criticality(0.0).is_err());
    assert!(margin_weighted_token_criticality(-0.5).is_err());
    assert!(margin_weighted_token_criticality(f64::NAN).is_err());

    assert!((softcap_fisher_jacobian_sq(0.0, OMEGA_SOFTCAP).unwrap() - 1.0).abs() < 1e-15);
    assert!((softcap_fisher_jacobian_sq(10.0, OMEGA_SOFTCAP).unwrap() - 0.5625).abs() < 1e-15);
    assert_eq!(
        softcap_fisher_jacobian_sq(OMEGA_SOFTCAP, OMEGA_SOFTCAP).unwrap(),
        0.0
    );
    assert_eq!(
        softcap_fisher_jacobian_sq(-25.0, OMEGA_SOFTCAP).unwrap(),
        0.0
    );
    assert!(softcap_fisher_jacobian_sq(1.0, 0.0).is_err());
    assert!(softcap_fisher_jacobian_sq(f64::INFINITY, OMEGA_SOFTCAP).is_err());
}

#[test]
fn falsify_nq_006_deployed_stream_pareto_guard() {
    let cfg = DeployedStreamGuardConfig::default();
    let base = [0.10, 0.20, 0.15, 0.30, 0.25];
    let cand_ok = [0.101, 0.198, 0.152, 0.295, 0.254];
    assert!(
        check_deployed_stream_pareto_guard(&base, &cand_ok, 1.0, 1.10, 0.50, 0.51, &cfg).unwrap()
    );

    let cand_dom_fail = [0.101, 0.205, 0.152, 0.295, 0.254];
    assert!(
        !check_deployed_stream_pareto_guard(&base, &cand_dom_fail, 1.0, 1.0, 0.50, 0.50, &cfg)
            .unwrap()
    );
    assert!(
        !check_deployed_stream_pareto_guard(&base, &cand_ok, 1.0, 1.16, 0.50, 0.50, &cfg).unwrap()
    );
    assert!(
        !check_deployed_stream_pareto_guard(&base, &cand_ok, 1.0, 1.0, 0.50, 0.52, &cfg).unwrap()
    );
    assert!(check_deployed_stream_pareto_guard(&[], &[], 1.0, 1.0, 0.5, 0.5, &cfg).is_err());
    assert!(
        check_deployed_stream_pareto_guard(&base, &cand_ok[..3], 1.0, 1.0, 0.5, 0.5, &cfg).is_err()
    );
}

#[test]
fn falsify_nq_006_cdquant_refine_block_lyapunov_monotone() {
    let raw_h = vec![
        5.0, 1.2, -0.5, 0.3, //
        1.2, 4.0, 0.8, -0.4, //
        -0.5, 0.8, 6.0, 1.1, //
        0.3, -0.4, 1.1, 3.5, //
    ];
    let h_shrunk = apply_lw_shrinkage(&raw_h, 4, OMEGA_LW_ETA).unwrap();
    let w_orig = [0.52, -0.24, 0.76, -0.51];
    let q_init = [0i8, 0, 0, 0];
    let scale = 0.25;

    let mut init_loss = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            init_loss += w_orig[i] * h_shrunk[i * 4 + j] * w_orig[j];
        }
    }

    let (q_ref, final_loss, flips) =
        cdquant_refine_block(&w_orig, &q_init, &h_shrunk, scale, -8, 7, 16).unwrap();

    assert!(flips > 0);
    assert!(final_loss < init_loss * 0.05);
    assert_eq!(q_ref, vec![2, -1, 3, -2]);

    let (q_ref2, final_loss2, flips2) =
        cdquant_refine_block(&w_orig, &q_ref, &h_shrunk, scale, -8, 7, 16).unwrap();
    assert_eq!(flips2, 0);
    assert_eq!(q_ref2, q_ref);
    assert!((final_loss2 - final_loss).abs() < 1e-15);

    // Out-of-range q_init must fail closed (not silently clamp).
    assert!(cdquant_refine_block(&w_orig, &[10, 0, 0, 0], &h_shrunk, scale, -8, 7, 4).is_err());
    assert!(cdquant_refine_block(&[], &[], &[], scale, -8, 7, 4).is_err());
    assert!(cdquant_refine_block(&w_orig, &q_init, &h_shrunk, 0.0, -8, 7, 4).is_err());
    assert!(cdquant_refine_block(&w_orig, &q_init, &h_shrunk, scale, 5, -5, 4).is_err());
}
