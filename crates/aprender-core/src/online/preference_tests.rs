//! Unit tests and numerical finite-difference gradient checks for preference
//! alignment objectives.

use super::{
    IpoConfig, IpoLoss, KtoConfig, KtoExample, KtoLoss, OrpoConfig, OrpoLoss, SimPoConfig,
    SimPoLoss,
};

const FD_EPS: f64 = 1e-6;
const GRAD_TOL: f64 = 1e-5;

// ============================================================================
// SimPO tests
// ============================================================================

#[test]
fn simpo_config_validation_fails_closed() {
    assert!(SimPoLoss::new(SimPoConfig::default()).is_ok());
    assert!(SimPoLoss::new(SimPoConfig {
        gamma: 0.0,
        ..SimPoConfig::default()
    })
    .is_ok());
    assert!(SimPoLoss::new(SimPoConfig {
        label_smoothing: 0.49,
        ..SimPoConfig::default()
    })
    .is_ok());

    for bad_beta in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cfg = SimPoConfig {
            beta: bad_beta,
            ..SimPoConfig::default()
        };
        assert!(SimPoLoss::new(cfg).is_err(), "beta={bad_beta} must fail");
    }
    for bad_gamma in [-1e-6, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cfg = SimPoConfig {
            gamma: bad_gamma,
            ..SimPoConfig::default()
        };
        assert!(SimPoLoss::new(cfg).is_err(), "gamma={bad_gamma} must fail");
    }
    for bad_ls in [-0.1, 0.5, 0.75, 1.0, 1.5, f64::NAN, f64::INFINITY] {
        let cfg = SimPoConfig {
            label_smoothing: bad_ls,
            ..SimPoConfig::default()
        };
        assert!(SimPoLoss::new(cfg).is_err(), "ls={bad_ls} must fail");
    }
}

#[test]
fn simpo_reward_and_loss_exact_and_length_normalized() {
    let simpo = SimPoLoss::new(SimPoConfig {
        beta: 2.0,
        gamma: 0.5,
        label_smoothing: 0.0,
    })
    .expect("valid cfg");

    // Length normalization: two responses with identical mean_logp give identical reward
    let r_short = simpo.reward_from_tokens(&[-1.0, -1.0]).expect("short");
    let r_long = simpo
        .reward_from_tokens(&[-1.0, -1.0, -1.0, -1.0])
        .expect("long");
    assert!((r_short - (-2.0)).abs() < 1e-12);
    assert!((r_short - r_long).abs() < 1e-12);

    // When beta * (mean_w - mean_l) == gamma => margin = 0 => loss = ln(2)
    let loss_zero_margin = simpo.compute(-1.0, -1.25).expect("zero margin");
    assert!((loss_zero_margin - std::f64::consts::LN_2).abs() < 1e-12);

    let loss_tok = simpo
        .compute_from_tokens(&[-1.0, -1.0], &[-1.25, -1.25, -1.25])
        .expect("from tokens");
    assert!((loss_tok - std::f64::consts::LN_2).abs() < 1e-12);

    // Empty / non-finite fail closed
    assert!(simpo.reward_from_tokens(&[]).is_err());
    assert!(simpo.compute(f64::NAN, -1.0).is_err());
    assert!(simpo.compute(-1.0, f64::INFINITY).is_err());
    assert!(simpo.gradient(f64::NEG_INFINITY, -1.0).is_err());
}

#[test]
fn simpo_analytical_gradients_match_finite_differences() {
    for ls in [0.0, 0.1, 1e-12] {
        let simpo = SimPoLoss::new(SimPoConfig {
            beta: 2.5,
            gamma: 0.75,
            label_smoothing: ls,
        })
        .expect("cfg");

        for (w, l) in [(-0.5, -1.5), (-2.0, -0.8), (-1.2, -1.2), (-0.1, -5.0)] {
            let (gw, gl) = simpo.gradient(w, l).expect("grad");
            let num_w = (simpo.compute(w + FD_EPS, l).expect("p")
                - simpo.compute(w - FD_EPS, l).expect("m"))
                / (2.0 * FD_EPS);
            let num_l = (simpo.compute(w, l + FD_EPS).expect("p")
                - simpo.compute(w, l - FD_EPS).expect("m"))
                / (2.0 * FD_EPS);

            assert!(
                (gw - num_w).abs() < GRAD_TOL,
                "SimPO grad_w mismatch (ls={ls}, w={w}, l={l}): analytic={gw} numeric={num_w}"
            );
            assert!(
                (gl - num_l).abs() < GRAD_TOL,
                "SimPO grad_l mismatch (ls={ls}, w={w}, l={l}): analytic={gl} numeric={num_l}"
            );
            assert!((gw + gl).abs() < 1e-12, "SimPO gradients must be zero-sum");
        }
    }

    // Small label_smoothing at large positive margin retains full precision without cancellation
    let tiny_ls = SimPoLoss::new(SimPoConfig {
        beta: 2.0,
        gamma: 0.0,
        label_smoothing: 1e-12,
    })
    .expect("tiny_ls");
    let (gw, gl) = tiny_ls.gradient(0.0, -25.0).expect("large margin");
    assert!((gw - 2.0e-12).abs() < 1e-20, "got gw={gw}");
    assert!((gw + gl).abs() < 1e-25);
}

// ============================================================================
// ORPO tests
// ============================================================================

#[test]
fn orpo_validation_refuses_non_negative_logp_and_bad_lambda() {
    assert!(OrpoLoss::new(OrpoConfig::default()).is_ok());
    assert!(OrpoLoss::new(OrpoConfig { lambda: 0.0 }).is_ok());
    for bad in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(OrpoLoss::new(OrpoConfig { lambda: bad }).is_err());
    }

    let orpo = OrpoLoss::new(OrpoConfig::default()).expect("cfg");
    for bad_lp in [0.0, 0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(OrpoLoss::log_odds(bad_lp).is_err());
        assert!(orpo.compute(bad_lp, -1.0).is_err());
        assert!(orpo.compute(-1.0, bad_lp).is_err());
        assert!(orpo.gradient(bad_lp, -1.0).is_err());
        assert!(orpo.gradient(-1.0, bad_lp).is_err());
    }
}

#[test]
fn orpo_loss_and_log_odds_numerical_stability() {
    let lo_half = OrpoLoss::log_odds(-std::f64::consts::LN_2).expect("half");
    assert!(lo_half.abs() < 1e-12, "got {lo_half}");

    let lo_small = OrpoLoss::log_odds(-50.0).expect("small");
    assert!((lo_small - (-50.0)).abs() < 1e-12);
    let lo_near_one = OrpoLoss::log_odds(-1e-6).expect("near one");
    assert!(lo_near_one.is_finite() && lo_near_one > 10.0);

    let orpo = OrpoLoss::new(OrpoConfig { lambda: 0.25 }).expect("cfg");
    let loss = orpo.compute(-1.5, -1.5).expect("equal");
    let expected = 1.5 + 0.25 * std::f64::consts::LN_2;
    assert!((loss - expected).abs() < 1e-12);
}

#[test]
fn orpo_analytical_gradients_match_finite_differences() {
    let orpo = OrpoLoss::new(OrpoConfig { lambda: 0.2 }).expect("cfg");

    for (w, l) in [(-0.2, -1.5), (-2.5, -0.4), (-0.7, -0.7), (-5.0, -10.0)] {
        let (gw, gl) = orpo.gradient(w, l).expect("grad");
        let num_w = (orpo.compute(w + FD_EPS, l).expect("p")
            - orpo.compute(w - FD_EPS, l).expect("m"))
            / (2.0 * FD_EPS);
        let num_l = (orpo.compute(w, l + FD_EPS).expect("p")
            - orpo.compute(w, l - FD_EPS).expect("m"))
            / (2.0 * FD_EPS);

        assert!(
            (gw - num_w).abs() < GRAD_TOL,
            "ORPO grad_w mismatch (w={w}, l={l}): analytic={gw} numeric={num_w}"
        );
        assert!(
            (gl - num_l).abs() < GRAD_TOL,
            "ORPO grad_l mismatch (w={w}, l={l}): analytic={gl} numeric={num_l}"
        );
        assert!(gw < 0.0, "ORPO grad_w must be negative");
        assert!(gl > 0.0, "ORPO grad_l must be positive");
    }
}

#[test]
fn orpo_gradient_lambda_zero_and_subnormal_logp() {
    let orpo_zero = OrpoLoss::new(OrpoConfig { lambda: 0.0 }).expect("cfg");
    let (gw0, gl0) = orpo_zero.gradient(-1e-320, -1.0).expect("lambda=0");
    assert_eq!(gw0, -1.0);
    assert_eq!(gl0, 0.0);

    let orpo = OrpoLoss::new(OrpoConfig { lambda: 0.1 }).expect("cfg");
    let (gw, gl) = orpo.gradient(-1e-320, -1.0).expect("subnormal grad");
    assert!(gw.is_finite() && gw < -1.0, "got gw={gw}");
    assert!(gl.is_finite() && gl >= 0.0, "got gl={gl}");
}

// ============================================================================
// IPO tests
// ============================================================================

#[test]
fn ipo_validation_and_zero_loss_at_target_margin() {
    assert!(IpoLoss::new(IpoConfig::default()).is_ok());
    for bad in [0.0, -0.2, 1e-320, f64::NAN, f64::INFINITY] {
        assert!(
            IpoLoss::new(IpoConfig { beta: bad }).is_err(),
            "beta={bad} must fail"
        );
    }

    let ipo = IpoLoss::new(IpoConfig { beta: 0.25 }).expect("cfg");
    assert!((ipo.target_margin() - 2.0).abs() < 1e-12);

    let loss = ipo.compute(-1.0, -3.0, -2.0, -2.0).expect("zero loss");
    assert!(loss.abs() < 1e-12);
    let (gw, gl) = ipo.gradient(-1.0, -3.0, -2.0, -2.0).expect("zero grad");
    assert!(gw.abs() < 1e-12 && gl.abs() < 1e-12);

    assert!(ipo.compute(f64::NAN, -1.0, -1.0, -1.0).is_err());
    assert!(ipo.gradient(-1.0, f64::INFINITY, -1.0, -1.0).is_err());
}

#[test]
fn ipo_analytical_gradients_match_finite_differences() {
    let ipo = IpoLoss::new(IpoConfig { beta: 0.2 }).expect("cfg");

    for (pw, pl, rw, rl) in [
        (-1.0, -2.0, -1.5, -1.5),
        (-3.0, -0.5, -1.0, -1.0),
        (-0.5, -5.0, -2.0, -1.0),
    ] {
        let (gw, gl) = ipo.gradient(pw, pl, rw, rl).expect("grad");
        let num_w = (ipo.compute(pw + FD_EPS, pl, rw, rl).expect("p")
            - ipo.compute(pw - FD_EPS, pl, rw, rl).expect("m"))
            / (2.0 * FD_EPS);
        let num_l = (ipo.compute(pw, pl + FD_EPS, rw, rl).expect("p")
            - ipo.compute(pw, pl - FD_EPS, rw, rl).expect("m"))
            / (2.0 * FD_EPS);

        assert!(
            (gw - num_w).abs() < GRAD_TOL,
            "IPO grad_w mismatch: analytic={gw} numeric={num_w}"
        );
        assert!(
            (gl - num_l).abs() < GRAD_TOL,
            "IPO grad_l mismatch: analytic={gl} numeric={num_l}"
        );
        assert!((gw + gl).abs() < 1e-12);
    }
}

// ============================================================================
// KTO tests
// ============================================================================

#[test]
fn kto_validation_and_z0_estimator() {
    assert!(KtoLoss::new(KtoConfig::default()).is_ok());
    for bad in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        assert!(KtoLoss::new(KtoConfig {
            beta: bad,
            ..KtoConfig::default()
        })
        .is_err());
        assert!(KtoLoss::new(KtoConfig {
            lambda_d: bad,
            ..KtoConfig::default()
        })
        .is_err());
        assert!(KtoLoss::new(KtoConfig {
            lambda_u: bad,
            ..KtoConfig::default()
        })
        .is_err());
    }

    let kto = KtoLoss::new(KtoConfig::default()).expect("cfg");
    assert!(kto.estimate_z0(&[], &[]).is_err());
    assert!(kto.estimate_z0(&[-1.0], &[-1.0, -2.0]).is_err());
    assert!(kto.estimate_z0(&[f64::NAN], &[-1.0]).is_err());
    assert!(kto.estimate_z0_from_examples(&[]).is_err());
    assert!(kto.compute_batch_with_z0(&[], 0.0).is_err());

    let z0_clamped = kto.estimate_z0(&[-3.0, -4.0], &[-1.0, -2.0]).expect("z0");
    assert_eq!(z0_clamped, 0.0);

    let z0_pos = kto.estimate_z0(&[-1.5, -0.5], &[-2.0, -2.0]).expect("z0");
    assert!((z0_pos - 1.0).abs() < 1e-12);
}

#[test]
fn kto_analytical_gradients_match_finite_differences() {
    let kto = KtoLoss::new(KtoConfig {
        beta: 0.5,
        lambda_d: 1.33,
        lambda_u: 1.0,
    })
    .expect("cfg");

    let z0 = 0.4;
    let cases = [
        KtoExample {
            policy_logp: -1.2,
            ref_logp: -2.0,
            desirable: true,
        },
        KtoExample {
            policy_logp: -3.5,
            ref_logp: -2.0,
            desirable: true,
        },
        KtoExample {
            policy_logp: -1.0,
            ref_logp: -2.0,
            desirable: false,
        },
        KtoExample {
            policy_logp: -4.0,
            ref_logp: -2.0,
            desirable: false,
        },
    ];

    for ex in cases {
        let g = kto.gradient_example(&ex, z0).expect("grad");
        let ex_p = KtoExample {
            policy_logp: ex.policy_logp + FD_EPS,
            ..ex
        };
        let ex_m = KtoExample {
            policy_logp: ex.policy_logp - FD_EPS,
            ..ex
        };
        let num = (kto.compute_example(&ex_p, z0).expect("p")
            - kto.compute_example(&ex_m, z0).expect("m"))
            / (2.0 * FD_EPS);
        assert!(
            (g - num).abs() < GRAD_TOL,
            "KTO grad mismatch (desirable={}): analytic={g} numeric={num}",
            ex.desirable
        );
        if ex.desirable {
            assert!(g < 0.0, "desirable grad must be negative");
        } else {
            assert!(g > 0.0, "undesirable grad must be positive");
        }
    }

    let (batch_loss, batch_z0, grads) = kto.compute_batch(&cases).expect("batch");
    assert!(batch_loss > 0.0 && batch_loss.is_finite());
    assert!(batch_z0 >= 0.0);
    assert_eq!(grads.len(), cases.len());

    let (ext_loss, ext_grads) = kto.compute_batch_with_z0(&cases, z0).expect("ext z0");
    assert!(ext_loss > 0.0 && ext_loss.is_finite());
    assert_eq!(ext_grads.len(), cases.len());
}

#[test]
fn kto_gradient_avoids_weight_beta_overflow_cancellation() {
    // weight * beta = 1e400 overflows f64, yet weight * beta * sigmoid(-1000) * sigmoid(1000)
    // is finite (~ -5.09e-35). Log-space computation avoids inf * 0.0 = NaN.
    let kto = KtoLoss::new(KtoConfig {
        beta: 1e200,
        lambda_d: 1e200,
        lambda_u: 1.0,
    })
    .expect("cfg");
    let ex = KtoExample {
        policy_logp: -1e-197,
        ref_logp: 0.0,
        desirable: true,
    };
    let g = kto.gradient_example(&ex, 0.0).expect("finite grad");
    assert!(g.is_finite() && g < 0.0 && g.abs() < 1e-30, "got g={g}");
}
