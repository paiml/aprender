//! Unit tests and numerical finite-difference gradient checks for preference
//! alignment objectives.

use super::{SimPoConfig, SimPoLoss};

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
