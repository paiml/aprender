//! Unit tests for GRPO and reasoning RLVR objectives.

use super::{GrpoConfig, GrpoLoss, GrpoVariant};

#[test]
fn config_validation_fails_closed_on_invalid_hyperparameters() {
    assert!(GrpoLoss::new(GrpoConfig::default()).is_ok());
    let zero_kl = GrpoConfig {
        kl_coeff: 0.0,
        ..GrpoConfig::default()
    };
    assert!(GrpoLoss::new(zero_kl).is_ok());

    for bad_clip in [0.0, -0.1, 1.0, 1.5, f64::NAN, f64::INFINITY] {
        let cfg = GrpoConfig {
            clip_eps: bad_clip,
            ..GrpoConfig::default()
        };
        assert!(GrpoLoss::new(cfg).is_err(), "clip_eps={bad_clip} must fail");
    }
    for bad_kl in [-1e-9, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cfg = GrpoConfig {
            kl_coeff: bad_kl,
            ..GrpoConfig::default()
        };
        assert!(GrpoLoss::new(cfg).is_err(), "kl_coeff={bad_kl} must fail");
    }
    for bad_eps in [0.0, -1e-8, f64::NAN, f64::INFINITY] {
        let cfg = GrpoConfig {
            std_eps: bad_eps,
            ..GrpoConfig::default()
        };
        assert!(GrpoLoss::new(cfg).is_err(), "std_eps={bad_eps} must fail");
    }
    for bad_hi in [-0.01, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cfg = GrpoConfig {
            clip_eps_high: Some(bad_hi),
            ..GrpoConfig::default()
        };
        assert!(
            GrpoLoss::new(cfg).is_err(),
            "clip_eps_high={bad_hi} must fail"
        );
    }
    assert!(GrpoLoss::new(GrpoConfig::dr_grpo(Some(0))).is_err());
    assert!(GrpoLoss::new(GrpoConfig {
        overlong_max_len: Some(10),
        overlong_cache_len: None,
        ..GrpoConfig::dapo()
    })
    .is_err());
    assert!(GrpoLoss::new(GrpoConfig {
        overlong_max_len: Some(10),
        overlong_cache_len: Some(11),
        ..GrpoConfig::dapo()
    })
    .is_err());
}

#[test]
fn group_advantages_pin_exact_literals_zero_mean_and_zero_variance() {
    // Population std (divisor n): rewards [0.0, 2.0] -> mean=1.0, var=1.0, std=1.0;
    // with std_eps=0.25 -> denom=1.25 => A = [-1.0/1.25, +1.0/1.25] = [-0.8, +0.8] (exact).
    let grpo = GrpoLoss::new(GrpoConfig {
        clip_eps: 0.2,
        kl_coeff: 0.0,
        std_eps: 0.25,
        ..GrpoConfig::default()
    })
    .expect("cfg");
    let adv = grpo.group_advantages(&[0.0, 2.0]).expect("advantages");
    assert_eq!(adv, vec![-0.8, 0.8]);
    assert_eq!(adv.iter().sum::<f64>(), 0.0);

    // 4-element group [1.0, 3.0, 3.0, 5.0]: mean=3.0, var=(4+0+0+4)/4=2.0 -> sum(A_i) == 0
    let adv4 = grpo.group_advantages(&[1.0, 3.0, 3.0, 5.0]).expect("adv4");
    assert!(adv4.iter().sum::<f64>().abs() < 1e-12);
    assert!((adv4[1]).abs() < 1e-12 && (adv4[2]).abs() < 1e-12);
    assert!((adv4[0] + adv4[3]).abs() < 1e-12 && adv4[3] > 0.0);

    // Zero-variance groups (exact + non-representable 0.1 + single-element) -> exact 0.0
    assert_eq!(
        grpo.group_advantages(&[5.0, 5.0, 5.0])
            .expect("exact const"),
        vec![0.0, 0.0, 0.0]
    );
    assert_eq!(
        grpo.group_advantages(&[0.1, 0.1, 0.1]).expect("0.1 const"),
        vec![0.0, 0.0, 0.0]
    );
    assert_eq!(
        grpo.group_advantages(&[42.0]).expect("singleton"),
        vec![0.0]
    );
}

#[test]
fn compute_loss_pins_unclipped_clipped_and_kl_penalty_exact_literals() {
    // Rewards [0.0, 2.0] with std_eps=0.25 => A = [-0.8, +0.8].
    // Unclipped case: logprobs == old_logprobs => ratio = 1.0, surr = [-0.8, +0.8], mean(-surr) = 0.0.
    // Linear k1 KL with kl_coeff = 0.5, logprobs = [-1.0, -2.0], ref_logprobs = [-2.0, -2.0]:
    //   kl_0 = 0.5 * 1.0 = 0.5, kl_1 = 0.5 * 0.0 = 0.0 => mean KL = 0.25, total loss = 0.25.
    let grpo = GrpoLoss::new(GrpoConfig {
        clip_eps: 0.2,
        kl_coeff: 0.5,
        std_eps: 0.25,
        ..GrpoConfig::default()
    })
    .expect("cfg");
    let loss_unclipped = grpo
        .compute_loss(&[-1.0, -2.0], &[-1.0, -2.0], &[-2.0, -2.0], &[0.0, 2.0])
        .expect("unclipped loss");
    assert!(
        (loss_unclipped - 0.25).abs() < 1e-12,
        "got {loss_unclipped}"
    );

    // Clipped upper ratio case (A_1 = +0.8 > 0, ratio_1 = exp(ln(1.5)) = 1.5 > 1.2 => clipped to 1.2):
    //   i=0: ratio_0 = 1.0, A_0 = -0.8 => surr_0 = -0.8
    //   i=1: ratio_1 = 1.5, A_1 = +0.8 => min(1.5*0.8, 1.2*0.8) = 0.96
    //   kl_coeff = 0.0 => loss = -(-0.8 + 0.96) / 2 = -0.08
    let grpo_no_kl = GrpoLoss::new(GrpoConfig {
        clip_eps: 0.2,
        kl_coeff: 0.0,
        std_eps: 0.25,
        ..GrpoConfig::default()
    })
    .expect("cfg");
    let loss_clip_hi = grpo_no_kl
        .compute_loss(&[0.0, 1.5_f64.ln()], &[0.0, 0.0], &[0.0, 0.0], &[0.0, 2.0])
        .expect("clipped high");
    assert!((loss_clip_hi - (-0.08)).abs() < 1e-12, "got {loss_clip_hi}");

    // Clipped lower ratio case (A_0 = -0.8 < 0, ratio_0 = exp(ln(0.5)) = 0.5 < 0.8 => clipped to 0.8):
    //   i=0: ratio_0 = 0.5, A_0 = -0.8 => min(0.5*(-0.8)=-0.4, 0.8*(-0.8)=-0.64) = -0.64
    //   i=1: ratio_1 = 1.0, A_1 = +0.8 => surr_1 = +0.8
    //   loss = -(-0.64 + 0.8) / 2 = -0.08
    let loss_clip_lo = grpo_no_kl
        .compute_loss(&[0.5_f64.ln(), 0.0], &[0.0, 0.0], &[0.0, 0.0], &[0.0, 2.0])
        .expect("clipped low");
    assert!((loss_clip_lo - (-0.08)).abs() < 1e-12, "got {loss_clip_lo}");
}

#[test]
fn compute_loss_fails_closed_on_empty_mismatched_non_finite_and_overflow() {
    let grpo = GrpoLoss::new(GrpoConfig::default()).expect("cfg");

    // Empty & mismatched lengths
    assert!(grpo.group_advantages(&[]).is_err());
    assert!(grpo.compute_loss(&[], &[], &[], &[]).is_err());
    assert!(grpo
        .compute_loss(&[-1.0], &[-1.0, -1.0], &[-1.0], &[1.0])
        .is_err());
    assert!(grpo
        .compute_loss(&[-1.0], &[-1.0], &[-1.0, -1.0], &[1.0])
        .is_err());
    assert!(grpo
        .compute_loss(&[-1.0], &[-1.0], &[-1.0], &[1.0, 2.0])
        .is_err());

    // Non-finite inputs across every slice
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(grpo.group_advantages(&[bad]).is_err());
        assert!(grpo.compute_loss(&[bad], &[0.0], &[0.0], &[1.0]).is_err());
        assert!(grpo.compute_loss(&[0.0], &[bad], &[0.0], &[1.0]).is_err());
        assert!(grpo.compute_loss(&[0.0], &[0.0], &[bad], &[1.0]).is_err());
        assert!(grpo.compute_loss(&[0.0], &[0.0], &[0.0], &[bad]).is_err());
    }

    // Overflowing reward sum and overflowing exp(lp - old_lp) fail closed (no NaN/Inf)
    assert!(grpo.group_advantages(&[f64::MAX, f64::MAX * 0.5]).is_err());
    assert!(grpo
        .compute_loss(&[1000.0], &[0.0], &[0.0], &[1.0])
        .is_err());
}

#[test]
fn dr_grpo_and_rloo_advantages_and_presets() {
    assert_eq!(GrpoConfig::vanilla().variant, GrpoVariant::Vanilla);
    assert_eq!(GrpoConfig::dapo().clip_bounds(), (0.8, 1.28));
    assert_eq!(GrpoConfig::cispo().variant, GrpoVariant::Cispo);
    assert_eq!(GrpoConfig::gspo().variant, GrpoVariant::Gspo);

    let dr = GrpoLoss::new(GrpoConfig::dr_grpo(Some(10))).expect("dr");
    assert_eq!(dr.config().kl_coeff, 0.0);
    assert_eq!(
        dr.group_advantages(&[0.0, 4.0]).expect("adv"),
        vec![-2.0, 2.0]
    );
    assert!(dr.group_advantages(&[1.5e308, -1.5e308, -1.5e308]).is_err());

    let rloo = GrpoLoss::new(GrpoConfig::rloo()).expect("rloo");
    assert!(rloo.group_advantages(&[1.0]).is_err());
    assert!(rloo.group_advantages(&[1e308, -1e308]).is_err());
    let adv = rloo.group_advantages(&[1.0, 0.0, 0.5, 2.5]).expect("adv");
    assert!(adv.iter().sum::<f64>().abs() < 1e-12);
    assert!((adv[0] - 0.0).abs() < 1e-12);
    assert!((adv[3] - 2.0).abs() < 1e-12);
}
