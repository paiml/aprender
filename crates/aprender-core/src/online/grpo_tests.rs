//! Unit tests for GRPO and reasoning RLVR objectives.

use super::{GroupRollout, GrpoConfig, GrpoLoss, GrpoVariant};
use crate::online::rlvr::{MathReward, VerifiableReward};

const FD_EPS: f64 = 1e-6;
const GRAD_TOL: f64 = 1e-5;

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

fn sample_rollouts() -> Vec<GroupRollout> {
    vec![
        GroupRollout {
            log_probs: vec![-1.1, -0.85, -1.4],
            old_log_probs: vec![-1.0, -0.9, -1.3],
            ref_log_probs: Some(vec![-1.2, -1.0, -1.2]),
            reward: 1.0,
        },
        GroupRollout {
            log_probs: vec![-0.9, -1.25],
            old_log_probs: vec![-1.0, -1.1],
            ref_log_probs: Some(vec![-1.1, -1.1]),
            reward: 0.0,
        },
        GroupRollout {
            log_probs: vec![-0.5, -1.0, -0.7, -1.2],
            old_log_probs: vec![-0.6, -1.05, -0.75, -1.15],
            ref_log_probs: Some(vec![-0.8, -1.0, -0.8, -1.0]),
            reward: 0.5,
        },
    ]
}

fn assert_finite_diff_matches(grpo: &GrpoLoss, rollouts: &[GroupRollout], label: &str) {
    let out = grpo.compute_group_step(rollouts).expect("step");
    assert!(!out.skipped_zero_variance);
    assert_eq!(out.token_grads.len(), rollouts.len());

    for (i, rollout) in rollouts.iter().enumerate() {
        for t in 0..rollout.log_probs.len() {
            let mut plus = rollouts.to_vec();
            let mut minus = rollouts.to_vec();
            plus[i].log_probs[t] += FD_EPS;
            minus[i].log_probs[t] -= FD_EPS;

            let l_plus = grpo.compute_group_step(&plus).expect("plus").loss;
            let l_minus = grpo.compute_group_step(&minus).expect("minus").loss;
            let numeric = (l_plus - l_minus) / (2.0 * FD_EPS);
            let analytic = out.token_grads[i][t];
            assert!(
                (analytic - numeric).abs() < GRAD_TOL,
                "{label} grad mismatch at rollout={i} tok={t}: analytic={analytic} numeric={numeric}"
            );
        }
    }
}

#[test]
fn schulman_k3_kl_invariants_non_negative_stationary_and_restoring_grad() {
    let grpo = GrpoLoss::new(GrpoConfig {
        kl_coeff: 0.5,
        ..GrpoConfig::vanilla()
    })
    .expect("cfg");

    // Equal rewards => advantages == 0.0 => loss and token_grads come purely from Schulman k3 KL.
    let at_ref = vec![GroupRollout {
        log_probs: vec![-1.5, -2.0],
        old_log_probs: vec![-1.5, -2.0],
        ref_log_probs: Some(vec![-1.5, -2.0]),
        reward: 1.0,
    }];
    let out_eq = grpo.compute_group_step(&at_ref).expect("stationary");
    assert_eq!(out_eq.loss, 0.0);
    assert_eq!(out_eq.token_grads[0], vec![0.0, 0.0]);

    // log_pi < ref_lp (delta = +0.5 > 0): D_k3 > 0 and grad < 0 (restoring force increases log_pi).
    let below_ref = vec![GroupRollout {
        log_probs: vec![-2.0],
        old_log_probs: vec![-2.0],
        ref_log_probs: Some(vec![-1.5]),
        reward: 1.0,
    }];
    let out_below = grpo.compute_group_step(&below_ref).expect("below");
    let expected_kl = 0.5 * (0.5_f64.exp() - 0.5 - 1.0);
    let expected_grad = 0.5 * (1.0 - 0.5_f64.exp());
    assert!(out_below.loss > 0.0 && (out_below.loss - expected_kl).abs() < 1e-12);
    assert!(out_below.token_grads[0][0] < 0.0);
    assert!((out_below.token_grads[0][0] - expected_grad).abs() < 1e-12);

    // log_pi > ref_lp (delta = -0.5 < 0): D_k3 > 0 and grad > 0 (restoring force decreases log_pi).
    let above_ref = vec![GroupRollout {
        log_probs: vec![-1.0],
        old_log_probs: vec![-1.0],
        ref_log_probs: Some(vec![-1.5]),
        reward: 1.0,
    }];
    let out_above = grpo.compute_group_step(&above_ref).expect("above");
    assert!(out_above.loss > 0.0);
    assert!(out_above.token_grads[0][0] > 0.0);
    assert_ne!(out_below.token_grads[0][0], out_above.token_grads[0][0]);

    // Overflowing delta = ref - log_pi = 800.0 fails closed.
    let overflow_kl = vec![GroupRollout {
        log_probs: vec![-800.0],
        old_log_probs: vec![-800.0],
        ref_log_probs: Some(vec![0.0]),
        reward: 1.0,
    }];
    assert!(grpo.compute_group_step(&overflow_kl).is_err());
}

#[test]
fn vanilla_and_dr_grpo_match_finite_differences_and_length_invariants() {
    let rollouts = sample_rollouts();
    for (label, cfg) in [
        ("Vanilla (k3 KL)", GrpoConfig::vanilla()),
        ("DrGrpo (max_tokens=8)", GrpoConfig::dr_grpo(Some(8))),
        ("DrGrpo (unnormalized)", GrpoConfig::dr_grpo(None)),
    ] {
        let grpo = GrpoLoss::new(cfg).expect(label);
        assert_finite_diff_matches(&grpo, &rollouts, label);
    }

    // Dr. GRPO eliminates 1/|o_i| length bias across different sequence lengths.
    let dr = GrpoLoss::new(GrpoConfig::dr_grpo(Some(10))).expect("dr");
    let uneven = vec![
        GroupRollout {
            log_probs: vec![-1.0; 2],
            old_log_probs: vec![-1.0; 2],
            ref_log_probs: None,
            reward: 4.0,
        },
        GroupRollout {
            log_probs: vec![-1.0; 6],
            old_log_probs: vec![-1.0; 6],
            ref_log_probs: None,
            reward: 0.0,
        },
    ];
    let out = dr.compute_group_step(&uneven).expect("step");
    assert!((out.token_grads[0][0].abs() - out.token_grads[1][0].abs()).abs() < 1e-12);

    // Integrates with rlvr::RewardResult and fails closed on invalid rollouts.
    let prompt = "What is 6 * 7? expected: 42";
    let r_ok = MathReward.verify(prompt, "The answer is 42");
    let r_bad = MathReward.verify(prompt, "The answer is 41");
    let rlvr_rollouts = vec![
        GroupRollout::from_reward_result(vec![-0.5, -0.6], vec![-0.5, -0.6], None, &r_ok),
        GroupRollout::from_reward_result(vec![-0.7, -0.8], vec![-0.7, -0.8], None, &r_bad),
    ];
    let dr_out = dr.compute_group_step(&rlvr_rollouts).expect("rlvr");
    assert_eq!(dr_out.active_rollouts, 2);
    assert!(dr_out.token_grads[0][0] < 0.0 && dr_out.token_grads[1][0] > 0.0);

    let vanilla_kl = GrpoLoss::new(GrpoConfig::vanilla()).expect("kl");
    assert!(vanilla_kl.compute_group_step(&rlvr_rollouts).is_err());
    assert!(dr.compute_group_step(&[]).is_err());
}
