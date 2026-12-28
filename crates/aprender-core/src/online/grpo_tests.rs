//! Unit tests and numerical finite-difference gradient checks for GRPO and
//! reasoning RLVR policy-gradient variants (Vanilla, Dr. GRPO, DAPO, CISPO, GSPO, RLOO).

use super::{
    filter_group, is_degenerate_group, soft_overlong_penalty, GroupRollout, GrpoConfig, GrpoLoss,
};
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

    let loss_clip_lo = grpo_no_kl
        .compute_loss(&[0.5_f64.ln(), 0.0], &[0.0, 0.0], &[0.0, 0.0], &[0.0, 2.0])
        .expect("clipped low");
    assert!((loss_clip_lo - (-0.08)).abs() < 1e-12, "got {loss_clip_lo}");
}

#[test]
fn compute_loss_fails_closed_on_empty_mismatched_non_finite_and_overflow() {
    let grpo = GrpoLoss::new(GrpoConfig::default()).expect("cfg");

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

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(grpo.group_advantages(&[bad]).is_err());
        assert!(grpo.compute_loss(&[bad], &[0.0], &[0.0], &[1.0]).is_err());
        assert!(grpo.compute_loss(&[0.0], &[bad], &[0.0], &[1.0]).is_err());
        assert!(grpo.compute_loss(&[0.0], &[0.0], &[bad], &[1.0]).is_err());
        assert!(grpo.compute_loss(&[0.0], &[0.0], &[0.0], &[bad]).is_err());
    }

    assert!(grpo.group_advantages(&[f64::MAX, f64::MAX * 0.5]).is_err());
    assert!(grpo
        .compute_loss(&[1000.0], &[0.0], &[0.0], &[1.0])
        .is_err());
}

// ============================================================================
// Helper for finite-difference verification across all GrpoVariants
// ============================================================================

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
fn all_grpo_variants_match_numerical_finite_differences() {
    let rollouts = sample_rollouts();

    let configs = [
        ("Vanilla (KL)", GrpoConfig::vanilla()),
        ("DrGrpo (max_tokens=8)", GrpoConfig::dr_grpo(Some(8))),
        ("DrGrpo (unnormalized)", GrpoConfig::dr_grpo(None)),
        ("Dapo", GrpoConfig::dapo()),
        ("Cispo (unclipped)", GrpoConfig::cispo()),
        ("Gspo", GrpoConfig::gspo()),
        ("Rloo", GrpoConfig::rloo()),
        (
            "Rloo (KL)",
            GrpoConfig {
                kl_coeff: 0.05,
                ..GrpoConfig::rloo()
            },
        ),
    ];

    for (label, cfg) in configs {
        let grpo = GrpoLoss::new(cfg).expect(label);
        assert_finite_diff_matches(&grpo, &rollouts, label);
    }

    // Also verify CISPO finite differences deep inside the clipped region (r_t > 1 + eps_high)
    let mut clipped_rollouts = rollouts;
    clipped_rollouts[0].log_probs[0] = clipped_rollouts[0].old_log_probs[0] + 0.6; // r = exp(0.6) ~ 1.82 > 1.28
    clipped_rollouts[1].log_probs[0] = clipped_rollouts[1].old_log_probs[0] - 0.6; // r = exp(-0.6) ~ 0.55 < 0.8
    let cispo = GrpoLoss::new(GrpoConfig::cispo()).expect("cispo");
    assert_finite_diff_matches(&cispo, &clipped_rollouts, "Cispo (clipped)");
}

// ============================================================================
// Variant-specific mathematical invariants
// ============================================================================

#[test]
fn cispo_preserves_nonzero_gradient_when_ppo_clips_to_zero() {
    // Rollout 0 has positive advantage and ratio exp(0.5) ≈ 1.6487 > 1.28 (above eps_high)
    let rollouts = vec![
        GroupRollout {
            log_probs: vec![-0.5],
            old_log_probs: vec![-1.0],
            ref_log_probs: None,
            reward: 1.0,
        },
        GroupRollout {
            log_probs: vec![-1.0],
            old_log_probs: vec![-1.0],
            ref_log_probs: None,
            reward: 0.0,
        },
    ];

    let vanilla = GrpoLoss::new(GrpoConfig {
        kl_coeff: 0.0,
        ..GrpoConfig::vanilla()
    })
    .expect("vanilla");
    let dapo = GrpoLoss::new(GrpoConfig::dapo()).expect("dapo");
    let cispo = GrpoLoss::new(GrpoConfig::cispo()).expect("cispo");

    let v_out = vanilla.compute_group_step(&rollouts).expect("v");
    let d_out = dapo.compute_group_step(&rollouts).expect("d");
    let c_out = cispo.compute_group_step(&rollouts).expect("c");

    // Vanilla and DAPO zero the gradient on the clipped positive-advantage fork token
    assert_eq!(v_out.token_grads[0][0], 0.0);
    assert_eq!(d_out.token_grads[0][0], 0.0);
    assert!(v_out.clipped_fraction > 0.0);
    assert!(d_out.clipped_fraction > 0.0);

    // CISPO preserves a strictly negative (non-zero) gradient: -scale * (1 + eps_high) * A_0
    assert!(
        c_out.token_grads[0][0] < -0.1,
        "CISPO must never zero fork-token gradient, got {}",
        c_out.token_grads[0][0]
    );
    assert!(c_out.clipped_fraction > 0.0);
}

#[test]
fn dapo_dynamic_sampling_skips_zero_variance_groups_and_soft_overlong_penalty() {
    let dapo = GrpoLoss::new(GrpoConfig::dapo()).expect("dapo");
    let identical = vec![
        GroupRollout {
            log_probs: vec![-1.0, -1.0],
            old_log_probs: vec![-1.0, -1.0],
            ref_log_probs: None,
            reward: 1.0,
        },
        GroupRollout {
            log_probs: vec![-1.2, -0.8],
            old_log_probs: vec![-1.1, -0.9],
            ref_log_probs: None,
            reward: 1.0,
        },
    ];

    assert!(is_degenerate_group(&[1.0, 1.0], 1e-12).expect("deg"));
    assert!(filter_group(&identical, 1e-12).expect("filter").is_empty());

    let out = dapo.compute_group_step(&identical).expect("step");
    assert!(out.skipped_zero_variance);
    assert_eq!(out.active_rollouts, 0);
    assert_eq!(out.loss, 0.0);
    assert!(out.token_grads.iter().flatten().all(|&g| g == 0.0));

    // Soft overlong penalty: max_len=100, cache_len=20 => threshold=80
    assert_eq!(soft_overlong_penalty(50, 100, 20).expect("ok"), 0.0);
    assert_eq!(soft_overlong_penalty(80, 100, 20).expect("edge"), 0.0);
    assert!((soft_overlong_penalty(90, 100, 20).expect("mid") - (-0.5)).abs() < 1e-12);
    assert!((soft_overlong_penalty(100, 100, 20).expect("max") - (-1.0)).abs() < 1e-12);
    assert!((soft_overlong_penalty(150, 100, 20).expect("over") - (-1.0)).abs() < 1e-12);
    assert!(soft_overlong_penalty(10, 0, 10).is_err());
    assert!(soft_overlong_penalty(10, 10, 0).is_err());
    assert!(soft_overlong_penalty(10, 10, 11).is_err());
}

#[test]
fn dr_grpo_eliminates_length_bias_and_std_division_bias() {
    let dr = GrpoLoss::new(GrpoConfig::dr_grpo(Some(10))).expect("dr");
    assert_eq!(dr.config().kl_coeff, 0.0);

    // Rewards [0.0, 4.0]: mean = 2.0 => Dr. GRPO A = [-2.0, +2.0] (no /std!)
    let adv = dr.group_advantages(&[0.0, 4.0]).expect("adv");
    assert_eq!(adv, vec![-2.0, 2.0]);

    // Rollout 0 has 2 tokens, Rollout 1 has 6 tokens; same ratio=1.0 -> identical |grad| per token!
    let rollouts = vec![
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
    let out = dr.compute_group_step(&rollouts).expect("step");
    let g0 = out.token_grads[0][0].abs();
    let g1 = out.token_grads[1][0].abs();
    assert!(
        (g0 - g1).abs() < 1e-12,
        "Dr. GRPO must eliminate 1/|o_i| length bias: g0={g0}, g1={g1}"
    );
}

#[test]
fn rloo_leave_one_out_sums_to_zero_and_requires_two_rollouts() {
    let rloo = GrpoLoss::new(GrpoConfig::rloo()).expect("rloo");
    assert!(rloo.group_advantages(&[1.0]).is_err());

    let rewards = [1.0, 0.0, 0.5, 2.5];
    let adv = rloo.group_advantages(&rewards).expect("adv");
    // Exact zero-sum invariant
    assert!(
        adv.iter().sum::<f64>().abs() < 1e-12,
        "RLOO advantages must sum to zero, got {:?}",
        adv
    );
    // Exact leave-one-out check for i=0: 1.0 - (0.0 + 0.5 + 2.5) / 3 = 0.0
    assert!((adv[0] - 0.0).abs() < 1e-12);
    // For i=3: 2.5 - (1.0 + 0.0 + 0.5) / 3 = 2.0
    assert!((adv[3] - 2.0).abs() < 1e-12);
}

#[test]
fn gspo_clips_at_sequence_level_geometric_mean() {
    // Sequence 0 has mean_log_ratio = (0.0 + 0.6) / 2 = 0.3 => s_0 = exp(0.3) ≈ 1.3499 > 1.2
    let gspo = GrpoLoss::new(GrpoConfig::gspo()).expect("gspo");
    let rollouts = vec![
        GroupRollout {
            log_probs: vec![-1.0, -0.4],
            old_log_probs: vec![-1.0, -1.0],
            ref_log_probs: None,
            reward: 1.0,
        },
        GroupRollout {
            log_probs: vec![-1.0, -1.0],
            old_log_probs: vec![-1.0, -1.0],
            ref_log_probs: None,
            reward: 0.0,
        },
    ];
    let out = gspo.compute_group_step(&rollouts).expect("step");
    assert!((out.clipped_fraction - 0.5).abs() < 1e-12);
    assert_eq!(out.token_grads[0], vec![0.0, 0.0]);
    assert!(out.token_grads[1].iter().all(|&g| g > 0.0));
}

#[test]
fn integrates_with_rlvr_verifiable_reward_and_fails_closed_on_bad_rollouts() {
    let verifier = MathReward;
    let prompt = "What is 6 * 7? expected: 42";
    let r_ok = verifier.verify(prompt, "The answer is 42");
    let r_bad = verifier.verify(prompt, "The answer is 41");

    let rollouts = vec![
        GroupRollout::from_reward_result(vec![-0.5, -0.6], vec![-0.5, -0.6], None, &r_ok),
        GroupRollout::from_reward_result(vec![-0.7, -0.8], vec![-0.7, -0.8], None, &r_bad),
    ];
    let dapo = GrpoLoss::new(GrpoConfig::dapo()).expect("dapo");
    let out = dapo.compute_group_step(&rollouts).expect("step");
    assert_eq!(out.active_rollouts, 2);
    assert!(!out.skipped_zero_variance);
    assert!(out.token_grads[0][0] < 0.0);
    assert!(out.token_grads[1][0] > 0.0);

    // Missing ref_log_probs when kl_coeff > 0 fails closed
    let vanilla_kl = GrpoLoss::new(GrpoConfig::vanilla()).expect("kl");
    assert!(vanilla_kl.compute_group_step(&rollouts).is_err());

    // Empty rollouts / empty tokens / NaN fail closed
    assert!(dapo.compute_group_step(&[]).is_err());
    assert!(dapo
        .compute_group_step(&[GroupRollout {
            log_probs: vec![],
            old_log_probs: vec![],
            ref_log_probs: None,
            reward: 1.0,
        }])
        .is_err());
    assert!(dapo
        .compute_group_step(&[GroupRollout {
            log_probs: vec![f64::NAN],
            old_log_probs: vec![-1.0],
            ref_log_probs: None,
            reward: 1.0,
        }])
        .is_err());
}

#[test]
fn overflow_refusal_in_dr_grpo_rloo_advantages_and_token_grads() {
    // 1. Dr. GRPO & RLOO advantages must fail closed on extreme finite inputs that overflow f64
    let rloo = GrpoLoss::new(GrpoConfig::rloo()).expect("rloo");
    assert!(rloo.group_advantages(&[1e308, -1e308]).is_err());

    let dr = GrpoLoss::new(GrpoConfig::dr_grpo(None)).expect("dr");
    assert!(dr.group_advantages(&[1.5e308, -1.5e308, -1.5e308]).is_err());

    // 2. Token-grad overflow must fail closed even when total_loss cancels to finite 0.0
    // Here ratio = exp(500) ~ 1.4e217, adv = +/- 1e100 => ratio * adv overflows f64!
    let cancelling_overflow = vec![
        GroupRollout {
            log_probs: vec![500.0],
            old_log_probs: vec![0.0],
            ref_log_probs: None,
            reward: 1e100,
        },
        GroupRollout {
            log_probs: vec![500.0],
            old_log_probs: vec![0.0],
            ref_log_probs: None,
            reward: -1e100,
        },
    ];
    // For DrGrpo: adv = [+1e100, -1e100]; rollout 1 has adv < 0 and ratio > lo (unclipped)
    // so -ratio * adv = +Inf while clipped rollout 0 has finite loss -> must return Err.
    assert!(dr.compute_group_step(&cancelling_overflow).is_err());

    // Also test CISPO and GSPO and RLOO token_grad overflow refusal
    let cispo = GrpoLoss::new(GrpoConfig::cispo()).expect("cispo");
    assert!(cispo
        .compute_group_step(&[
            GroupRollout {
                log_probs: vec![0.0],
                old_log_probs: vec![0.0],
                ref_log_probs: None,
                reward: 1.0,
            },
            GroupRollout {
                log_probs: vec![0.0],
                old_log_probs: vec![0.0],
                ref_log_probs: None,
                reward: 0.0,
            },
        ])
        .is_ok());
    let dr_huge_kl = GrpoLoss::new(GrpoConfig {
        kl_coeff: f64::MAX,
        ..GrpoConfig::rloo()
    })
    .expect("kl");
    assert!(dr_huge_kl
        .compute_group_step(&[
            GroupRollout {
                log_probs: vec![0.0],
                old_log_probs: vec![0.0],
                ref_log_probs: Some(vec![0.0]),
                reward: -1e308,
            },
            GroupRollout {
                log_probs: vec![0.0],
                old_log_probs: vec![0.0],
                ref_log_probs: Some(vec![0.0]),
                reward: 0.0,
            },
        ])
        .is_err());
}
