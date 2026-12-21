use super::*;

fn balanced_flags() -> [bool; ROUNDS] {
    [
        true, false, false, true, true, false, false, true, true, false, false, true,
    ]
}

fn good_timing() -> TimingSamples {
    TimingSamples {
        candidate_us: [500.0; ROUNDS],
        baseline_us: [1000.0; ROUNDS],
        cand_first: balanced_flags(),
        anchor_us: 1000.0,
    }
}

#[test]
fn timing_noise_classification_and_bandit_reward_cover_every_variant() {
    for attr in [
        TimingNoise::ImplausibleSpeedup,
        TimingNoise::Invalid(Side::Cand),
        TimingNoise::TailUnstable(Side::Cand),
        TimingNoise::OrderEffect(Side::Cand),
    ] {
        assert!(attr.is_candidate_attributable());
        assert_eq!(TimingVerdict::Inconclusive(attr).bandit_reward(), Some(0.0));
    }
    for host in [
        TimingNoise::Invalid(Side::Base),
        TimingNoise::TailUnstable(Side::Base),
        TimingNoise::OrderEffect(Side::Base),
        TimingNoise::BaselineDrift,
    ] {
        assert!(!host.is_candidate_attributable());
        assert_eq!(TimingVerdict::Inconclusive(host).bandit_reward(), None);
    }
    assert_eq!(TimingVerdict::NoSpeedup.bandit_reward(), Some(0.0));
    assert_eq!(
        TimingVerdict::Verified {
            reward: 0.25,
            speedup: 2.0
        }
        .bandit_reward(),
        Some(0.25)
    );
}

fn fill_by_flag(flags: &[bool; ROUNDS], g0: [f64; 6], g1: [f64; 6]) -> [f64; ROUNDS] {
    let (mut out, mut i0, mut i1) = ([0.0; ROUNDS], 0usize, 0usize);
    for (i, &fl) in flags.iter().enumerate() {
        out[i] = if fl {
            i1 += 1;
            g1[i1 - 1]
        } else {
            i0 += 1;
            g0[i0 - 1]
        };
    }
    out
}

#[test]
fn score_timing_pins_all_gates_boundaries_and_reward_formula() {
    // Exact rewards: 2.0x -> (2-1)/(2+2)=0.25; 4.0x -> (4-1)/(4+2)=0.50.
    assert_eq!(
        score_timing(&good_timing()),
        TimingVerdict::Verified {
            reward: 0.25,
            speedup: 2.0
        }
    );
    let mut t4 = good_timing();
    t4.candidate_us = [250.0; ROUNDS];
    assert_eq!(
        score_timing(&t4),
        TimingVerdict::Verified {
            reward: 0.5,
            speedup: 4.0
        }
    );

    // Anchor invalid (< 100, NaN, +INF).
    for bad_a in [99.9, f64::NAN, f64::INFINITY] {
        let mut t = good_timing();
        t.anchor_us = bad_a;
        assert_eq!(
            score_timing(&t),
            TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Base))
        );
    }
    // Baseline invalid sample (< 100, NaN, +INF).
    for bad_b in [99.9, f64::NAN, f64::INFINITY] {
        let mut t = good_timing();
        t.baseline_us[0] = bad_b;
        assert_eq!(
            score_timing(&t),
            TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Base))
        );
    }
    // Exact MIN_SAMPLE_US = 100.0 boundary passes for BOTH candidate and anchor+baseline.
    let mut t_min = good_timing();
    t_min.anchor_us = 200.0;
    t_min.baseline_us = [200.0; ROUNDS];
    t_min.candidate_us = [100.0; ROUNDS];
    assert_eq!(
        score_timing(&t_min),
        TimingVerdict::Verified {
            reward: 0.25,
            speedup: 2.0
        }
    );
    let mut t_anc100 = good_timing();
    t_anc100.anchor_us = 100.0;
    t_anc100.baseline_us = [100.0; ROUNDS];
    t_anc100.candidate_us = [100.0; ROUNDS];
    assert_eq!(score_timing(&t_anc100), TimingVerdict::NoSpeedup);

    // Sub-floor candidate: exact 50x (> vs >=), mb.min(a), non-uniform cs[5]/cs[6], NaN/+INF, <=0.
    let mut t_sub50 = good_timing();
    t_sub50.candidate_us = [20.0; ROUNDS]; // 1000/20 == 50.0 -> Invalid(Cand), kills > -> >=
    assert_eq!(
        score_timing(&t_sub50),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
    );
    let mut t_cs5 = good_timing();
    t_cs5.candidate_us = [
        19.0, 19.0, 19.0, 19.0, 19.0, 19.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0,
    ]; // median 509.5 -> Invalid(Cand); mutant cs[5]=19 -> ImplausibleSpeedup
    assert_eq!(
        score_timing(&t_cs5),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
    );
    let mut t_cs6 = good_timing();
    t_cs6.candidate_us = [
        10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 28.0, 28.0, 28.0, 28.0, 28.0, 28.0,
    ]; // median 19.0 -> 52.6x ImplausibleSpeedup; mutant cs[6]=28 -> 35.7x Invalid(Cand)
    assert_eq!(
        score_timing(&t_cs6),
        TimingVerdict::Inconclusive(TimingNoise::ImplausibleSpeedup)
    );
    for bad_c in [f64::INFINITY, f64::NAN] {
        let mut t_nf = good_timing();
        t_nf.candidate_us = [10.0; ROUNDS];
        t_nf.candidate_us[11] = bad_c; // kills dropping v.is_finite()
        assert_eq!(
            score_timing(&t_nf),
            TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
        );
    }
    let mut t_min_a = good_timing();
    t_min_a.anchor_us = 1000.0;
    t_min_a.baseline_us = [1100.0; ROUNDS];
    t_min_a.candidate_us = [21.0; ROUNDS];
    assert_eq!(
        score_timing(&t_min_a),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
    );
    let mut t = good_timing();
    t.candidate_us = [50.0; ROUNDS]; // 20x <= 50x
    assert_eq!(
        score_timing(&t),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
    );
    t.candidate_us = [10.0; ROUNDS]; // 100x > 50x
    assert_eq!(
        score_timing(&t),
        TimingVerdict::Inconclusive(TimingNoise::ImplausibleSpeedup)
    );
    t.candidate_us = [0.0; ROUNDS];
    assert_eq!(
        score_timing(&t),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
    );

    // Tail unstable boundaries: exact 2.0x passes (> vs >=), >2.0x rejects Base & Cand, low-outliers kill xs[0]->xs[1] on BOTH sides.
    let mut t_b2x = good_timing();
    t_b2x.baseline_us[0] = 2000.0;
    assert!(matches!(
        score_timing(&t_b2x),
        TimingVerdict::Verified { .. }
    ));
    let mut t_c2x = good_timing();
    t_c2x.candidate_us[0] = 1000.0;
    assert!(matches!(
        score_timing(&t_c2x),
        TimingVerdict::Verified { .. }
    ));
    let mut t_low_b = good_timing();
    t_low_b.baseline_us[0] = 480.0; // 1000/480 > 2.0; kills xs[0]->xs[1] on baseline
    assert_eq!(
        score_timing(&t_low_b),
        TimingVerdict::Inconclusive(TimingNoise::TailUnstable(Side::Base))
    );
    let mut t_low_c = good_timing();
    t_low_c.candidate_us[0] = 240.0; // 500/240 > 2.0; kills xs[0]->xs[1] on candidate
    assert_eq!(
        score_timing(&t_low_c),
        TimingVerdict::Inconclusive(TimingNoise::TailUnstable(Side::Cand))
    );
    let mut t = good_timing();
    t.baseline_us[0] = 2001.0;
    assert_eq!(
        score_timing(&t),
        TimingVerdict::Inconclusive(TimingNoise::TailUnstable(Side::Base))
    );
    let mut t = good_timing();
    t.candidate_us[0] = 1001.0;
    assert_eq!(
        score_timing(&t),
        TimingVerdict::Inconclusive(TimingNoise::TailUnstable(Side::Cand))
    );

    // Baseline drift: exact 10% passes (> vs >=), >10% rejects both directions; non-uniform baseline pins stats12 xs[5]/xs[6].
    let mut t_d10 = good_timing();
    t_d10.anchor_us = 1000.0;
    t_d10.baseline_us = [1100.0; ROUNDS];
    assert!(matches!(
        score_timing(&t_d10),
        TimingVerdict::Verified { .. }
    ));
    let mut t_bmed_ok = good_timing();
    t_bmed_ok.anchor_us = 1000.0;
    let b_ok = [1050.0, 1050.0, 1090.0, 1110.0, 1150.0, 1150.0];
    t_bmed_ok.baseline_us = fill_by_flag(&t_bmed_ok.cand_first, b_ok, b_ok);
    assert!(matches!(
        score_timing(&t_bmed_ok),
        TimingVerdict::Verified { .. }
    ));
    let mut t_bmed_hi = t_bmed_ok;
    let b_hi = [1050.0, 1050.0, 1100.0, 1102.0, 1150.0, 1150.0];
    t_bmed_hi.baseline_us = fill_by_flag(&t_bmed_hi.cand_first, b_hi, b_hi);
    assert_eq!(
        score_timing(&t_bmed_hi),
        TimingVerdict::Inconclusive(TimingNoise::BaselineDrift)
    );
    let mut t = good_timing();
    t.anchor_us = 900.0;
    assert_eq!(
        score_timing(&t),
        TimingVerdict::Inconclusive(TimingNoise::BaselineDrift)
    );
    let mut t = good_timing();
    t.anchor_us = 1120.0;
    assert_eq!(
        score_timing(&t),
        TimingVerdict::Inconclusive(TimingNoise::BaselineDrift)
    );
}

#[test]
fn score_timing_pins_order_drift_paired_gate_and_speedup_caps() {
    // Slowing in-round baseline by 8% (within 10% anchor) CANNOT create phantom speedup (`min(b_i, anchor)`).
    let mut t = good_timing();
    t.anchor_us = 1000.0;
    t.baseline_us = [1080.0; ROUNDS];
    t.candidate_us = [1000.0; ROUNDS];
    assert_eq!(score_timing(&t), TimingVerdict::NoSpeedup);

    // Order effect: unbalanced flags + exact 3.0% passes (> vs >=) + 3.05% kills m0.min(m1)->m0.max(m1) + non-uniform pins [2]+[3].
    for unbal in [[true; ROUNDS], [false; ROUNDS]] {
        let mut t = good_timing();
        t.cand_first = unbal;
        assert_eq!(
            score_timing(&t),
            TimingVerdict::Inconclusive(TimingNoise::OrderEffect(Side::Base))
        );
    }
    let mut t_ok = good_timing();
    t_ok.baseline_us = fill_by_flag(&t_ok.cand_first, [1000.0; 6], [1030.0; 6]);
    assert!(matches!(
        score_timing(&t_ok),
        TimingVerdict::Verified { .. }
    ));

    let mut t_ob = good_timing();
    let g_false = [990.0, 990.0, 1000.0, 1000.0, 1030.0, 1030.0];
    let g_true = [1010.0, 1010.0, 1030.5, 1030.5, 1040.0, 1040.0];
    t_ob.baseline_us = fill_by_flag(&t_ob.cand_first, g_false, g_true);
    assert_eq!(
        score_timing(&t_ob),
        TimingVerdict::Inconclusive(TimingNoise::OrderEffect(Side::Base))
    );
    let mut t_oc = good_timing();
    t_oc.candidate_us = fill_by_flag(&t_oc.cand_first, [500.0; 6], [516.0; 6]);
    assert_eq!(
        score_timing(&t_oc),
        TimingVerdict::Inconclusive(TimingNoise::OrderEffect(Side::Cand))
    );

    // Paired 11/12 gate (`r[1] >= 1.05`): exact 1.05 passes, 1.045 rejects (kills 1.05->1.04 and < vs <=), 1 slow passes / 2 slow rejects.
    let mut t_105 = good_timing();
    t_105.anchor_us = 1050.0;
    t_105.baseline_us = [1050.0; ROUNDS];
    t_105.candidate_us = [1000.0; ROUNDS];
    assert!(matches!(
        score_timing(&t_105),
        TimingVerdict::Verified { speedup, .. } if (speedup - 1.05).abs() < 1e-12
    ));
    let mut t_1045 = good_timing();
    t_1045.anchor_us = 1045.0;
    t_1045.baseline_us = [1045.0; ROUNDS];
    t_1045.candidate_us = [1000.0; ROUNDS];
    assert_eq!(score_timing(&t_1045), TimingVerdict::NoSpeedup);
    let mut t_one = good_timing();
    t_one.candidate_us[0] = 962.0;
    assert!(matches!(
        score_timing(&t_one),
        TimingVerdict::Verified { .. }
    ));
    let mut t_two = t_one;
    t_two.candidate_us[1] = 962.0;
    assert_eq!(score_timing(&t_two), TimingVerdict::NoSpeedup);

    // Non-uniform candidate pins exact r[5]/r[6] median speedup & reward.
    let mut t_nu = good_timing();
    let c_grp = [400.0, 420.0, 480.0, 520.0, 580.0, 600.0];
    t_nu.candidate_us = fill_by_flag(&t_nu.cand_first, c_grp, c_grp);
    let exp_sp = 0.5 * (1000.0 / 520.0 + 1000.0 / 480.0);
    match score_timing(&t_nu) {
        TimingVerdict::Verified { speedup, .. } => assert!((speedup - exp_sp).abs() < 1e-12),
        other => panic!("expected Verified, got {other:?}"),
    }

    // Implausible speedup > 50x: exact 50.0x passes (> vs >=), 51.0x rejects (kills 50->55), r[11]=51x rejects.
    let mut t_50 = good_timing();
    t_50.anchor_us = 5000.0;
    t_50.baseline_us = [5000.0; ROUNDS];
    t_50.candidate_us = [100.0; ROUNDS];
    assert!(matches!(
        score_timing(&t_50),
        TimingVerdict::Verified { speedup, .. } if (speedup - 50.0).abs() < 1e-12
    ));
    let mut t_hi = good_timing();
    t_hi.anchor_us = 5100.0;
    t_hi.baseline_us = [5100.0; ROUNDS];
    t_hi.candidate_us = [100.0; ROUNDS]; // 51x > 50x
    assert_eq!(
        score_timing(&t_hi),
        TimingVerdict::Inconclusive(TimingNoise::ImplausibleSpeedup)
    );
    let mut t_r11 = good_timing();
    t_r11.anchor_us = 5100.0;
    t_r11.baseline_us = [5100.0; ROUNDS];
    t_r11.candidate_us = [150.0; ROUNDS]; // median 34x <= 50x
    t_r11.candidate_us[0] = 100.0; // r[11] = 51x > 50x
    assert_eq!(
        score_timing(&t_r11),
        TimingVerdict::Inconclusive(TimingNoise::ImplausibleSpeedup)
    );
}
