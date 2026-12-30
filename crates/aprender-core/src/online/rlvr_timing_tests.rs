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

    // Anchor invalid (< 100, tight 99.99995, NaN, +INF).
    for bad_a in [99.99995, 99.9, f64::NAN, f64::INFINITY] {
        let mut t = good_timing();
        t.anchor_us = bad_a;
        assert_eq!(
            score_timing(&t),
            TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Base))
        );
    }
    // Baseline invalid sample (< 100, tight 99.99995, NaN, +INF).
    for bad_b in [99.99995, 99.9, f64::NAN, f64::INFINITY] {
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

    // Candidate +INF with all other samples >= 100 kills dropping v.is_finite() in stats12.
    let mut t_c_inf = good_timing();
    t_c_inf.candidate_us[11] = f64::INFINITY;
    assert_eq!(
        score_timing(&t_c_inf),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
    );

    // Sub-floor candidate: exact 50x (> vs >=), mb.min(a) both directions, unsorted cs.sort_by, non-uniform cs[5]/cs[6], NaN/+INF, <=0.
    let mut t_sub50 = good_timing();
    t_sub50.candidate_us = [20.0; ROUNDS]; // 1000/20 == 50.0 -> Invalid(Cand), kills > -> >=
    assert_eq!(
        score_timing(&t_sub50),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
    );
    let mut t_unsorted = good_timing();
    t_unsorted.candidate_us = [
        19.0, 19.0, 19.0, 19.0, 19.0, 1000.0, 1000.0, 19.0, 19.0, 19.0, 19.0, 19.0,
    ]; // sorted median 19 -> 52.6x ImplausibleSpeedup; unsorted (mutant) cs[5]=cs[6]=1000 -> Invalid(Cand)
    assert_eq!(
        score_timing(&t_unsorted),
        TimingVerdict::Inconclusive(TimingNoise::ImplausibleSpeedup)
    );
    let mut t_cs5 = good_timing();
    t_cs5.candidate_us = [
        19.0, 19.0, 19.0, 19.0, 19.0, 19.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0,
    ];
    assert_eq!(
        score_timing(&t_cs5),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
    );
    let mut t_cs5_all_sub = good_timing();
    t_cs5_all_sub.candidate_us = [
        10.0, 10.0, 10.0, 10.0, 10.0, 19.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0,
    ]; // median 29.5 -> 33.9x Invalid(Cand); mutant cs[5]=19 -> 52.6x ImplausibleSpeedup
    assert_eq!(
        score_timing(&t_cs5_all_sub),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
    );
    let mut t_cs4 = good_timing();
    t_cs4.candidate_us = [
        10.0, 10.0, 10.0, 10.0, 10.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0,
    ]; // orig median 25 -> 40x Invalid(Cand); mutant cs[5]->cs[4] median 17.5 -> 57.1x ImplausibleSpeedup
    assert_eq!(
        score_timing(&t_cs4),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
    );
    let mut t_cs7 = good_timing();
    t_cs7.candidate_us = [
        10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 30.0, 30.0, 30.0, 30.0, 30.0,
    ]; // orig median 15 -> 66.7x ImplausibleSpeedup; mutant cs[6]->cs[7] median 20 -> 50x Invalid(Cand)
    assert_eq!(
        score_timing(&t_cs7),
        TimingVerdict::Inconclusive(TimingNoise::ImplausibleSpeedup)
    );
    let mut t_cs6 = good_timing();
    t_cs6.candidate_us = [
        10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 28.0, 28.0, 28.0, 28.0, 28.0, 28.0,
    ];
    assert_eq!(
        score_timing(&t_cs6),
        TimingVerdict::Inconclusive(TimingNoise::ImplausibleSpeedup)
    );
    for bad_c in [f64::INFINITY, f64::NAN] {
        let mut t_nf = good_timing();
        t_nf.candidate_us = [10.0; ROUNDS];
        t_nf.candidate_us[11] = bad_c;
        assert_eq!(
            score_timing(&t_nf),
            TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
        );
    }
    // mb.min(a) kills -> mb (a < mb), -> a (mb < a), and -> 0.5*(mb+a) (cs=20.5 -> 48.8x vs 51.2x).
    let mut t_min_a = good_timing();
    t_min_a.anchor_us = 1000.0;
    t_min_a.baseline_us = [1100.0; ROUNDS];
    t_min_a.candidate_us = [21.0; ROUNDS];
    assert_eq!(
        score_timing(&t_min_a),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
    );
    let mut t_min_mb = good_timing();
    t_min_mb.anchor_us = 1100.0;
    t_min_mb.baseline_us = [1000.0; ROUNDS];
    t_min_mb.candidate_us = [20.5; ROUNDS];
    assert_eq!(
        score_timing(&t_min_mb),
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
    let mut t_neg = good_timing();
    t_neg.candidate_us = [10.0; ROUNDS];
    t_neg.candidate_us[0] = -10.0; // kills *v > 0.0 -> *v != 0.0
    assert_eq!(
        score_timing(&t_neg),
        TimingVerdict::Inconclusive(TimingNoise::Invalid(Side::Cand))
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
    t.baseline_us[0] = 2000.001; // tight > 2.0 (kills 2.0 -> 2.00001)
    assert_eq!(
        score_timing(&t),
        TimingVerdict::Inconclusive(TimingNoise::TailUnstable(Side::Base))
    );
    let mut t = good_timing();
    t.candidate_us[0] = 1000.001; // tight > 2.0 (kills 2.0 -> 2.00001)
    assert_eq!(
        score_timing(&t),
        TimingVerdict::Inconclusive(TimingNoise::TailUnstable(Side::Cand))
    );

    // Baseline drift: exact 10% passes (> vs >=), tight 10.0001% rejects (kills 0.10 -> 0.10001), 12 distinct values pin xs[5]/xs[6].
    let mut t_d10 = good_timing();
    t_d10.anchor_us = 1000.0;
    t_d10.baseline_us = [1100.0; ROUNDS];
    assert!(matches!(
        score_timing(&t_d10),
        TimingVerdict::Verified { .. }
    ));
    let mut t_d10_hi = good_timing();
    t_d10_hi.anchor_us = 1000.0;
    t_d10_hi.baseline_us = [1100.001; ROUNDS];
    assert_eq!(
        score_timing(&t_d10_hi),
        TimingVerdict::Inconclusive(TimingNoise::BaselineDrift)
    );
    let mut t_bmed_ok = good_timing();
    t_bmed_ok.anchor_us = 1000.0;
    // Unsorted, 12 strictly distinct values: xs[4]=1080, xs[5]=1095, xs[6]=1105, xs[7]=1120 -> median 1100.0 (kills xs[6]->xs[7]).
    let b0_ok = [1140.0, 1060.0, 1105.0, 1095.0, 1130.0, 1070.0];
    let b1_ok = [1142.0, 1058.0, 1120.0, 1080.0, 1132.0, 1068.0];
    t_bmed_ok.baseline_us = fill_by_flag(&t_bmed_ok.cand_first, b0_ok, b1_ok);
    assert!(matches!(
        score_timing(&t_bmed_ok),
        TimingVerdict::Verified { .. }
    ));
    let mut t_bmed_hi = t_bmed_ok;
    // Bump xs[5]=1095->1097 -> median 1101.0 > 1100 -> BaselineDrift (kills xs[5]->xs[4] which gives 1092.5).
    let b0_hi = [1140.0, 1060.0, 1105.0, 1097.0, 1130.0, 1070.0];
    t_bmed_hi.baseline_us = fill_by_flag(&t_bmed_hi.cand_first, b0_hi, b1_ok);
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

    // Unsorted groups kill s[0].sort_by & s[1].sort_by deletion; both m0<m1 and m1<m0 kill m0.min(m1) -> m0 / m1 / max.
    let mut t_ob = good_timing();
    let g_false = [1030.0, 1000.0, 990.0, 1030.0, 1000.0, 990.0];
    let g_true = [1040.0, 1030.5, 1010.0, 1040.0, 1030.5, 1010.0];
    t_ob.baseline_us = fill_by_flag(&t_ob.cand_first, g_false, g_true);
    assert_eq!(
        score_timing(&t_ob),
        TimingVerdict::Inconclusive(TimingNoise::OrderEffect(Side::Base))
    );
    let mut t_ob_rev = good_timing();
    t_ob_rev.baseline_us = fill_by_flag(&t_ob_rev.cand_first, g_true, g_false);
    assert_eq!(
        score_timing(&t_ob_rev),
        TimingVerdict::Inconclusive(TimingNoise::OrderEffect(Side::Base))
    );
    // Pin order_drift group median 0.5*(s[b][2]+s[b][3]) against -> s[b][2] and -> s[b][3] on BOTH groups.
    let g_lo = [1000.0, 1000.0, 1000.0, 1020.0, 1020.0, 1020.0];
    let g_hi = [1000.0, 1000.0, 1000.0, 1040.0, 1040.0, 1040.0];
    for (a_grp, b_grp) in [
        (g_lo, [1040.0; 6]),
        ([1040.0; 6], g_lo),
        (g_hi, [1000.0; 6]),
        ([1000.0; 6], g_hi),
    ] {
        let mut t_gm = good_timing();
        t_gm.baseline_us = fill_by_flag(&t_gm.cand_first, a_grp, b_grp);
        assert!(matches!(
            score_timing(&t_gm),
            TimingVerdict::Verified { .. }
        ));
    }

    // Baseline 1000 vs 1030.001 kills 0.03->0.03001 AND m0.min(m1)->0.5*(m0+m1).
    let mut t_ob_avg = good_timing();
    t_ob_avg.baseline_us = fill_by_flag(&t_ob_avg.cand_first, [1000.0; 6], [1030.001; 6]);
    assert_eq!(
        score_timing(&t_ob_avg),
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
    t_1045.anchor_us = 1049.999; // 1.049999 < 1.05 (kills 1.05 -> 1.04999)
    t_1045.baseline_us = [1049.999; ROUNDS];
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

    // 12 strictly distinct candidates pin exact r[5]/r[6] (kills r[5]->r[4] and r[6]->r[7]).
    let mut t_nu = good_timing();
    let c_g0 = [580.0, 410.0, 520.0, 480.0, 560.0, 430.0];
    let c_g1 = [590.0, 400.0, 510.0, 490.0, 570.0, 420.0];
    t_nu.candidate_us = fill_by_flag(&t_nu.cand_first, c_g0, c_g1);
    let exp_sp = 0.5 * (1000.0 / 510.0 + 1000.0 / 490.0);
    match score_timing(&t_nu) {
        TimingVerdict::Verified { speedup, .. } => assert!((speedup - exp_sp).abs() < 1e-12),
        other => panic!("expected Verified, got {other:?}"),
    }

    // Both sides non-uniform with baseline < anchor kills b[i].min(a)->a AND c[11-i] unpairing (2.125 vs 2.25/2.15).
    let mut t_pair = good_timing();
    t_pair.anchor_us = 1000.0;
    t_pair.baseline_us = [
        1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 900.0, 900.0, 900.0, 900.0, 900.0, 900.0,
    ];
    t_pair.candidate_us = [
        500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 400.0, 400.0, 400.0, 400.0, 400.0, 400.0,
    ];
    match score_timing(&t_pair) {
        TimingVerdict::Verified { speedup, .. } => assert!((speedup - 2.125).abs() < 1e-12),
        other => panic!("expected Verified 2.125, got {other:?}"),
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
    t_hi.anchor_us = 5000.0001;
    t_hi.baseline_us = [5000.0001; ROUNDS];
    t_hi.candidate_us = [100.0; ROUNDS]; // 50.000001x > 50x (kills 50 -> 50.00001)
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

    // Co-firing checks[] precedence: pin every adjacent gate pair order.
    let mut cf1 = good_timing();
    cf1.baseline_us[0] = 480.0;
    cf1.candidate_us[0] = 240.0;
    assert_eq!(
        score_timing(&cf1),
        TimingVerdict::Inconclusive(TimingNoise::TailUnstable(Side::Base))
    );
    let mut cf2 = good_timing();
    cf2.candidate_us[0] = 240.0;
    cf2.anchor_us = 900.0;
    assert_eq!(
        score_timing(&cf2),
        TimingVerdict::Inconclusive(TimingNoise::TailUnstable(Side::Cand))
    );
    let mut cf3 = good_timing();
    cf3.anchor_us = 900.0;
    cf3.cand_first = [true; ROUNDS];
    assert_eq!(
        score_timing(&cf3),
        TimingVerdict::Inconclusive(TimingNoise::BaselineDrift)
    );
    let mut cf4 = good_timing();
    cf4.baseline_us = fill_by_flag(&cf4.cand_first, [1000.0; 6], [1031.0; 6]);
    cf4.candidate_us = fill_by_flag(&cf4.cand_first, [500.0; 6], [516.0; 6]);
    assert_eq!(
        score_timing(&cf4),
        TimingVerdict::Inconclusive(TimingNoise::OrderEffect(Side::Base))
    );
}
