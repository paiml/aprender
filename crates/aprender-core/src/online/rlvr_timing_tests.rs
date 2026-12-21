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
        TimingNoise::InfraError,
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
    // Exact MIN_SAMPLE_US = 100.0 boundary passes.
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

    // Sub-floor candidate: <= 50x -> Invalid(Cand); > 50x -> ImplausibleSpeedup; <= 0 -> Invalid(Cand).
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

    // Tail unstable boundaries: 2.0x exact passes (when balanced), > 2.0x rejects Base vs Cand.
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

    // Baseline drift > 10% vs anchor (both directions), and within 10% passes.
    let mut t = good_timing();
    t.anchor_us = 900.0; // |1000 - 900| = 100 > 90
    assert_eq!(
        score_timing(&t),
        TimingVerdict::Inconclusive(TimingNoise::BaselineDrift)
    );
    let mut t = good_timing();
    t.anchor_us = 1120.0; // |1000 - 1120| = 120 > 112
    assert_eq!(
        score_timing(&t),
        TimingVerdict::Inconclusive(TimingNoise::BaselineDrift)
    );

    // Slowing in-round baseline by 8% (within 10% anchor) CANNOT create phantom speedup (`min(b_i, anchor)`).
    let mut t = good_timing();
    t.anchor_us = 1000.0;
    t.baseline_us = [1080.0; ROUNDS];
    t.candidate_us = [1000.0; ROUNDS];
    assert_eq!(score_timing(&t), TimingVerdict::NoSpeedup);

    // Order effect: unbalanced flags (all true / all false) + 3.1% drift vs 2.9% OK on Base & Cand.
    for unbal in [[true; ROUNDS], [false; ROUNDS]] {
        let mut t = good_timing();
        t.cand_first = unbal;
        assert_eq!(
            score_timing(&t),
            TimingVerdict::Inconclusive(TimingNoise::OrderEffect(Side::Base))
        );
    }
    let mut t_ok = good_timing();
    for (b, &fl) in t_ok.baseline_us.iter_mut().zip(&t_ok.cand_first) {
        if fl {
            *b = 1029.0; // 2.9% <= 3%
        }
    }
    assert!(matches!(
        score_timing(&t_ok),
        TimingVerdict::Verified { .. }
    ));

    let mut t_ob = good_timing();
    for (b, &fl) in t_ob.baseline_us.iter_mut().zip(&t_ob.cand_first) {
        if fl {
            *b = 1031.0; // 3.1% > 3%
        }
    }
    assert_eq!(
        score_timing(&t_ob),
        TimingVerdict::Inconclusive(TimingNoise::OrderEffect(Side::Base))
    );
    let mut t_oc = good_timing();
    for (c, &fl) in t_oc.candidate_us.iter_mut().zip(&t_oc.cand_first) {
        if fl {
            *c = 516.0; // 3.2% > 3%
        }
    }
    assert_eq!(
        score_timing(&t_oc),
        TimingVerdict::Inconclusive(TimingNoise::OrderEffect(Side::Cand))
    );

    // Paired 11/12 gate (`r[1] >= 1.05`): 1 slow round passes, 2 slow rounds -> NoSpeedup.
    let mut t_one = good_timing();
    t_one.candidate_us[0] = 962.0; // 1.0395 < 1.05; r[0]=1.04, r[1]=2.0 >= 1.05 -> Verified
    assert!(matches!(
        score_timing(&t_one),
        TimingVerdict::Verified { .. }
    ));
    let mut t_two = t_one;
    t_two.candidate_us[1] = 962.0; // r[1]=1.04 < 1.05 -> NoSpeedup
    assert_eq!(score_timing(&t_two), TimingVerdict::NoSpeedup);

    // Implausible speedup > 50x with all samples >= 100us (both median > 50x and r[11] > 50x).
    let mut t_hi = good_timing();
    t_hi.anchor_us = 6000.0;
    t_hi.baseline_us = [6000.0; ROUNDS];
    t_hi.candidate_us = [100.0; ROUNDS]; // 60x > 50x
    assert_eq!(
        score_timing(&t_hi),
        TimingVerdict::Inconclusive(TimingNoise::ImplausibleSpeedup)
    );
    let mut t_r11 = good_timing();
    t_r11.anchor_us = 6000.0;
    t_r11.baseline_us = [6000.0; ROUNDS];
    t_r11.candidate_us = [150.0; ROUNDS]; // median 40x <= 50x
    t_r11.candidate_us[0] = 100.0; // r[11] = 60x > 50x, tail 150/100=1.5 <= 2.0
    assert_eq!(
        score_timing(&t_r11),
        TimingVerdict::Inconclusive(TimingNoise::ImplausibleSpeedup)
    );
}
