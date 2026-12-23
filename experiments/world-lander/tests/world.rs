//! The world itself: same inputs, same bits. Every end has a cause. Every start can be won.
use world_lander::lander::{fly, hash, start, why, Because, Phase, State, PRESSES, REAL, SIMPLE};
use world_lander::pilot::{game, mix, starts_landed, trace, REAL_SKILL, SIMPLE_SKILL};

#[test]
fn the_bits_never_move() {
    // One hash over every state of 2,000 games. It is the same in WASM. A changed rule changes it.
    assert_eq!(
        trace(&SIMPLE, &SIMPLE_SKILL, 20_261_223, 2_000),
        SIMPLE_2000
    );
    assert_eq!(trace(&REAL, &REAL_SKILL, 20_261_223, 2_000), REAL_2000);
    assert_eq!(
        trace(&SIMPLE, &SIMPLE_SKILL, 20_261_223, 0),
        0,
        "no games, no hash"
    );
}
const SIMPLE_2000: u64 = 3_156_074_398_963_517_595;
const REAL_2000: u64 = 13_346_076_421_946_348_080;

#[test]
fn a_log_replays_to_the_same_end() {
    for (craft, skill) in [(&SIMPLE, &SIMPLE_SKILL), (&REAL, &REAL_SKILL)] {
        let mut z = 11;
        for g in 0..200 {
            let mut log = Vec::new();
            let end = game(craft, g % 64, skill, 40, &mut z, &mut |d, _| log.push(d));
            let again = log
                .iter()
                .fold(start(g % 64), |s, &d| fly(craft, s, PRESSES[d]));
            assert_eq!(hash(&end), hash(&again));
        }
    }
}

#[test]
fn every_end_has_a_cause() {
    let mut z = 5;
    let mut seen = Vec::new();
    // This pilot flies well and turns too late, so it sets down short of the pad.
    let mut lazy = SIMPLE_SKILL;
    lazy[0] = 2_000;
    for g in 0..3_000 {
        let noise = mix(&mut z) % 60;
        let skill = if g % 2 == 0 { &SIMPLE_SKILL } else { &lazy };
        let end = game(&SIMPLE, g % 64, skill, noise, &mut z, &mut |_,
                                                                    s: &State<
            i64,
        >| {
            assert_eq!(why(s) == Because::StillFlying, s.phase == Phase::Flying);
        });
        assert_eq!(
            why(&end) == Because::AllSafe,
            end.phase == Phase::Landed,
            "{end:?}"
        );
        if !seen.contains(&why(&end)) {
            seen.push(why(&end));
        }
    }
    assert_eq!(
        seen.len(),
        5,
        "a landing and all four ways to crash: {seen:?}"
    );
}

#[test]
fn every_start_can_be_won() {
    assert_eq!(starts_landed(&SIMPLE, &SIMPLE_SKILL), 64);
    assert_eq!(starts_landed(&REAL, &REAL_SKILL), 64);
    let untrained = [70, 1100, 14, 110, 45, 3, 85, 900, 60];
    assert_eq!(
        starts_landed(&SIMPLE, &untrained),
        0,
        "a pilot who has learned nothing lands nothing"
    );
}
