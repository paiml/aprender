//! An autopilot. It reads the state and may press only what a player may press.
//! Law 6 needs it: every one of the 64 starts can be won, because this pilot wins it.
use crate::lander::{fly, start, Craft, Phase, Press, State, Turn, M, PRESSES};

/// The pilot's nine numbers. A search found them. Nobody typed a landing.
pub type Skill = [i64; 9];
pub const SIMPLE_SKILL: Skill = [75, 992, 3, 121, 88, 6, 94, 1993, 334];
pub const REAL_SKILL: Skill = [184, 1631, 5, 118, 48, 4, 79, 1655, 632];

/// What the pilot presses now.
pub fn pilot(s: &State<i64>, q: &Skill) -> Press {
    let want_vx = ((124 * M - s.x) / q[0]).clamp(-q[1], q[1]);
    let off = want_vx - s.vx;
    let near = s.y < q[2] * M && s.vx.abs() < q[3];
    let want_tilt = if near {
        0
    } else {
        (off / q[4]).clamp(-q[5], q[5])
    };
    let want_vy = if s.y < 2 * M {
        -170
    } else {
        -(s.y / q[6]).clamp(170, q[7])
    };
    let steer = want_tilt != 0 && s.tilt == want_tilt && off.abs() > q[8] && s.vy < 60;
    let turn = match (want_tilt - s.tilt).signum() {
        -1 => Turn::Left,
        1 => Turn::Right,
        _ => Turn::None,
    };
    Press {
        burn: s.vy < want_vy || steer,
        turn,
    }
}

/// Fly one start to its end.
pub fn play(c: &Craft, k: i64, q: &Skill) -> State<i64> {
    let mut s = start(k);
    while s.phase == Phase::Flying {
        s = fly(c, s, pilot(&s, q));
    }
    s
}

/// Law 6. How many of the 64 starts does this pilot land?
pub fn starts_landed(c: &Craft, q: &Skill) -> usize {
    (0..64)
        .filter(|&k| play(c, k, q).phase == Phase::Landed)
        .count()
}

/// SplitMix64. Whole numbers only, the same everywhere.
pub fn mix(z: &mut u64) -> u64 {
    *z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut x = *z;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// A whole game. `noise` percent of its presses are random, the rest are the pilot's.
/// `put` hears each press, as a digit 0 to 5, and the state after it.
pub fn game(
    c: &Craft,
    k: i64,
    q: &Skill,
    noise: u64,
    z: &mut u64,
    put: &mut impl FnMut(usize, &State<i64>),
) -> State<i64> {
    let mut s = start(k);
    while s.phase == Phase::Flying {
        let r = mix(z);
        let i = if r % 100 < noise {
            PRESSES[((r >> 32) % 6) as usize]
        } else {
            pilot(&s, q)
        };
        s = fly(c, s, i);
        put(usize::from(i.burn) * 3 + (i.turn as i64 + 1) as usize, &s);
    }
    s
}

/// The hash of every state of `n` games, chained. One number for the whole run.
pub fn trace(c: &Craft, q: &Skill, seed: u64, n: u32) -> u64 {
    let (mut z, mut h) = (seed, 0u64);
    for g in 0..n {
        let noise = [0, 3, 10, 40, 100][(g % 5) as usize];
        game(c, i64::from(g % 64), q, noise, &mut z, &mut |_, s| {
            h = h.rotate_left(5) ^ crate::lander::hash(s)
        });
    }
    h
}
