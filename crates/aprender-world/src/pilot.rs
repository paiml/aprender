//! An autopilot. It reads the state and may press only what a player may press.

use crate::{start, Phase, Press, State, Turn, M};

/// The pilot's nine numbers. A search found them. Nobody typed a landing.
const SKILL: [i64; 9] = [184, 1631, 5, 118, 48, 4, 79, 1655, 632];

/// A play is cut off after this many ticks.
pub const LAST: i64 = 3_175;

/// What the pilot presses now.
pub fn pilot(s: &State<i64>) -> Press {
    let [aim, max_vx, near_y, near_vx, per_tilt, max_tilt, per_vy, max_vy, steer_off] = SKILL;
    let off = ((124 * M - s.x) / aim).clamp(-max_vx, max_vx) - s.vx;
    let near = s.y < near_y * M && s.vx.abs() < near_vx;
    let want_tilt = if near {
        0
    } else {
        (off / per_tilt).clamp(-max_tilt, max_tilt)
    };
    let want_vy = if s.y < 2 * M {
        -170
    } else {
        -(s.y / per_vy).clamp(170, max_vy)
    };
    let steer = want_tilt != 0 && s.tilt == want_tilt && off.abs() > steer_off && s.vy < 60;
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

/// A whole play: from start `k` the pilot presses and `world` moves, until the play ends or
/// [`LAST`] ticks have passed. No play for a `k` that is no start.
pub fn play(k: i64, mut world: impl FnMut(State<i64>, Press) -> State<i64>) -> Option<State<i64>> {
    let mut s = start(k)?;
    for _ in 0..LAST {
        if s.phase != Phase::Flying {
            break;
        }
        s = world(s, pilot(&s));
    }
    Some(s)
}

/// Encode a [`Press`] as a base-6 digit (`0..=5`) for Lean replay logs:
/// `0..=2` coast (Left/None/Right), `3..=5` burn (Left/None/Right).
pub const fn press_digit(p: Press) -> u8 {
    let burn = if p.burn { 3 } else { 0 };
    let turn = match p.turn {
        Turn::Left => 0,
        Turn::None => 1,
        Turn::Right => 2,
    };
    burn + turn
}

/// Decode a base-6 digit (`0..=5`) into a [`Press`].
pub const fn digit_press(d: u8) -> Press {
    let burn = d >= 3;
    let turn = match d % 3 {
        0 => Turn::Left,
        1 => Turn::None,
        _ => Turn::Right,
    };
    Press { burn, turn }
}

/// Deterministic noisy pilot play for Rust-to-Lean replay verification (#9787).
/// With probability `noise` / 100 (from a simple LCG `z`), replaces the pilot's press with a
/// pseudo-random base-6 press so replay exercises crashes, dry tanks, tilts, and landings alike.
pub fn noisy_play(
    k: i64,
    noise: u64,
    z: &mut u64,
    mut world: impl FnMut(State<i64>, Press) -> State<i64>,
    mut on_tick: impl FnMut(u8, &State<i64>),
) -> Option<State<i64>> {
    let mut s = start(k)?;
    for _ in 0..LAST {
        if s.phase != Phase::Flying {
            break;
        }
        *z = z.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let p = if (*z >> 32) % 100 < noise {
            digit_press(((*z >> 40) % 6) as u8)
        } else {
            pilot(&s)
        };
        let d = press_digit(p);
        s = world(s, p);
        on_tick(d, &s);
    }
    Some(s)
}
