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
