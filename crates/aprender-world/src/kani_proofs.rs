//! Kani bounded model-checking proofs on the real [`step`] function (#9787).
//!
//! Each harness symbolically quantifies over arbitrary states within the inductive
//! invariant bounds and all six player presses, calling [`step`] directly with no
//! second copy of the rules.

use crate::{
    step, why, Because, Phase, Press, State, Turn, FUEL, G, M, PAD, SAFE_VX, SAFE_VY, TILT,
};

fn any_turn() -> Turn {
    match kani::any::<u8>() % 3 {
        0 => Turn::Left,
        1 => Turn::None,
        _ => Turn::Right,
    }
}

fn any_press() -> Press {
    Press {
        burn: kani::any(),
        turn: any_turn(),
    }
}

fn any_phase() -> Phase {
    match kani::any::<u8>() % 3 {
        0 => Phase::Flying,
        1 => Phase::Landed,
        _ => Phase::Crashed,
    }
}

/// Symbolic state inside the inductive bounds proved in Lean (`Inv`).
fn any_bounded_state(phase: Phase) -> State<i64> {
    let s = State {
        t: kani::any(),
        x: kani::any(),
        y: kani::any(),
        vx: kani::any(),
        vy: kani::any(),
        fuel: kani::any(),
        tilt: kani::any(),
        phase,
    };
    kani::assume((0..=3_175).contains(&s.t));
    kani::assume((0..=FUEL).contains(&s.fuel));
    kani::assume((-TILT..=TILT).contains(&s.tilt));
    kani::assume((-11_080..=11_080).contains(&s.vx));
    kani::assume((-22_225..=10_920).contains(&s.vy));
    kani::assume((-35_179_000..=35_518_968).contains(&s.x));
    kani::assume((0..=35_285_400).contains(&s.y));
    s
}

/// LAW 1 (Fuel bounds): `0 <= fuel <= FUEL` is preserved by every tick, and an empty tank never burns.
#[kani::proof]
fn step_preserves_fuel_bounds() {
    let s = any_bounded_state(any_phase());
    let i = any_press();
    let next = step(s, i, &mut |v| v >= 0, &mut |_, _| {});
    assert!(0 <= next.fuel && next.fuel <= FUEL);
    if s.fuel == 0 {
        assert_eq!(next.fuel, 0);
    }
    if s.phase == Phase::Flying {
        assert!(next.fuel == s.fuel || next.fuel == s.fuel - 1);
    }
}

/// LAWS 2 & 8 (No free push + account adds up): every flying tick reports `(up, G)` with
/// `0 <= up <= 26`, `next.vy == s.vy + up - G`, `|next.vx - s.vx| <= 26`, and an unburned tick
/// gives zero upward and zero sideways push.
#[kani::proof]
fn step_no_free_push_and_account() {
    let s = any_bounded_state(Phase::Flying);
    let i = any_press();
    let mut told = None;
    let next = step(s, i, &mut |v| v >= 0, &mut |up, g| {
        assert!(told.is_none());
        told = Some((up, g));
    });
    let (up, g) = told.expect("flying step tells once");
    assert_eq!(g, G);
    assert!((0..=26).contains(&up));
    assert_eq!(next.vy, s.vy + up - g);
    let dvx = next.vx - s.vx;
    assert!((-26..=26).contains(&dvx));
    if next.fuel == s.fuel {
        assert_eq!(up, 0);
        assert_eq!(dvx, 0);
    }
}

/// LAWS 4 & 9 (Earned landing, no mid-air end, every crash has a reason):
/// an ended tick reached `y <= 0`, rests at `y = 0`, lands iff `why == AllSafe`
/// (slow, upright, on the pad), and crashes iff `why != AllSafe`.
#[kani::proof]
fn step_touchdown_earned_and_crash_reason() {
    let s = any_bounded_state(Phase::Flying);
    let i = any_press();
    let next = step(s, i, &mut |v| v >= 0, &mut |_, _| {});
    let safe = next.vy >= -SAFE_VY
        && next.vx.abs() <= SAFE_VX
        && next.tilt == 0
        && next.x >= PAD.0
        && next.x <= PAD.1;
    match next.phase {
        Phase::Flying => {
            assert!(next.y > 0);
            assert_eq!(why(&next), Because::StillFlying);
        }
        Phase::Landed => {
            assert_eq!(next.y, 0);
            assert!(s.y + next.vy <= 0);
            assert!(safe);
            assert_eq!(why(&next), Because::AllSafe);
        }
        Phase::Crashed => {
            assert_eq!(next.y, 0);
            assert!(s.y + next.vy <= 0);
            assert!(!safe);
            assert_ne!(why(&next), Because::AllSafe);
            assert_ne!(why(&next), Because::StillFlying);
        }
    }
}

/// LAW 5 (The end is final): once landed or crashed, no press mutates state or emits an account line.
#[kani::proof]
fn step_end_is_final() {
    let phase = if kani::any() {
        Phase::Landed
    } else {
        Phase::Crashed
    };
    let s = any_bounded_state(phase);
    let i = any_press();
    let mut called = false;
    let next = step(s, i, &mut |v| v >= 0, &mut |_, _| {
        called = true;
    });
    assert_eq!(next, s);
    assert!(!called);
}

/// LAW 7 (No overflow): inside the inductive bounds, `step` never panics, never overflows `i64`,
/// and every output coordinate fits in signed 32 bits.
#[kani::proof]
fn step_no_overflow_in_inductive_bounds() {
    let s = any_bounded_state(any_phase());
    let i = any_press();
    let next = step(s, i, &mut |v| v >= 0, &mut |_, _| {});
    assert!((-TILT..=TILT).contains(&next.tilt));
    assert!(i32::try_from(next.t).is_ok());
    assert!(i32::try_from(next.x).is_ok());
    assert!(i32::try_from(next.y).is_ok());
    assert!(i32::try_from(next.vx).is_ok());
    assert!(i32::try_from(next.vy).is_ok());
    assert!(i32::try_from(next.fuel).is_ok());
    assert!(next.x.abs() < 10_000 * M);
}
