//! Every check takes a world. It holds on the rules that fly and fails on an empty world.
use super::*;

type World = fn(State<Line>, Press, Yes, Tell) -> State<Line>;

/// A step that changes nothing.
fn empty(s: State<Line>, _: Press, _: Yes, _: Tell) -> State<Line> {
    s
}

use super::rules as real;

on_both!(every_case_is_walked every_broken_rule_is_refused);

/// 13 tilts, each with 3 presses of 19 paths and 3 burning presses of 171.
fn every_case_is_walked(w: World) -> bool {
    read(&w) == Ok(7_410) && judge() == Ok(7_410)
}

/// The world, then one fault: ticks added to the clock of a flying state, in two halves.
fn late(w: World, s: State<Line>, i: Press, y: Yes, t: Tell, add: i64, take: i64) -> State<Line> {
    let mut e = w(s, i, y, t);
    e.t = e.t.plus(Line::n(add)).minus(Line::n(take));
    e
}

/// Each is the world with one fault, and the reason it earns. All reasons stand here.
#[rustfmt::skip]
fn every_broken_rule_is_refused(w: World) -> bool {
    use Refusal as No;
    let most = core::cell::Cell::new(0);
    let counted = read(&|s, i, y, t| { let mut n = 0; let e = w(s, i, &mut |v| { n += 1; y(v) }, t); most.set(most.get().max(n)); e });
    // Ask `extra` questions on the first path of each flying tick (14 + 17 = 31 ok, +18 = 32 refused).
    let extra = |n| read(&|s, i, y, t| { if s.phase == Phase::Flying { (0..n).all(|_| y(s.t)); } w(s, i, y, t) });
    let bad_start = read_with(&|k| start::<Line>(k).map(|mut s| { s.fuel = Line::n(-1); s }), &w);
    let overflow_times = Line::n(i64::MAX).times(2) == Line(None) && Line(None).times(2) == Line(None);
    type Fault = fn(World, State<Line>, Press, Yes, Tell) -> State<Line>;
    let faults: [(Fault, No); 8] = [
        (|w, s, i, y, t| late(w, s, i, y, t, 1, 0), No::NotOneTick),
        (|w, s, i, y, t| late(w, s, i, y, t, i64::MAX, i64::MAX), No::NotOneTick),
        (|w, s, i, y, t| { if s.phase == Phase::Flying { t(0, 1); } w(s, i, y, t) }, No::WrongGravity),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); if s.phase == Phase::Flying { e.tilt = TILT + 1; } e }, No::TiltedTooFar),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); if s.phase == Phase::Flying { e.tilt = -TILT - 1; } e }, No::TiltedTooFar),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); if s.phase == Phase::Flying { e.tilt = i64::MIN; } e }, No::TiltedTooFar),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); if s.phase == Phase::Flying { e.fuel = s.fuel.plus(Line::n(1)); } e }, No::FactNotKept(1)),
        (|w, s, i, y, t| { if s.phase != Phase::Flying { let _ = y(s.t); } w(s, i, y, t) }, No::EndNotFinal),
    ];
    // A new reason does not compile until it stands here and above.
    let _ = |no: No| match no {
        No::NotOneTick | No::TooManyQuestions | No::BadStart | No::EndNotFinal
        | No::WrongGravity | No::TiltedTooFar | No::FactNotKept(_) => (),
    };
    counted.is_ok() && most.get() == 14 && overflow_times && bad_start == Err(No::BadStart)
        && extra(17).is_ok() && extra(18) == Err(No::TooManyQuestions)
        && faults.iter().all(|&(fault, no)| read(&|s, i, y, t| fault(w, s, i, y, t)) == Err(no))
}
