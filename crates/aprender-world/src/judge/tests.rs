//! Every check takes a world. It holds on the rules that fly and fails on an empty world.
use super::*;

type World = fn(State<Line>, Press, Yes) -> State<Line>;

/// A step that changes nothing.
fn empty(s: State<Line>, _: Press, _: Yes) -> State<Line> {
    s
}

use super::rules as real;

on_both!(every_case_is_walked every_broken_rule_is_refused);

/// 13 tilts, each with 3 presses of 19 paths and 3 burning presses of 171.
fn every_case_is_walked(w: World) -> bool {
    read(&w) == Ok(7_410) && judge() == Ok(7_410)
}

/// The world, then one fault: ticks added to the clock of a flying state, in two halves.
fn late(w: World, s: State<Line>, i: Press, y: Yes, add: i64, take: i64) -> State<Line> {
    let mut e = w(s, i, y);
    e.t = e.t.plus(Line::n(add)).minus(Line::n(take));
    e
}

/// Each is the world with one fault, and the reason it earns. All reasons stand here.
#[rustfmt::skip]
fn every_broken_rule_is_refused(w: World) -> bool {
    use Refusal as No;
    let most = core::cell::Cell::new(0); // the most the rules ask in one tick
    let counted = read(&|s, i, y| { let mut n = 0; let e = w(s, i, &mut |v| { n += 1; y(v) }); most.set(most.get().max(n)); e });
    // A clock that asks up to `n` questions a tick, until the first no.
    let asks = |n| read(&|mut s, _, y| { (0..n).all(|_| y(s.t)); s.t = s.t.plus(Line::n(1)); s });
    type Fault = fn(World, State<Line>, Press, Yes) -> State<Line>;
    let faults: [(Fault, No); 2] = [
        (|w, s, i, y| late(w, s, i, y, 1, 0), No::NotOneTick),
        (|w, s, i, y| late(w, s, i, y, i64::MAX, i64::MAX), No::NotOneTick), // too large to hold
    ];
    // A new reason does not compile until it stands here and above.
    let _ = |no: No| match no { No::NotOneTick | No::TooManyQuestions => () };
    counted.is_ok() && most.get() == 14 && asks(31) == Ok(2_496) && asks(32) == Err(No::TooManyQuestions) && faults.iter().all(|&(fault, no)| read(&|s, i, y| fault(w, s, i, y)) == Err(no))
}
