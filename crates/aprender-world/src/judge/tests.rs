//! Every check takes a world. It holds on the rules that fly and fails on an empty world.
use super::*;

type World = fn(State<Line>, Press, Yes, Tell) -> State<Line>;

/// A step that changes nothing.
fn empty(s: State<Line>, _: Press, _: Yes, _: Tell) -> State<Line> {
    s
}

use super::rules as real;

on_both!(every_case_is_walked every_broken_rule_is_refused sixteen_questions_are_walked_and_no_more);
on_both!(a_world_that_asks_for_ever_is_stopped the_hard_stop_is_at_1000_questions);
on_both!(every_broken_start_is_refused numbers_too_large_cover_nothing);

/// 13 tilts, each with 3 presses of 19 paths and 3 burning presses of 171.
fn every_case_is_walked(w: World) -> bool {
    read(&w, &start) == Ok(7_410) && judge() == Ok(7_410)
}

/// A state with ticks added to its clock, in two halves.
fn late(mut e: State<Line>, add: i64, take: i64) -> State<Line> {
    e.t = e.t.plus(Line::n(add)).minus(Line::n(take));
    e
}

fn tilted(mut e: State<Line>, tilt: i64) -> State<Line> {
    e.tilt = tilt;
    e
}

/// Asks `more` questions before a flying tick.
fn asking(w: World, more: u32, s: State<Line>, i: Press, y: Yes, t: Tell) -> State<Line> {
    if s.phase == Phase::Flying {
        for _ in 0..more {
            y(Line::n(0));
        }
    }
    w(s, i, y, t)
}

/// The rules ask at most 14 questions in a tick. With two more all are walked, with three none.
fn sixteen_questions_are_walked_and_no_more(w: World) -> bool {
    read(&|s, i, y, t| asking(w, 2, s, i, y, t), &start) == Ok(4 * 7_410)
        && read(&|s, i, y, t| asking(w, 3, s, i, y, t), &start) == Err(Refusal::TooManyQuestions)
}

/// The world, but in a flying or in an ended tick it waits for a yes and asks once more in the wait,
/// so no loop test past the limit meets a yes. True when the judge ends that with its hard stop,
/// on its own thread and within 10 seconds.
fn stopped(w: World, flying: bool) -> bool {
    extern crate std;
    let (open, done) = std::sync::mpsc::channel::<()>();
    let judged = std::thread::spawn(move || {
        let _open = open; // closes when the thread ends, by a panic too
        read(
            &|s, i, y, t| {
                if (s.phase == Phase::Flying) != flying {
                    return w(s, i, y, t);
                }
                let after = w(s, i, &mut |_| true, &mut |e, g| t(e, g));
                if !flying || after.t != s.t {
                    while !y(s.t) {
                        y(s.t);
                    }
                }
                after
            },
            &start,
        )
    });
    let wait = std::time::Duration::from_secs(10);
    done.recv_timeout(wait) == Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
        && judged.join().is_err_and(|why| {
            why.downcast_ref::<&str>()
                .is_some_and(|m| m.contains("asks for ever"))
        })
}

fn a_world_that_asks_for_ever_is_stopped(w: World) -> bool {
    stopped(w, true) && stopped(w, false)
}

/// The world, but a flying or an ended tick first asks exactly `n` questions, and the world's own
/// are answered for it. What the judge says, or `None` when its hard stop ended it.
fn asked(w: World, n: u32, flying: bool) -> Option<Result<u32, Refusal>> {
    extern crate std;
    let judged = std::panic::AssertUnwindSafe(|| {
        read(
            &|s, i, y, t| {
                if (s.phase == Phase::Flying) == flying {
                    for _ in 0..n {
                        y(s.t);
                    }
                }
                w(s, i, &mut |_| true, &mut |e, g| t(e, g))
            },
            &start,
        )
    });
    std::panic::catch_unwind(judged).ok()
}

/// 1000 questions in one tick are refused by name, 1001 end the judge. In both kinds of tick.
fn the_hard_stop_is_at_1000_questions(w: World) -> bool {
    use Refusal::{EndNotFinal, TooManyQuestions};
    read(&w, &start).is_ok()
        && asked(w, 1_000, true) == Some(Err(TooManyQuestions))
        && asked(w, 1_001, true).is_none()
        && asked(w, 1_000, false) == Some(Err(EndNotFinal))
        && asked(w, 1_001, false).is_none()
}

/// Each is the world with one fault, and the reason it earns. All reasons stand here.
#[rustfmt::skip]
fn every_broken_rule_is_refused(w: World) -> bool {
    use Phase::{Crashed, Flying, Landed};
    use Refusal as No;
    type Fault = fn(World, State<Line>, Press, Yes, Tell) -> State<Line>;
    let faults: [(Fault, No); 14] = [
        (|w, s, i, y, t| late(w(s, i, y, t), 1, 0), No::NotOneTick),
        (|w, s, i, y, t| late(w(s, i, y, t), i64::MAX, i64::MAX), No::NotOneTick), // too large to hold
        (|w, s, i, y, t| { t(0, 1); w(s, i, y, t) }, No::GravityToldWrong),
        (|w, s, i, y, t| { t(0, i64::MAX); w(s, i, y, t) }, No::GravityToldWrong), // too large to hold
        (|w, s, i, y, _| w(s, i, y, &mut |_, _| {}), No::GravityToldWrong), // not told at all
        (|w, s, i, y, t| tilted(w(s, i, y, t), TILT + 1), No::TiltedTooFar),
        (|w, s, i, y, t| tilted(w(s, i, y, t), i64::MIN), No::TiltedTooFar),
        (|w, s, i, y, t| if s.phase == Landed { late(s, 1, 0) } else { w(s, i, y, t) }, No::EndNotFinal),
        (|w, s, i, y, t| if s.phase == Crashed { State { phase: Flying, ..s } } else { w(s, i, y, t) }, No::EndNotFinal),
        (|w, s, i, y, t| { if s.phase != Flying { y(Line::n(0)); } w(s, i, y, t) }, No::EndNotFinal),
        (|w, s, i, y, t| { if s.phase != Flying { t(0, 0); } w(s, i, y, t) }, No::EndNotFinal),
        (|w, s, i, y, t| { if s.phase != Flying { while !y(Line::n(0)) {} } w(s, i, y, t) }, No::EndNotFinal),
        (|w, s, i, y, t| { while y(Line::n(0)) {} w(s, i, y, t) }, No::TooManyQuestions), // waits for a no
        (|w, s, i, y, t| { while !y(Line::n(0)) {} w(s, i, y, t) }, No::TooManyQuestions), // waits for a yes
    ];
    // A new reason does not compile until it stands here and above, or among the starts.
    let _ = |no: No| match no { No::NotAStart | No::FalseAtStart(_) | No::NotOneTick | No::GravityToldWrong | No::TiltedTooFar | No::EndNotFinal | No::TooManyQuestions => () };
    read(&w, &start).is_ok() && faults.iter().all(|&(fault, no)| read(&|s, i, y, t| fault(w, s, i, y, t), &start) == Err(no))
}

/// Each is the starts with one fault. A quoted name is an attack from the list.
#[rustfmt::skip]
fn every_broken_start_is_refused(w: World) -> bool {
    use Refusal as No;
    type Broken = fn(i64) -> Option<State<Line>>;
    let broken: [(Broken, No); 5] = [
        (|k| start(k).map(|s| State { phase: if k == 7 { Phase::Landed } else { s.phase }, ..s }), No::NotAStart), // "one start is already over"
        (|k| start(k).map(|s| State { fuel: Line::n(TANK + 1), ..s }), No::FalseAtStart(1)), // "the tank starts too full"
        (|k| start(k).map(|s| State { x: Line::n(if k == 63 { 84 * M } else { 20 * M }), ..s }), No::FalseAtStart(9)), // "one start is off the map"
        (|k| start(k).filter(|_| k != 63), No::NotAStart), // one of the 64 is missing
        (|k| start(k.clamp(0, 63)), No::NotAStart), // every number is a start
    ];
    read(&w, &start).is_ok() && broken.iter().all(|&(begin, no)| read(&w, &begin) == Err(no))
}

/// The clock of a real tick, made too large, covers nothing and nothing covers it.
fn numbers_too_large_cover_nothing(w: World) -> bool {
    let s = anything(0, Phase::Flying);
    let coast = Press {
        burn: false,
        turn: Turn::None,
    };
    let t = w(s, coast, &mut |_| true, &mut |_, _| {}).t;
    let huge = t.times(i64::MAX);
    let over = [
        huge.plus(huge),
        huge.times(2),
        huge.times(2).times(0),
        Line::n(i64::MIN).minus(t),
    ];
    t != s.t
        && t.covers(t)
        && !t.covers(Line::n(0))
        && over
            .iter()
            .all(|&o| o == Line(None) && !o.covers(o) && !o.covers(t) && !t.covers(o))
}
