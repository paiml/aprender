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
    read(&start, &w) == Ok(7_410) && judge() == Ok(7_410)
}

/// The world, then one fault: ticks added to the clock of a flying state, in two halves.
fn late(w: World, s: State<Line>, i: Press, y: Yes, t: Tell, add: i64, take: i64) -> State<Line> {
    let mut e = w(s, i, y, t);
    e.t = e.t.plus(Line::n(add)).minus(Line::n(take));
    e
}

#[rustfmt::skip]
fn bad_start_attacks(w: World) -> bool {
    use Refusal as No;
    read(&|k| (k < 63).then(|| start(k)).flatten(), &w) == Err(No::BadStart)
        && read(&|k| start(k).or_else(|| (k == 64).then(|| start(0)).flatten()), &w) == Err(No::BadStart)
        && read(&|k| start(k).map(|mut s| { s.tilt = 1; s }), &w) == Err(No::BadStart)
        && read(&|k| start(k).map(|mut s| { s.t = Line::n(LAST + 1); s.vy = s.vy.minus(Line::n((LAST + 1) * G)); s }), &w) == Err(No::BadStart)
        && read(&|k| start(k).map(|mut s| { s.fuel = Line::n(-1); s }), &w) == Err(No::FactAtStart(0))
}

#[rustfmt::skip]
fn law_fault_attacks(w: World) -> bool {
    use Refusal as No;
    the_laws(LAST - 1, &facts) == Err(No::GameMayNeverEnd)
        && the_laws(-1, &facts) == Err(No::GameMayNeverEnd)
        && the_laws(LAST + 1, &facts) == Err(No::LaterEndClaimed)
        && read_with(&start, &w, LAST + 1, &facts) == Err(No::LaterEndClaimed)
        && the_laws(LAST, &|s, sum, eng| {
            let mut f = facts(s, sum, eng);
            f[0] = Line::n(0);
            f
        }) == Err(No::LawNotDerived(1))
}

/// Each is the world with one fault, and the reason it earns. All reasons stand here.
#[rustfmt::skip]
fn every_broken_rule_is_refused(w: World) -> bool {
    use Refusal as No;
    let most = core::cell::Cell::new(0); // the most the rules ask in one tick
    let counted = read(&start, &|s, i, y, t| { let mut n = 0; let e = w(s, i, &mut |v| { n += 1; y(v) }, t); most.set(most.get().max(n)); e });
    // A clock that asks up to `n` questions a tick, until the first no.
    let asks = |n| read(&start, &|mut s, _, y, t| { (0..n).all(|_| y(s.t)); t(0, G); s.t = s.t.plus(Line::n(1)); s });
    type Fault = fn(World, State<Line>, Press, Yes, Tell) -> State<Line>;
    let faults: [(Fault, No); 14] = [
        (|w, s, i, y, t| late(w, s, i, y, t, 1, 0), No::NotOneTick),
        (|w, s, i, y, t| late(w, s, i, y, t, i64::MAX, i64::MAX), No::NotOneTick),
        (|w, s, i, y, t| w(s, i, y, &mut |e, _| t(e, 0)), No::WrongGravity),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); e.tilt = TILT + 1; e }, No::TiltedTooFar),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); e.tilt = i64::MIN; e }, No::TiltedTooFar),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); e.fuel = Line::n(-1); e }, No::FactNotKept(0)),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); e.vy = e.vy.plus(Line::n(i64::MAX)).plus(Line::n(1)); e }, No::FactNotKept(4)),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); if s.phase == Phase::Flying && e.phase != Phase::Flying { e.y = Line::n(1); } e }, No::EndsInTheAir),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); if s.phase == Phase::Flying && e.phase == Phase::Flying { e.phase = Phase::Crashed; e.y = Line::n(0); } e }, No::EndsInTheAir),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); if s.phase == Phase::Flying && e.phase == Phase::Crashed { e.phase = Phase::Landed; } e }, No::LandingNotEarned),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); if s.phase == Phase::Flying && e.phase == Phase::Landed { e.phase = Phase::Crashed; } e }, No::CrashWithoutReason),
        (|w, s, i, y, t| { let mut e = w(s, i, y, t); if s.phase != Phase::Flying { e.t = e.t.plus(Line::n(1)); } e }, No::EndNotFinal),
        (|w, s, i, y, t| { if s.phase != Phase::Flying { let _ = y(s.t); } w(s, i, y, t) }, No::EndNotFinal),
        (|w, s, i, y, t| { if s.phase != Phase::Flying { t(0, 0); } w(s, i, y, t) }, No::EndNotFinal),
    ];
    let overflow = Line::at(T, i64::MAX).times(2) == Line(None) && Line(None).times(2) == Line(None)
        && PUSH.iter().flatten().all(|&(s, u)| s.abs() <= BEST && u <= BEST);
    // A new reason does not compile until it stands here and above.
    let _ = |no: No| match no {
        No::NotOneTick | No::TooManyQuestions | No::BadStart | No::FactAtStart(_)
        | No::WrongGravity | No::TiltedTooFar | No::FactNotKept(_) | No::EndsInTheAir
        | No::LandingNotEarned | No::CrashWithoutReason | No::EndNotFinal
        | No::GameMayNeverEnd | No::LaterEndClaimed | No::LawNotDerived(_) => (),
    };
    counted.is_ok() && most.get() == 14 && overflow && bad_start_attacks(w) && law_fault_attacks(w)
        && asks(31) == Err(No::FactNotKept(4)) && asks(32) == Err(No::TooManyQuestions)
        && faults.iter().all(|&(fault, no)| read(&start, &|s, i, y, t| fault(w, s, i, y, t)) == Err(no))
}
