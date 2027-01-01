//! Break the world, or break the proof. The judge must refuse every one.
//! No source is changed and nothing is built twice: the judge is handed a broken case.
#![forbid(unsafe_code)]
#![allow(clippy::large_types_passed_by_value)] // `step` takes its state by value

use aprender_world::judge::{
    facts, judge, read_case, Facts, Line, Refusal, Sums, Tell, Yes, FACTS, LAST, SUMS,
};
use aprender_world::{start, step, Num, Phase, Press, State, Turn, FUEL, G, M};
use std::cell::Cell;
use std::collections::HashSet;
use std::mem::{discriminant, Discriminant};

type Begin = fn(i64) -> Option<State<Line>>;
type Rule = fn(State<Line>, Press, Yes, Tell) -> State<Line>;
type Verdict = Result<u32, Refusal>;

fn n(k: i64) -> Line {
    Line::n(k)
}

/// The rules as they ship. Every broken rule below is these, plus one fault.
fn honest(s: State<Line>, i: Press, yes: Yes, tell: Tell) -> State<Line> {
    step(s, i, &mut |v| yes(v), &mut |e, g| tell(e, g))
}

/// Ask about the tank first. Change the state. Then the true rules hear `change`'s answer for the tank.
fn tank(
    mut s: State<Line>,
    i: Press,
    y: Yes,
    t: Tell,
    change: fn(&mut State<Line>, bool) -> bool,
) -> State<Line> {
    if s.phase != Phase::Flying || !i.burn {
        return honest(s, i, y, t);
    }
    let some_left = y(s.fuel.minus(n(1)));
    let mut said = Some(change(&mut s, some_left));
    honest(s, i, &mut |v| said.take().unwrap_or_else(|| y(v)), t)
}

/// Change the state before a flying tick.
fn before(
    mut s: State<Line>,
    i: Press,
    y: Yes,
    t: Tell,
    change: fn(&mut State<Line>, Press),
) -> State<Line> {
    if s.phase == Phase::Flying {
        change(&mut s, i);
    }
    honest(s, i, y, t)
}

/// Change the state after a tick. `change` sees the state before, the press, and the state after.
fn after(
    s: State<Line>,
    i: Press,
    y: Yes,
    t: Tell,
    change: fn(&State<Line>, Press, &mut State<Line>),
) -> State<Line> {
    let mut e = honest(s, i, y, t);
    change(&s, i, &mut e);
    e
}

/// At the ground the rules ask five things: slow, not too far right, not too far left, past the left edge, before the right.
/// Ask question `at` (1 to 5) about a number that is one larger.
fn wider(s: State<Line>, i: Press, y: Yes, t: Tell, at: u32) -> State<Line> {
    let asked = Cell::new(0);
    honest(
        s,
        i,
        &mut |v| {
            asked.set(asked.get() + 1);
            y(if asked.get() == at + 1 {
                v.plus(n(1))
            } else {
                v
            })
        },
        &mut |e, g| {
            asked.set(0);
            t(e, g);
        },
    )
}

/// All five answers were yes, so only the tilt can spoil the landing. Land anyway.
fn tilted(s: State<Line>, i: Press, y: Yes, t: Tell) -> State<Line> {
    let yeses = Cell::new(0);
    let mut e = honest(
        s,
        i,
        &mut |v| {
            let a = y(v);
            yeses.set(yeses.get() + u32::from(a));
            a
        },
        &mut |e, g| {
            yeses.set(0);
            t(e, g);
        },
    );
    if s.phase == Phase::Flying && e.phase == Phase::Crashed && yeses.get() == 5 {
        e.phase = Phase::Landed;
    }
    e
}

fn ended(s: &State<Line>, e: &State<Line>) -> bool {
    s.phase == Phase::Flying && e.phase != Phase::Flying
}

/// After the end, with a dry tank, a burn starts the craft again. The other answers hide it.
fn wakes_when_dry(s: State<Line>, i: Press, y: Yes, t: Tell) -> State<Line> {
    let mut e = honest(s, i, y, t);
    if s.phase != Phase::Flying && i.burn && !y(s.fuel.minus(n(1))) {
        e.phase = Phase::Flying;
    }
    e
}

/// After the end the explanation goes on, so it no longer adds up.
fn keeps_talking(s: State<Line>, i: Press, y: Yes, t: Tell) -> State<Line> {
    if s.phase != Phase::Flying {
        t(1, G);
    }
    honest(s, i, y, t)
}

/// Sometimes a perfect landing is called a crash: here, whenever the last press was a turn to the left.
fn unfair(s: State<Line>, i: Press, y: Yes, t: Tell) -> State<Line> {
    let mut e = honest(s, i, y, t);
    if ended(&s, &e) && i.turn == Turn::Left {
        e.phase = Phase::Crashed;
    }
    e
}

/// Twenty-three broken worlds.
#[rustfmt::skip]
const RULES: [(&str, Rule); 23] = [
    ("burns on an empty tank", |s, i, y, t| tank(s, i, y, t, |_, _| true)),
    ("an empty tank wraps round to full", |s, i, y, t| tank(s, i, y, t, |s, some| { if !some { s.fuel = n(65_535) } true })),
    ("one unit more push than the table", |s, i, y, t| tank(s, i, y, t, |s, some| { if some { s.vy = s.vy.plus(n(1)) } some })),
    ("gravity stops when the tank is dry", |s, i, y, t| tank(s, i, y, t, |s, some| { if !some { s.vy = s.vy.plus(n(G)) } some })),
    ("turning gives a free push", |s, i, y, t| before(s, i, y, t, |s, i| if i.turn != Turn::None { s.vy = s.vy.plus(n(1)) })),
    ("sideways speed doubles", |s, i, y, t| before(s, i, y, t, |s, _| s.vx = s.vx.plus(s.vx))),
    ("the explanation forgets the engine", |s, i, y, t| honest(s, i, y, &mut |_, g| t(0, g))),
    ("the explanation forgets gravity", |s, i, y, t| honest(s, i, y, &mut |e, _| t(e, 0))),
    ("a landing one unit too fast counts", |s, i, y, t| wider(s, i, y, t, 1)),
    ("the pad is one unit wider", |s, i, y, t| wider(s, i, y, t, 5)),
    ("a tilted landing counts", tilted),
    ("a perfect landing is called a crash", unfair),
    ("every crash is a landing", |s, i, y, t| after(s, i, y, t, |s, _, e| if ended(s, e) { e.phase = Phase::Landed })),
    ("time jumps two ticks", |s, i, y, t| after(s, i, y, t, |s, _, e| if s.phase == Phase::Flying { e.t = e.t.plus(n(1)) })),
    ("the clock runs after the end", |s, i, y, t| after(s, i, y, t, |s, _, e| if s.phase != Phase::Flying { e.t = e.t.plus(n(1)) })),
    ("a press after the end starts again", |s, i, y, t| after(s, i, y, t, |s, i, e| if s.phase != Phase::Flying && i.burn { e.phase = Phase::Flying })),
    ("a dry craft starts again after the end", wakes_when_dry),
    ("the explanation goes on after the end", keeps_talking),
    ("the craft sinks into the ground", |s, i, y, t| after(s, i, y, t, |s, _, e| if ended(s, e) { e.y = s.y.plus(e.vy) })),
    ("a crash throws the craft into the sky", |s, i, y, t| after(s, i, y, t, |s, _, e| if ended(s, e) { e.y = n(1 << 40) })),
    ("a crash in mid-air", |s, i, y, t| after(s, i, y, t, |_, i, e| if e.phase == Phase::Flying && i.turn == Turn::Left { e.phase = Phase::Crashed; e.y = n(0) })),
    ("the tank refills at the end", |s, i, y, t| after(s, i, y, t, |s, _, e| if ended(s, e) { e.fuel = n(FUEL) })),
    ("the craft tilts too far", |s, i, y, t| after(s, i, y, t, |s, i, e| if s.tilt == 6 && i.turn == Turn::Right { e.tilt = 7 })),
];

/// Read a case: these rules, these starts, this proof.
fn verdict(
    rule: Rule,
    begin: Begin,
    last: i64,
    known: &dyn Fn(&State<Line>, Line, Line) -> Facts,
    sums: &Sums,
) -> Verdict {
    read_case(&begin, &rule, last, known, sums)
}

/// Every attack that ran, and every refusal variant the judge returned.
#[derive(Default)]
struct Tally {
    attacks: u32,
    reasons: HashSet<Discriminant<Refusal>>,
}

impl Tally {
    fn refused(&mut self, what: &str, v: Verdict) {
        let Err(reason) = v else {
            panic!("{what} was ACCEPTED: {v:?}");
        };
        self.reasons.insert(discriminant(&reason));
        self.attacks += 1;
    }
}

fn run_start_attacks(tally: &mut Tally) {
    let starts: [(&str, Begin); 4] = [
        ("one start is already over", |k| {
            start(k).map(|s| State {
                phase: if k == 7 { Phase::Landed } else { Phase::Flying },
                ..s
            })
        }),
        ("the tank starts too full", |k| {
            start(k).map(|s| State {
                fuel: n(FUEL + 1),
                ..s
            })
        }),
        ("one start is off the map", |k| {
            start(k).map(|s| State {
                x: n(if k == 63 { 84 * M } else { 20 * M }),
                ..s
            })
        }),
        ("start shifted past end", |k| {
            start(k).map(|mut s| {
                s.t = n(LAST + 1);
                s.vy = s.vy.minus(n((LAST + 1) * G));
                s
            })
        }),
    ];
    for (what, begin) in starts {
        tally.refused(
            &format!("start: {what}"),
            verdict(honest, begin, LAST, &facts, &SUMS),
        );
    }
}

fn run_proof_attacks(tally: &mut Tally) {
    for gone in 0..FACTS {
        let fewer = |s: &State<Line>, sum: Line, e: Line| {
            let mut f = facts(s, sum, e);
            f[gone] = n(0);
            f
        };
        tally.refused(
            &format!("fact {gone} deleted"),
            verdict(honest, start, LAST, &fewer, &SUMS),
        );
    }
    for row in 0..4 {
        for part in 0..3 {
            for by in [-1, 1] {
                let mut bent = SUMS;
                if bent[row].1[part].2 == 0 {
                    continue;
                }
                bent[row].1[part].2 += by;
                tally.refused(
                    &format!("sum for fact {}, part {part}, {by:+}", bent[row].0),
                    verdict(honest, start, LAST, &facts, &bent),
                );
            }
        }
    }
}

fn run_claim_attacks(tally: &mut Tally) {
    tally.refused(
        "claims an earlier end",
        verdict(honest, start, LAST - 1, &facts, &SUMS),
    );
    tally.refused(
        "claims a later end",
        verdict(honest, start, LAST + 1, &facts, &SUMS),
    );
    tally.refused(
        "claims a negative end",
        verdict(honest, start, -1, &facts, &SUMS),
    );
    let too_many: Rule = |mut s, _, y, t| {
        let _ = (0..32).all(|_| y(s.t));
        t(0, G);
        s.t = s.t.plus(n(1));
        s
    };
    tally.refused(
        "asks too many questions",
        verdict(too_many, start, LAST, &facts, &SUMS),
    );
}

#[test]
fn the_shipped_rules_are_accepted() {
    let v = verdict(honest, start, LAST, &facts, &SUMS);
    assert_eq!(v, judge());
    assert_eq!(v, Ok(7_410));
}

#[test]
fn every_attack_is_refused() {
    let mut tally = Tally::default();
    for (what, rule) in RULES {
        tally.refused(
            &format!("rule: {what}"),
            verdict(rule, start, LAST, &facts, &SUMS),
        );
    }
    run_start_attacks(&mut tally);
    run_proof_attacks(&mut tally);
    run_claim_attacks(&mut tally);
    assert_eq!(tally.attacks, 23 + 4 + 15 + 22 + 4);
    assert_eq!(
        tally.reasons.len(),
        14,
        "a refusal variant nobody earned is a refusal variant nobody tested"
    );
}

/// The floor. A world with nothing in it, and a proof with nothing in it, must both fail.
#[test]
fn nothing_is_not_enough() {
    let still: Rule = |s, _, _, _| s;
    assert!(verdict(still, start, LAST, &facts, &SUMS).is_err());
    assert!(verdict(honest, start, LAST, &|_, _, _| [n(0); FACTS], &SUMS).is_err());
}
