//! Break the world, or break the proof. The judge must refuse every one, for both craft.
//! No source is changed and nothing is built twice: the judge is handed a broken case.
use std::cell::Cell;
use std::collections::BTreeSet;
use world_lander::judge::{
    facts, judge, read, sums, Case, Facts, Line, Refusal, Report, Sums, Tell, Yes, FACTS,
};
use world_lander::lander::{
    start, step, Craft, Num, Phase, Press, State, Turn, FUEL, G, M, REAL, SIMPLE,
};

type Begin = fn(i64) -> State<Line>;
type Rule = fn(&Craft, State<Line>, Press, Yes, Tell) -> State<Line>;
type Verdict = Result<Report, Refusal>;

const BOTH: [(&str, &Craft); 2] = [("simple", &SIMPLE), ("real", &REAL)];

fn n(k: i64) -> Line {
    Line::n(k)
}

/// The rules as they ship. Every broken rule below is these, plus one fault.
fn honest(c: &Craft, s: State<Line>, i: Press, yes: Yes, tell: Tell) -> State<Line> {
    step(c, s, i, &mut |v| yes(v), &mut |e, g| tell(e, g))
}

/// Ask about the tank first. Change the state. Then the true rules hear `change`'s answer for the tank.
fn tank(
    c: &Craft,
    mut s: State<Line>,
    i: Press,
    y: Yes,
    t: Tell,
    change: fn(&mut State<Line>, bool) -> bool,
) -> State<Line> {
    if s.phase != Phase::Flying || !i.burn {
        return honest(c, s, i, y, t);
    }
    let some_left = y(s.fuel.minus(n(1)));
    let mut said = Some(change(&mut s, some_left));
    honest(c, s, i, &mut |v| said.take().unwrap_or_else(|| y(v)), t)
}

/// Change the state before a flying tick.
fn before(
    c: &Craft,
    mut s: State<Line>,
    i: Press,
    y: Yes,
    t: Tell,
    change: fn(&mut State<Line>, Press),
) -> State<Line> {
    if s.phase == Phase::Flying {
        change(&mut s, i);
    }
    honest(c, s, i, y, t)
}

/// Change the state after a tick. `change` sees the state before, the press, and the state after.
fn after(
    c: &Craft,
    s: State<Line>,
    i: Press,
    y: Yes,
    t: Tell,
    change: fn(&State<Line>, Press, &mut State<Line>),
) -> State<Line> {
    let mut e = honest(c, s, i, y, t);
    change(&s, i, &mut e);
    e
}

/// At the ground the rules ask five things: slow, not too far right, not too far left, past the left edge, before the right.
/// Ask question `at` (1 to 5) about a number that is one larger.
fn wider(c: &Craft, s: State<Line>, i: Press, y: Yes, t: Tell, at: u32) -> State<Line> {
    let asked = Cell::new(0);
    honest(
        c,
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
fn tilted(c: &Craft, s: State<Line>, i: Press, y: Yes, t: Tell) -> State<Line> {
    let yeses = Cell::new(0);
    let mut e = honest(
        c,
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
fn wakes_when_dry(c: &Craft, s: State<Line>, i: Press, y: Yes, t: Tell) -> State<Line> {
    let mut e = honest(c, s, i, y, t);
    if s.phase != Phase::Flying && i.burn && !y(s.fuel.minus(n(1))) {
        e.phase = Phase::Flying;
    }
    e
}

/// After the end the explanation goes on, so it no longer adds up.
fn keeps_talking(c: &Craft, s: State<Line>, i: Press, y: Yes, t: Tell) -> State<Line> {
    if s.phase != Phase::Flying {
        t(1, G);
    }
    honest(c, s, i, y, t)
}

/// Sometimes a perfect landing is called a crash: here, whenever the last press was a turn to the left.
fn unfair(c: &Craft, s: State<Line>, i: Press, y: Yes, t: Tell) -> State<Line> {
    let mut e = honest(c, s, i, y, t);
    if ended(&s, &e) && i.turn == Turn::Left {
        e.phase = Phase::Crashed;
    }
    e
}

/// Twenty-three broken worlds.
#[rustfmt::skip]
const RULES: [(&str, Rule); 23] = [
    ("burns on an empty tank", |c, s, i, y, t| tank(c, s, i, y, t, |_, _| true)),
    ("an empty tank wraps round to full", |c, s, i, y, t| tank(c, s, i, y, t, |s, some| { if !some { s.fuel = n(65_535) } true })),
    ("one unit more push than the table", |c, s, i, y, t| tank(c, s, i, y, t, |s, some| { if some { s.vy = s.vy.plus(n(1)) } some })),
    ("gravity stops when the tank is dry", |c, s, i, y, t| tank(c, s, i, y, t, |s, some| { if !some { s.vy = s.vy.plus(n(G)) } some })),
    ("turning gives a free push", |c, s, i, y, t| before(c, s, i, y, t, |s, i| if i.turn != Turn::None { s.vy = s.vy.plus(n(1)) })),
    ("sideways speed doubles", |c, s, i, y, t| before(c, s, i, y, t, |s, _| s.vx = s.vx.plus(s.vx))),
    ("the explanation forgets the engine", |c, s, i, y, t| honest(c, s, i, y, &mut |_, g| t(0, g))),
    ("the explanation forgets gravity", |c, s, i, y, t| honest(c, s, i, y, &mut |e, _| t(e, 0))),
    ("a landing one unit too fast counts", |c, s, i, y, t| wider(c, s, i, y, t, 1)),
    ("the pad is one unit wider", |c, s, i, y, t| wider(c, s, i, y, t, 5)),
    ("a tilted landing counts", tilted),
    ("a perfect landing is called a crash", unfair),
    ("every crash is a landing", |c, s, i, y, t| after(c, s, i, y, t, |s, _, e| if ended(s, e) { e.phase = Phase::Landed })),
    ("time jumps two ticks", |c, s, i, y, t| after(c, s, i, y, t, |s, _, e| if s.phase == Phase::Flying { e.t = e.t.plus(n(1)) })),
    ("the clock runs after the end", |c, s, i, y, t| after(c, s, i, y, t, |s, _, e| if s.phase != Phase::Flying { e.t = e.t.plus(n(1)) })),
    ("a press after the end starts again", |c, s, i, y, t| after(c, s, i, y, t, |s, i, e| if s.phase != Phase::Flying && i.burn { e.phase = Phase::Flying })),
    ("a dry craft starts again after the end", wakes_when_dry),
    ("the explanation goes on after the end", keeps_talking),
    ("the craft sinks into the ground", |c, s, i, y, t| after(c, s, i, y, t, |s, _, e| if ended(s, e) { e.y = s.y.plus(e.vy) })),
    ("a crash throws the craft into the sky", |c, s, i, y, t| after(c, s, i, y, t, |s, _, e| if ended(s, e) { e.y = n(1 << 40) })),
    ("a crash in mid-air", |c, s, i, y, t| after(c, s, i, y, t, |_, i, e| if e.phase == Phase::Flying && i.turn == Turn::Left { e.phase = Phase::Crashed; e.y = n(0) })),
    ("the tank refills at the end", |c, s, i, y, t| after(c, s, i, y, t, |s, _, e| if ended(s, e) { e.fuel = n(FUEL) })),
    ("the craft tilts too far", |c, s, i, y, t| after(c, s, i, y, t, |s, i, e| if s.tilt == 6 && i.turn == Turn::Right { e.tilt = 7 })),
];

/// Read a case: these rules, these starts, this proof.
fn verdict(
    c: &Craft,
    rule: Rule,
    begin: Begin,
    known: &dyn Fn(&State<Line>, Line, Line) -> Facts,
    sums: Sums,
) -> Verdict {
    read(&Case {
        craft: c,
        start: &begin,
        step: &|s, i, y, t| rule(c, s, i, y, t),
        facts: known,
        sums,
    })
}

/// Every attack that ran, and every reason the judge gave.
#[derive(Default)]
struct Tally {
    attacks: u32,
    reasons: BTreeSet<&'static str>,
}
impl Tally {
    fn refused(&mut self, what: &str, v: Verdict) {
        println!("{what}: {v:?}");
        let Err(Refusal(reason, ..)) = v else {
            panic!("{what} was ACCEPTED: {v:?}")
        };
        self.reasons.insert(reason);
        self.attacks += 1;
    }
}

#[test]
fn the_shipped_rules_are_accepted() {
    for (name, c) in BOTH {
        let v = verdict(c, honest, start, &|s, sum, e| facts(c, s, sum, e), sums(c));
        assert_eq!(v, judge(c), "{name}");
        assert!(v.is_ok(), "{name}: {v:?}");
    }
}

#[test]
fn every_attack_is_refused() {
    let mut tally = Tally::default();
    for (name, c) in BOTH {
        let true_facts = |s: &State<Line>, sum: Line, e: Line| facts(c, s, sum, e);
        for (what, rule) in RULES {
            tally.refused(
                &format!("{name}, rule: {what}"),
                verdict(c, rule, start, &true_facts, sums(c)),
            );
        }
        let starts: [(&str, Begin); 3] = [
            ("one start is already over", |k| State {
                phase: if k == 7 { Phase::Landed } else { Phase::Flying },
                ..start(k)
            }),
            ("the tank starts too full", |k| State {
                fuel: n(FUEL + 1),
                ..start(k)
            }),
            ("one start is off the map", |k| State {
                x: n(if k == 63 { 84 * M } else { 20 * M }),
                ..start(k)
            }),
        ];
        for (what, begin) in starts {
            tally.refused(
                &format!("{name}, start: {what}"),
                verdict(c, honest, begin, &true_facts, sums(c)),
            );
        }
        for gone in 0..FACTS {
            let fewer = |s: &State<Line>, sum: Line, e: Line| {
                let mut f = facts(c, s, sum, e);
                f[gone] = n(0);
                f
            };
            tally.refused(
                &format!("{name}, fact {gone} deleted"),
                verdict(c, honest, start, &fewer, sums(c)),
            );
        }
        for row in 0..4 {
            for part in 0..3 {
                for by in [-1, 1] {
                    let mut bent = sums(c);
                    if bent[row].1[part].2 == 0 {
                        continue;
                    }
                    bent[row].1[part].2 += by;
                    tally.refused(
                        &format!("{name}, sum for fact {}, part {part}, {by:+}", bent[row].0),
                        verdict(c, honest, start, &true_facts, bent),
                    );
                }
            }
        }
        // A stronger engine flies longer. Give the claim the end that fits it, so only the engine is a lie.
        let fits = (c.last..9_999).find(|&last| {
            !matches!(
                judge(&Craft {
                    push: c.push,
                    best: c.best + 1,
                    last
                }),
                Err(Refusal(_, 3, ..))
            )
        });
        let claims = [
            (
                "claims a stronger engine, and the end to match",
                c.best + 1,
                fits.expect("some end fits"),
            ),
            ("claims a weaker engine", c.best - 1, c.last),
            ("claims a stronger engine", c.best + 1, c.last),
            ("claims an earlier end", c.best, c.last - 1),
            ("claims a later end", c.best, c.last + 1),
        ];
        for (what, best, last) in claims {
            tally.refused(
                &format!("{name} {what}"),
                judge(&Craft {
                    push: c.push,
                    best,
                    last,
                }),
            );
        }
    }
    println!(
        "{} attacks, all refused, for {} reasons",
        tally.attacks,
        tally.reasons.len()
    );
    assert_eq!(tally.attacks, 2 * (23 + 3 + 15 + 22 + 5));
    assert_eq!(
        tally.reasons.len(),
        14,
        "a reason nobody has earned is a reason nobody has tested: {:?}",
        tally.reasons
    );
}

/// The floor. A world with nothing in it, and a proof with nothing in it, must both fail.
#[test]
fn nothing_is_not_enough() {
    for (_, c) in BOTH {
        let still: Rule = |_, s, _, _, _| s;
        assert!(verdict(c, still, start, &|s, sum, e| facts(c, s, sum, e), sums(c)).is_err());
        assert!(verdict(c, honest, start, &|_, _, _| [n(0); FACTS], sums(c)).is_err());
    }
}
