//! A judge (`contracts/world-lander-v1.yaml`). It calls [`step`] with a number nobody has fixed, and
//! walks every tilt, every press and every answer to every question `step` asks.
//! So far it checks all 64 starts, the 15 facts + 4 sums, gravity, tilt, and one-tick preservation.
#![allow(clippy::large_types_passed_by_value)] // `step` takes its state by value
use crate::{start, step, Num, Phase, Press, State, Turn, FUEL, G, M, PUSH, TILT};

#[cfg(test)]
mod tests;

/// c0 + c1*t + c2*x + c3*y + c4*vx + c5*vy + c6*fuel + c7*sum + c8*engine.
/// One that no longer fits is `None`, which equals or covers no line the judge asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Line(Option<[i64; 9]>);
const T: usize = 1;
const SUM: usize = 7;
const ENGINE: usize = 8;

impl Line {
    /// `k` in place `at`: place 0 is the plain number, the others are the unknowns.
    fn at(at: usize, k: i64) -> Line {
        let mut c = [0; 9];
        c[at] = k;
        Line(Some(c))
    }

    fn join(self, o: Line, with: fn(i64, i64) -> Option<i64>) -> Line {
        let (Some(a), Some(b)) = (self.0, o.0) else {
            return Line(None);
        };
        let mut c = [0; 9];
        let fits = (0..9).all(|k| with(a[k], b[k]).map(|v| c[k] = v).is_some());
        Line(fits.then_some(c))
    }

    fn times(self, k: i64) -> Line {
        let Some(a) = self.0 else { return Line(None) };
        let mut c = [0; 9];
        let fits = (0..9).all(|j| a[j].checked_mul(k).map(|v| c[j] = v).is_some());
        Line(fits.then_some(c))
    }

    /// Is this the other line plus a plain number, zero or more?
    fn covers(&self, o: &Line) -> bool {
        matches!((self.0, o.0), (Some(a), Some(b)) if a[1..] == b[1..] && a[0] >= b[0])
    }

    /// A plain number, zero or more.
    fn settled(&self) -> bool {
        self.covers(&Line::n(0))
    }
}

impl Num for Line {
    fn n(k: i64) -> Line {
        Line::at(0, k)
    }
    fn plus(self, o: Line) -> Line {
        self.join(o, i64::checked_add)
    }
    fn minus(self, o: Line) -> Line {
        self.join(o, i64::checked_sub)
    }
}

/// Strongest push read directly from `PUSH` (last row, upright).
const BEST: i64 = PUSH[PUSH.len() - 1][TILT as usize].1;
const FACTS: usize = 15;
const CEILING: usize = 13;
type Facts = [Line; FACTS];
type Sums = [(usize, [(bool, usize, i64); 3]); 4];

/// Fifteen facts: each is zero or more in every play at every tick (13..15 while flying).
#[rustfmt::skip]
fn facts(s: &State<Line>, sum: Line, engine: Line) -> Facts {
    let n = Line::n;
    let burnt = n(FUEL).minus(s.fuel);
    let climb = BEST * FUEL;
    let reach = 160 + climb;
    let told = engine.minus(s.t.times(G));
    [
        s.fuel,                                                           //  0 tank >= 0
        burnt,                                                            //  1 tank <= full
        s.t,                                                              //  2 time >= 0
        sum,                                                              //  3 sum of ticks >= 0
        burnt.times(BEST).minus(s.t.times(G)).minus(s.vy),                //  4 climb paid in fuel
        s.vy.plus(s.t.times(G)),                                          //  5 fall paid in time
        n(160).plus(burnt.times(BEST)).minus(s.vx),                       //  6 right paid in fuel
        n(160).plus(burnt.times(BEST)).plus(s.vx),                        //  7 left paid in fuel
        s.x.plus(s.t.times(reach)),                                       //  8 not too far left
        n(83 * M).plus(s.t.times(reach)).minus(s.x),                      //  9 not too far right
        told.minus(s.vy),                                                 // 10 account adds up (+)
        s.vy.minus(told),                                                 // 11 account adds up (-)
        s.y,                                                              // 12 never underground
        n(150 * M).plus(s.t.times(climb)).minus(sum.times(G)).minus(s.y), // 13 flying: gravity wins
        s.y.minus(n(1)),                                                  // 14 flying: above ground
    ]
}

/// Four facts need a positive sum of prior/earlier facts; the rest follow from one known line.
#[rustfmt::skip]
const SUMS: Sums = [
    (3, [(false, 3, 1), (true, 2, 1), (true, 0, 0)]),
    (8, [(false, 8, 1), (false, 7, 1), (true, 0, BEST)]),
    (9, [(false, 9, 1), (false, 6, 1), (true, 0, BEST)]),
    (13, [(false, 13, 1), (false, 4, 1), (true, 0, BEST)]),
];

/// Why the judge refuses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Refusal {
    NotOneTick,
    TooManyQuestions,
    BadStart,
    FactAtStart(usize),
    WrongGravity,
    TiltedTooFar,
    FactNotKept(usize),
}

type Yes<'a> = &'a mut dyn FnMut(Line) -> bool;
type Tell<'a> = &'a mut dyn FnMut(i64, i64);
type Rule<'a> = &'a dyn Fn(State<Line>, Press, Yes, Tell) -> State<Line>;
type Start<'a> = &'a dyn Fn(i64) -> Option<State<Line>>;

fn rules(s: State<Line>, i: Press, yes: Yes, tell: Tell) -> State<Line> {
    step(s, i, &mut |v| yes(v), &mut |e, g| tell(e, g))
}

/// Reads the rules that fly the craft. Gives the number of cases walked: a case is one tilt,
/// one press and one path of answers.
pub fn judge() -> Result<u32, Refusal> {
    read(&start, &rules)
}

fn read(begin: Start, world: Rule) -> Result<u32, Refusal> {
    starts(begin)?;
    let mut cases = 0;
    for tilt in -TILT..=TILT {
        for turn in [Turn::Left, Turn::None, Turn::Right] {
            for burn in [false, true] {
                let mut path = Path::default();
                loop {
                    one_tick(world, tilt, Press { burn, turn }, &mut path)?;
                    cases += 1;
                    if !path.turn_back() {
                        break;
                    }
                }
            }
        }
    }
    Ok(cases)
}

fn ensure(ok: bool, no: Refusal) -> Result<(), Refusal> {
    ok.then_some(()).ok_or(no)
}

fn starts(begin: Start) -> Result<(), Refusal> {
    ensure(
        begin(-1).is_none() && begin(64).is_none(),
        Refusal::BadStart,
    )?;
    for k in 0..64 {
        let s = begin(k).ok_or(Refusal::BadStart)?;
        ensure(s.phase == Phase::Flying && s.tilt == 0, Refusal::BadStart)?;
        for (f, fact) in facts(&s, Line::n(0), Line::n(0)).iter().enumerate() {
            ensure(fact.settled(), Refusal::FactAtStart(f))?;
        }
    }
    Ok(())
}

fn one_tick(world: Rule, tilt: i64, i: Press, path: &mut Path) -> Result<(), Refusal> {
    let v = |at| Line::at(at, 1);
    let before = State {
        t: v(T),
        x: v(2),
        y: v(3),
        vx: v(4),
        vy: v(5),
        fuel: v(6),
        tilt,
        phase: Phase::Flying,
    };
    let old = facts(&before, v(SUM), v(ENGINE));
    let mut known = Known::new(&old);
    let (mut q, mut engine, mut pull) = (0u32, v(ENGINE), Line::n(0));
    let after = world(
        before,
        i,
        &mut |val| {
            q = q.saturating_add(1);
            let ans = (q <= 31 && path.answer(q - 1)) || (q > 31 && q % 2 == 0);
            if q <= 31 {
                known.learn(if ans { val } else { Line::n(-1).minus(val) });
            }
            ans
        },
        &mut |e, g| {
            engine = engine.plus(Line::n(e));
            pull = pull.plus(Line::n(g));
        },
    );
    ensure(q <= 31, Refusal::TooManyQuestions)?;
    ensure(after.t == v(T).plus(Line::n(1)), Refusal::NotOneTick)?;
    ensure(pull == Line::n(G), Refusal::WrongGravity)?;
    ensure((-TILT..=TILT).contains(&after.tilt), Refusal::TiltedTooFar)?;
    let goal = facts(&after, v(SUM).plus(after.t), engine);
    let end = if after.phase == Phase::Flying {
        FACTS
    } else {
        CEILING
    };
    for f in 0..end {
        ensure(kept(f, &goal, &old, &known), Refusal::FactNotKept(f))?;
    }
    Ok(())
}

fn kept(f: usize, goal: &Facts, old: &Facts, known: &Known) -> bool {
    let Some((_, why)) = SUMS.iter().find(|s| s.0 == f) else {
        return known.gives(&goal[f]);
    };
    let fair = why
        .iter()
        .all(|&(after, k, times)| times >= 0 && (!after || k < f));
    let left = why.iter().fold(goal[f], |acc, &(after, k, times)| {
        acc.minus((if after { goal[k] } else { old[k] }).times(times))
    });
    fair && left.settled()
}

/// What is known inside one tick: the old facts, and what the answers taught.
struct Known {
    lines: [Line; FACTS + 31],
    len: usize,
}
impl Known {
    fn new(old: &Facts) -> Known {
        let mut lines = [Line::n(0); FACTS + 31];
        lines[..FACTS].copy_from_slice(old);
        Known { lines, len: FACTS }
    }
    fn learn(&mut self, l: Line) {
        self.lines[self.len] = l;
        self.len += 1;
    }
    fn gives(&self, goal: &Line) -> bool {
        goal.settled() || self.lines[..self.len].iter().any(|k| goal.covers(k))
    }
}

/// The answers along one path, one bit a question.
#[derive(Default)]
struct Path {
    answers: u32,
    len: u32,
}

impl Path {
    /// A question not met before starts with yes.
    fn answer(&mut self, q: u32) -> bool {
        if q == self.len {
            self.answers |= 1 << q;
            self.len += 1;
        }
        (self.answers >> q) & 1 == 1
    }

    /// Turns the last yes into a no. False when every path has been walked.
    fn turn_back(&mut self) -> bool {
        while self.len > 0 && (self.answers >> (self.len - 1)) & 1 == 0 {
            self.len -= 1;
        }
        if self.len == 0 {
            return false;
        }
        self.answers &= (1 << (self.len - 1)) - 1;
        true
    }
}
