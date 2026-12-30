//! A judge (`contracts/world-lander-v1.yaml`). It calls [`step`] with a number nobody has fixed, and
//! walks every tilt, every press and every answer to every question `step` asks.
//! Checks all 64 starts, Law 5 finality, one tick, gravity, tilt bound, and the 15 facts / 4 sums.
#![allow(clippy::large_types_passed_by_value)] // `step` takes its state by value
use crate::{start, step, Num, Phase, Press, State, Turn, FUEL, G, M, TILT};

#[cfg(test)]
mod tests;

const T: usize = 1;
const SUM: usize = 7;
const ENGINE: usize = 8;
const BEST: i64 = 26;
const FACTS: usize = 15;
const CEILING: usize = 13;

/// c0 + c1*t + c2*x + c3*y + c4*vx + c5*vy + c6*fuel + c7*sum + c8*engine.
/// One that no longer fits is `None`, which covers nothing and equals none of the numbers the judge asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Line(Option<[i64; 9]>);

#[rustfmt::skip]
impl Line {
    fn at(at: usize, k: i64) -> Line { let mut c = [0; 9]; c[at] = k; Line(Some(c)) }
    fn join(self, o: Line, with: fn(i64, i64) -> Option<i64>) -> Line {
        let (Some(a), Some(b)) = (self.0, o.0) else { return Line(None); };
        let mut c = [0; 9];
        Line((0..9).all(|k| with(a[k], b[k]).map(|v| c[k] = v).is_some()).then_some(c))
    }
    fn times(self, k: i64) -> Line {
        let Some(a) = self.0 else { return Line(None); };
        let mut c = [0; 9];
        Line((0..9).all(|j| a[j].checked_mul(k).map(|v| c[j] = v).is_some()).then_some(c))
    }
    /// Is `self` equal to `o` plus a plain number, zero or more?
    fn covers(&self, o: &Line) -> bool { matches!((self.0, o.0), (Some(a), Some(b)) if a[1..] == b[1..] && a[0] >= b[0]) }
    fn settled(&self) -> bool { self.covers(&Line::n(0)) }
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

/// Why the judge refuses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Refusal {
    NotOneTick,
    TooManyQuestions,
    BadStart,
    EndNotFinal,
    WrongGravity,
    TiltedTooFar,
    FactNotKept(usize),
}

type Yes<'a> = &'a mut dyn FnMut(Line) -> bool;
type Tell<'a> = &'a mut dyn FnMut(i64, i64);
type Rule<'a> = &'a dyn Fn(State<Line>, Press, Yes, Tell) -> State<Line>;
type StartFn<'a> = &'a dyn Fn(i64) -> Option<State<Line>>;

fn rules(s: State<Line>, i: Press, yes: Yes, tell: Tell) -> State<Line> {
    step(s, i, &mut |v| yes(v), &mut |e, g| tell(e, g))
}

#[rustfmt::skip]
fn anything(tilt: i64, phase: Phase) -> State<Line> {
    let v = |at| Line::at(at, 1);
    State { t: v(T), x: v(2), y: v(3), vx: v(4), vy: v(5), fuel: v(6), tilt, phase }
}

/// Fifteen facts, each zero or more in every play at every tick. The last two hold while flying.
#[rustfmt::skip]
fn facts(s: &State<Line>, sum: Line, engine: Line) -> [Line; FACTS] {
    let n = Line::n;
    let (burnt, climb, told) = (n(FUEL).minus(s.fuel), BEST * FUEL, engine.minus(s.t.times(G)));
    let reach = 160 + climb;
    [
        s.fuel, burnt, s.t, sum,
        burnt.times(BEST).minus(s.t.times(G)).minus(s.vy),
        s.vy.plus(s.t.times(G)),
        n(160).plus(burnt.times(BEST)).minus(s.vx),
        n(160).plus(burnt.times(BEST)).plus(s.vx),
        s.x.plus(s.t.times(reach)),
        n(83 * M).plus(s.t.times(reach)).minus(s.x),
        told.minus(s.vy), s.vy.minus(told), s.y,
        n(150 * M).plus(s.t.times(climb)).minus(sum.times(G)).minus(s.y),
        s.y.minus(n(1)),
    ]
}

const SUMS: [(usize, [(bool, usize, i64); 3]); 4] = [
    (3, [(false, 3, 1), (true, 2, 1), (true, 0, 0)]),
    (8, [(false, 8, 1), (false, 7, 1), (true, 0, BEST)]),
    (9, [(false, 9, 1), (false, 6, 1), (true, 0, BEST)]),
    (13, [(false, 13, 1), (false, 4, 1), (true, 0, BEST)]),
];

/// Reads the rules that fly the craft. Gives the number of cases walked: a case is one tilt,
/// one press and one path of answers.
pub fn judge() -> Result<u32, Refusal> {
    read(&rules)
}

fn read(world: Rule) -> Result<u32, Refusal> {
    read_with(&start::<Line>, world)
}

fn read_with(start_fn: StartFn, world: Rule) -> Result<u32, Refusal> {
    at_the_start(start_fn)?;
    let mut cases = 0;
    for tilt in -TILT..=TILT {
        for turn in [Turn::Left, Turn::None, Turn::Right] {
            for burn in [false, true] {
                let i = Press { burn, turn };
                let mut path = Path::default();
                loop {
                    one_tick(world, tilt, i, &mut path)?;
                    cases += 1;
                    if !path.turn_back() {
                        break;
                    }
                }
                the_end_is_final(world, tilt, i)?;
            }
        }
    }
    Ok(cases)
}

fn at_the_start(start_fn: StartFn) -> Result<(), Refusal> {
    let z = Line::n(0);
    for k in 0..64 {
        let s = start_fn(k).ok_or(Refusal::BadStart)?;
        let fresh = s.t == z && s.tilt == 0 && s.phase == Phase::Flying;
        (fresh && facts(&s, z, z).iter().all(Line::settled))
            .then_some(())
            .ok_or(Refusal::BadStart)?;
    }
    Ok(())
}

#[rustfmt::skip]
fn the_end_is_final(world: Rule, tilt: i64, i: Press) -> Result<(), Refusal> {
    for over in [Phase::Landed, Phase::Crashed] {
        let s = anything(tilt, over);
        let (mut asks, mut tells) = (0, 0);
        let same = world(s, i, &mut |_| { asks += 1; true }, &mut |_, _| tells += 1) == s;
        (same && asks == 0 && tells == 0).then_some(()).ok_or(Refusal::EndNotFinal)?;
    }
    Ok(())
}

#[rustfmt::skip]
fn one_tick(world: Rule, tilt: i64, i: Press, path: &mut Path) -> Result<(), Refusal> {
    let before = anything(tilt, Phase::Flying);
    let old = facts(&before, Line::at(SUM, 1), Line::at(ENGINE, 1));
    let mut known = Known::new(&old);
    let (mut q, mut engine, mut pull) = (0, Line::at(ENGINE, 1), Line::n(0));
    let after = world(before, i, &mut |v| {
        q += 1;
        let ans = (q <= 31 && path.answer(q - 1)) || (q > 31 && q % 2 == 0);
        if q <= 31 { known.learn(if ans { v } else { Line::n(-1).minus(v) }); }
        ans
    }, &mut |e, g| { engine = engine.plus(Line::n(e)); pull = pull.plus(Line::n(g)); });
    (q <= 31).then_some(()).ok_or(Refusal::TooManyQuestions)?;
    (after.t == before.t.plus(Line::n(1))).then_some(()).ok_or(Refusal::NotOneTick)?;
    (pull == Line::n(G)).then_some(()).ok_or(Refusal::WrongGravity)?;
    (-TILT..=TILT).contains(&after.tilt).then_some(()).ok_or(Refusal::TiltedTooFar)?;
    let goal = facts(&after, Line::at(SUM, 1).plus(after.t), engine);
    let limit = if after.phase == Phase::Flying { FACTS } else { CEILING };
    for f in 0..limit {
        kept(f, &goal, &old, &known).then_some(()).ok_or(Refusal::FactNotKept(f))?;
    }
    Ok(())
}

#[rustfmt::skip]
fn kept(f: usize, goal: &[Line; FACTS], old: &[Line; FACTS], known: &Known) -> bool {
    let Some((_, parts)) = SUMS.iter().find(|s| s.0 == f) else { return known.gives(&goal[f]); };
    parts.iter().fold(goal[f], |acc, &(after, k, times)| {
        acc.minus(if after { goal[k] } else { old[k] }.times(times))
    }).settled()
}

struct Known {
    lines: [Line; FACTS + 31],
    len: usize,
}

#[rustfmt::skip]
impl Known {
    fn new(old: &[Line; FACTS]) -> Self {
        let mut lines = [Line::n(0); FACTS + 31];
        lines[..FACTS].copy_from_slice(old);
        Self { lines, len: FACTS }
    }
    fn learn(&mut self, l: Line) { self.lines[self.len] = l; self.len += 1; }
    fn gives(&self, goal: &Line) -> bool { goal.settled() || self.lines[..self.len].iter().any(|k| goal.covers(k)) }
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
