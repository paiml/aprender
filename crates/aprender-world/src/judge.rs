//! A judge (`contracts/world-lander-v1.yaml`). It calls [`step`] with a number nobody has fixed, and
//! walks every tilt, every press and every answer to every question `step` asks.
//! So far it accepts this and no more. Fifteen facts about the clock, the tank, the speeds and the
//! place are true at each of the 64 starts, and four other numbers tried give no start. Its 420 units
//! of fuel, gravity of 7 and best push of 26 are claims of its own: it checks them and does not read
//! them. A flying tick is one tick of the clock, tells that gravity, leaves the tilt within six steps
//! and asks at most 16 questions; an ended state stays as it is and is asked and told nothing.
//! Not yet: that a tick keeps the facts true, anything about the ground or the landing.
#![allow(clippy::large_types_passed_by_value)] // `step` takes its state by value
use crate::{start, step, Num, Phase, Press, State, Turn, M, TILT};

#[cfg(test)]
mod tests;

/// The most questions a flying tick may ask. The rules ask at most 14.
const QUESTIONS: u32 = 16;
/// The judge's own claims: a full tank, gravity, and the most push of one tick in any direction.
const TANK: i64 = 420;
const GRAVITY: i64 = 7;
const BEST: i64 = 26;

/// No tick gets more answers than this: a world that still asks would ask for ever.
const STOP: u32 = 1_000;

/// Counts one question. Past [`STOP`] the judge cannot make the world return, so it panics.
fn count(asked: &mut u32) {
    *asked += 1;
    assert!(*asked <= STOP, "the world asks for ever: the judge stops");
}

/// c0 + c1*t + c2*x + c3*y + c4*vx + c5*vy + c6*fuel. One that no longer fits is `None`,
/// which equals none of the numbers the judge asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Line(Option<[i64; 7]>);

impl Line {
    /// `k` in place `at`: place 0 is the plain number, the others are the unknowns.
    fn at(at: usize, k: i64) -> Line {
        let mut c = [0; 7];
        c[at] = k;
        Line(Some(c))
    }

    fn join(self, o: Line, with: impl Fn(i64, i64) -> Option<i64>) -> Line {
        let (Some(a), Some(b)) = (self.0, o.0) else {
            return Line(None);
        };
        let mut c = [0; 7];
        let fits = (0..7).all(|k| with(a[k], b[k]).map(|v| c[k] = v).is_some());
        Line(fits.then_some(c))
    }

    fn times(self, k: i64) -> Line {
        self.join(self, |a, _| a.checked_mul(k))
    }

    /// Is this the other line plus a plain number, zero or more?
    fn covers(self, o: Line) -> bool {
        let (Some(a), Some(b)) = (self.0, o.0) else {
            return false;
        };
        a[1..] == b[1..] && a[0] >= b[0]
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

const FACTS: usize = 15;
type Facts = [Line; FACTS];

/// Each line is zero or more. 160 is the fastest start sideways, 83 and 150 metres bound the box.
#[rustfmt::skip]
fn facts(s: &State<Line>, sum: Line, engine: Line) -> Facts {
    let n = Line::n;
    let burnt = n(TANK).minus(s.fuel);
    let climb = BEST * TANK;
    let reach = 160 + climb;
    let fall = s.t.times(GRAVITY);
    let told = engine.minus(fall);
    [
        s.fuel,                                      //  0 the tank is never below empty
        burnt,                                       //  1 nor above full
        s.t,                                         //  2 time never runs back
        sum,                                         //  3 nor does the sum of the ticks
        burnt.times(BEST).minus(fall).minus(s.vy),   //  4 climbing is paid for in fuel
        s.vy.plus(fall),                             //  5 falling is paid for in time
        n(160).plus(burnt.times(BEST)).minus(s.vx),  //  6 going right is paid for in fuel
        n(160).plus(burnt.times(BEST)).plus(s.vx),   //  7 so is going left
        s.x.plus(s.t.times(reach)),                  //  8 not too far left
        n(83 * M).plus(s.t.times(reach)).minus(s.x), //  9 not too far right
        told.minus(s.vy),                            // 10 the account adds up...
        s.vy.minus(told),                            // 11 ...from both sides
        s.y,                                         // 12 never under the ground
        n(150 * M).plus(s.t.times(climb)).minus(sum.times(GRAVITY)).minus(s.y), // 13 gravity wins
        s.y.minus(n(1)),                             // 14 above the ground
    ]
}

/// Why the judge refuses. A number is the number of the fact.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Refusal {
    NotAStart,
    FalseAtStart(usize),
    NotOneTick,
    GravityToldWrong,
    TiltedTooFar,
    EndNotFinal,
    TooManyQuestions,
}

type Yes<'a> = &'a mut dyn FnMut(Line) -> bool;
type Tell<'a> = &'a mut dyn FnMut(i64, i64);
type Rule<'a> = &'a dyn Fn(State<Line>, Press, Yes, Tell) -> State<Line>;
type Begin<'a> = &'a dyn Fn(i64) -> Option<State<Line>>;

fn rules(s: State<Line>, i: Press, yes: Yes, tell: Tell) -> State<Line> {
    step(s, i, &mut |v| yes(v), &mut |e, g| tell(e, g))
}

/// Reads the starts and the rules that fly the craft. Gives the number of cases walked: a case is
/// one tilt, one press and one path of answers.
pub fn judge() -> Result<u32, Refusal> {
    read(&rules, &start)
}

fn read(world: Rule, begin: Begin) -> Result<u32, Refusal> {
    at_the_start(begin)?;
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
                the_end_is_final(world, tilt, Press { burn, turn })?;
            }
        }
    }
    Ok(cases)
}

/// Every fact is true at each of the 64 starts. Four other numbers are tried and give no start.
fn at_the_start(begin: Begin) -> Result<(), Refusal> {
    let zero = Line::n(0);
    for k in [-1, 64, i64::MIN, i64::MAX] {
        ensure(begin(k).is_none(), Refusal::NotAStart)?;
    }
    for k in 0..64 {
        let fresh = |s: &State<Line>| s.t == zero && s.tilt == 0 && s.phase == Phase::Flying;
        let s = begin(k).filter(fresh).ok_or(Refusal::NotAStart)?;
        for (f, fact) in facts(&s, zero, zero).into_iter().enumerate() {
            ensure(fact.covers(zero), Refusal::FalseAtStart(f))?;
        }
    }
    Ok(())
}

/// Any state at all, at this tilt and in this phase.
fn anything(tilt: i64, phase: Phase) -> State<Line> {
    let v = |at| Line::at(at, 1);
    State {
        t: v(1),
        x: v(2),
        y: v(3),
        vx: v(4),
        vy: v(5),
        fuel: v(6),
        tilt,
        phase,
    }
}

fn one_tick(world: Rule, tilt: i64, i: Press, path: &mut Path) -> Result<(), Refusal> {
    let before = anything(tilt, Phase::Flying);
    let (mut q, mut pull) = (0, Line::n(0));
    let mut yes = |_: Line| {
        count(&mut q);
        if q <= QUESTIONS {
            path.answer(q - 1)
        } else {
            q % 2 == 0 // both answers come, so a world that asks only its wait returns
        }
    };
    let after = world(before, i, &mut yes, &mut |_, g| {
        pull = pull.plus(Line::n(g))
    });
    ensure(q <= QUESTIONS, Refusal::TooManyQuestions)?;
    let tick = before.t.plus(Line::n(1));
    ensure(after.t == tick, Refusal::NotOneTick)?;
    ensure(pull == Line::n(GRAVITY), Refusal::GravityToldWrong)?;
    ensure((-TILT..=TILT).contains(&after.tilt), Refusal::TiltedTooFar)
}

/// An ended state stays as it is. Nothing is asked and nothing is told.
fn the_end_is_final(world: Rule, tilt: i64, i: Press) -> Result<(), Refusal> {
    for over in [Phase::Landed, Phase::Crashed] {
        let s = anything(tilt, over);
        let (mut asked, mut told) = (0, false);
        let mut yes = |_: Line| {
            count(&mut asked);
            asked % 2 == 0
        };
        let after = world(s, i, &mut yes, &mut |_, _| told = true);
        ensure(after == s && asked == 0 && !told, Refusal::EndNotFinal)?;
    }
    Ok(())
}

fn ensure(ok: bool, or: Refusal) -> Result<(), Refusal> {
    ok.then_some(()).ok_or(or)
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
