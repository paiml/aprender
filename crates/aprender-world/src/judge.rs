//! A judge (`contracts/world-lander-v1.yaml`). It calls [`step`] with a number nobody has fixed, and
//! walks every tilt, every press and every answer to every question `step` asks.
//! So far it accepts this and no more: a flying tick is one tick of the clock, tells a gravity of 7,
//! leaves the tilt within six steps and asks at most 16 questions; an ended state stays as it is and
//! is asked and told nothing. Nothing yet about the start, the fuel, the ground or the landing.
#![allow(clippy::large_types_passed_by_value)] // `step` takes its state by value
use crate::{step, Num, Phase, Press, State, Turn, G, TILT};

#[cfg(test)]
mod tests;

/// The most questions a flying tick may ask. The rules ask at most 14.
const QUESTIONS: u32 = 16;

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

    fn join(self, o: Line, with: fn(i64, i64) -> Option<i64>) -> Line {
        let (Some(a), Some(b)) = (self.0, o.0) else {
            return Line(None);
        };
        let mut c = [0; 7];
        let fits = (0..7).all(|k| with(a[k], b[k]).map(|v| c[k] = v).is_some());
        Line(fits.then_some(c))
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

/// Why the judge refuses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Refusal {
    NotOneTick,
    GravityToldWrong,
    TiltedTooFar,
    EndNotFinal,
    TooManyQuestions,
}

type Yes<'a> = &'a mut dyn FnMut(Line) -> bool;
type Tell<'a> = &'a mut dyn FnMut(i64, i64);
type Rule<'a> = &'a dyn Fn(State<Line>, Press, Yes, Tell) -> State<Line>;

fn rules(s: State<Line>, i: Press, yes: Yes, tell: Tell) -> State<Line> {
    step(s, i, &mut |v| yes(v), &mut |e, g| tell(e, g))
}

/// Reads the rules that fly the craft. Gives the number of cases walked: a case is one tilt,
/// one press and one path of answers.
pub fn judge() -> Result<u32, Refusal> {
    read(&rules)
}

fn read(world: Rule) -> Result<u32, Refusal> {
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
    ensure(pull == Line::n(G), Refusal::GravityToldWrong)?;
    ensure((-TILT..=TILT).contains(&after.tilt), Refusal::TiltedTooFar)
}

/// An ended state stays as it is. Nothing is asked and nothing is told.
fn the_end_is_final(world: Rule, tilt: i64, i: Press) -> Result<(), Refusal> {
    for over in [Phase::Landed, Phase::Crashed] {
        let s = anything(tilt, over);
        let (mut asked, mut told) = (0, 0);
        let mut yes = |_: Line| {
            count(&mut asked);
            asked % 2 == 0
        };
        let after = world(s, i, &mut yes, &mut |_, _| told += 1);
        ensure(after == s && asked == 0 && told == 0, Refusal::EndNotFinal)?;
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
