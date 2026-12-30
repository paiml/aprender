//! A judge (`contracts/world-lander-v1.yaml`). It calls [`step`] with a number nobody has fixed, and
//! walks every tilt, every press and every answer to every question `step` asks.
//! So far it accepts this: one tick of the clock in at most 31 questions. No more (see `one_tick`).
#![allow(clippy::large_types_passed_by_value)] // `step` takes its state by value
use crate::{step, Num, Phase, Press, State, Turn, TILT};

#[cfg(test)]
mod tests;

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
    TooManyQuestions,
}

type Yes<'a> = &'a mut dyn FnMut(Line) -> bool;
type Rule<'a> = &'a dyn Fn(State<Line>, Press, Yes) -> State<Line>;

fn rules(s: State<Line>, i: Press, yes: Yes) -> State<Line> {
    step(s, i, &mut |v| yes(v), &mut |_, _| {})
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
            }
        }
    }
    Ok(cases)
}

fn one_tick(world: Rule, tilt: i64, i: Press, path: &mut Path) -> Result<(), Refusal> {
    let v = |at| Line::at(at, 1);
    let before = State {
        t: v(1),
        x: v(2),
        y: v(3),
        vx: v(4),
        vy: v(5),
        fuel: v(6),
        tilt,
        phase: Phase::Flying,
    };
    let mut q = 0;
    let after = world(before, i, &mut |_| {
        q += 1;
        (q <= 31 && path.answer(q - 1)) || (q > 31 && q % 2 == 0) // no case needs a yes past 31; a wait that asks twice a round never returns
    });
    (q <= 31).then_some(()).ok_or(Refusal::TooManyQuestions)?;
    let tick = v(1).plus(Line::n(1));
    (after.t == tick).then_some(()).ok_or(Refusal::NotOneTick)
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
