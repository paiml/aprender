//! A judge (`contracts/world-lander-v1.yaml`). It calls [`step`] with a number nobody has fixed, and
//! walks every tilt, every press and every answer to every question `step` asks.
//! It checks all 64 starts, the 15 facts + 4 sums, gravity, tilt, one-tick preservation,
//! Laws 4 & 9 (`rests` + `fair`), Law 5 (`the_end_is_final`), and Laws 1/2/3/7/8 (`the_laws`).
#![allow(clippy::large_types_passed_by_value)] // `step` takes its state by value
use crate::{
    start, step, Num, Phase, Press, State, Turn, FUEL, G, M, PAD, PUSH, SAFE_VX, SAFE_VY, TILT,
};

#[cfg(test)]
mod tests;

/// c0 + c1*t + c2*x + c3*y + c4*vx + c5*vy + c6*fuel + c7*sum + c8*engine.
/// One that no longer fits is `None`, which equals or covers no line the judge asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Line(Option<[i64; 9]>);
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
pub const FACTS: usize = 15;
const CEILING: usize = 13;
const ABOVE: usize = 14;
pub const LAST: i64 = 3_175;
pub type Facts = [Line; FACTS];
pub type Sums = [(usize, [(bool, usize, i64); 3]); 4];

/// Fifteen facts: each is zero or more in every play at every tick (13..15 while flying).
#[rustfmt::skip]
pub fn facts(s: &State<Line>, sum: Line, engine: Line) -> Facts {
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
pub const SUMS: Sums = [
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
    EndsInTheAir,
    LandingNotEarned,
    CrashWithoutReason,
    EndNotFinal,
    GameMayNeverEnd,
    LaterEndClaimed,
    LawNotDerived(u8),
}

pub type Yes<'a> = &'a mut dyn FnMut(Line) -> bool;
pub type Tell<'a> = &'a mut dyn FnMut(i64, i64);
pub type Rule<'a> = &'a dyn Fn(State<Line>, Press, Yes, Tell) -> State<Line>;
pub type Start<'a> = &'a dyn Fn(i64) -> Option<State<Line>>;
pub type MakeFacts<'a> = &'a dyn Fn(&State<Line>, Line, Line) -> Facts;

fn rules(s: State<Line>, i: Press, yes: Yes, tell: Tell) -> State<Line> {
    step(s, i, &mut |v| yes(v), &mut |e, g| tell(e, g))
}

/// Reads the rules that fly the craft. Gives the number of cases walked: a case is one tilt,
/// one press and one path of answers.
pub fn judge() -> Result<u32, Refusal> {
    read(&start, &rules)
}

pub fn read(begin: Start, world: Rule) -> Result<u32, Refusal> {
    read_with(begin, world, LAST, &facts)
}

fn read_with(begin: Start, world: Rule, last: i64, make_facts: MakeFacts) -> Result<u32, Refusal> {
    read_case(begin, world, last, make_facts, &SUMS)
}

/// Reads a custom `(start, step, last, facts, sums)` proof case for adversarial testing.
pub fn read_case(
    begin: Start,
    world: Rule,
    last: i64,
    make_facts: MakeFacts,
    sums: &Sums,
) -> Result<u32, Refusal> {
    starts(begin, make_facts)?;
    let mut cases = 0;
    for tilt in -TILT..=TILT {
        for turn in [Turn::Left, Turn::None, Turn::Right] {
            for burn in [false, true] {
                let press = Press { burn, turn };
                let mut path = Path::default();
                loop {
                    one_tick(world, make_facts, sums, tilt, press, &mut path)?;
                    cases += 1;
                    if !path.turn_back() {
                        break;
                    }
                }
                the_end_is_final(world, tilt, press)?;
            }
        }
    }
    the_laws(last, make_facts)?;
    Ok(cases)
}

fn ensure(ok: bool, no: Refusal) -> Result<(), Refusal> {
    ok.then_some(()).ok_or(no)
}

fn starts(begin: Start, make_facts: MakeFacts) -> Result<(), Refusal> {
    ensure(
        begin(-1).is_none() && begin(64).is_none(),
        Refusal::BadStart,
    )?;
    for k in 0..64 {
        let s = begin(k).ok_or(Refusal::BadStart)?;
        ensure(
            s.phase == Phase::Flying && s.tilt == 0 && s.t == Line::n(0),
            Refusal::BadStart,
        )?;
        for (f, fact) in make_facts(&s, Line::n(0), Line::n(0)).iter().enumerate() {
            ensure(fact.settled(), Refusal::FactAtStart(f))?;
        }
    }
    Ok(())
}

fn anything(tilt: i64, phase: Phase) -> State<Line> {
    let v = |at| Line::at(at, 1);
    State {
        t: v(T),
        x: v(2),
        y: v(3),
        vx: v(4),
        vy: v(5),
        fuel: v(6),
        tilt,
        phase,
    }
}

fn one_tick(
    world: Rule,
    make_facts: MakeFacts,
    sums: &Sums,
    tilt: i64,
    i: Press,
    path: &mut Path,
) -> Result<(), Refusal> {
    let before = anything(tilt, Phase::Flying);
    let old = make_facts(&before, Line::at(SUM, 1), Line::at(ENGINE, 1));
    let mut known = Known::new(&old);
    let (mut q, mut engine, mut pull) = (0u32, Line::at(ENGINE, 1), Line::n(0));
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
    ensure(
        after.t == Line::at(T, 1).plus(Line::n(1)),
        Refusal::NotOneTick,
    )?;
    ensure(pull == Line::n(G), Refusal::WrongGravity)?;
    ensure((-TILT..=TILT).contains(&after.tilt), Refusal::TiltedTooFar)?;
    let goal = make_facts(&after, Line::at(SUM, 1).plus(after.t), engine);
    let flying = after.phase == Phase::Flying;
    for f in 0..if flying { FACTS } else { CEILING } {
        ensure(kept(f, &goal, &old, &known, sums), Refusal::FactNotKept(f))?;
    }
    if flying {
        return Ok(());
    }
    ensure(rests(&before, &after, &known), Refusal::EndsInTheAir)?;
    let unfair = if after.phase == Phase::Landed {
        Refusal::LandingNotEarned
    } else {
        Refusal::CrashWithoutReason
    };
    ensure(fair(&after, &known), unfair)
}

/// Ground-contact check on ending ticks: craft rests at y == 0 and crossed/reached ground.
fn rests(before: &State<Line>, after: &State<Line>, known: &Known) -> bool {
    let reached = Line::n(0).minus(before.y.plus(after.vy));
    after.y == Line::n(0) && known.gives(&reached)
}

/// Law 4 (landing earned) & Law 9 (crash has a reason).
fn fair(s: &State<Line>, known: &Known) -> bool {
    let n = Line::n;
    let must = [
        s.vy.plus(n(SAFE_VY)),
        n(SAFE_VX).minus(s.vx),
        s.vx.plus(n(SAFE_VX)),
        s.x.minus(n(PAD.0)),
        n(PAD.1).minus(s.x),
    ];
    if s.phase == Phase::Landed {
        s.tilt == 0 && must.iter().all(|g| known.gives(g))
    } else {
        s.tilt != 0 || must.iter().any(|&g| known.gives(&n(-1).minus(g)))
    }
}

/// Law 5: the end is final. After it, rules change nothing, ask nothing, tell nothing.
fn the_end_is_final(world: Rule, tilt: i64, press: Press) -> Result<(), Refusal> {
    for over in [Phase::Landed, Phase::Crashed] {
        let s = anything(tilt, over);
        let (mut asked, mut told) = (0u32, 0u32);
        let after = world(
            s,
            press,
            &mut |_| {
                asked += 1;
                true
            },
            &mut |_, _| told += 1,
        );
        ensure(after == s && asked == 0 && told == 0, Refusal::EndNotFinal)?;
    }
    Ok(())
}

/// Laws 1, 2, 3, 7, 8 derived from the 15 facts.
fn the_laws(last: i64, make_facts: MakeFacts) -> Result<(), Refusal> {
    let n = Line::n;
    let s = anything(0, Phase::Flying);
    let f = make_facts(&s, Line::at(SUM, 1), Line::at(ENGINE, 1));
    ensure(every_game_ends(&f, last), Refusal::GameMayNeverEnd)?;
    ensure(
        !every_game_ends(&f, last.saturating_sub(1)),
        Refusal::LaterEndClaimed,
    )?;
    let burnt = n(FUEL).minus(s.fuel);
    let paid = n(160).plus(burnt.times(BEST));
    let told = Line::at(ENGINE, 1).minus(s.t.times(G));
    let left = n(last).minus(s.t);
    let reach = 160 + BEST * FUEL;
    let wide = n((1 << 31) - 1);
    let full = f[0].times(BEST);
    #[rustfmt::skip]
    let laws = [
        (1u8, s.fuel, f[0]),
        (1, burnt, f[1]),
        (2, burnt.times(BEST).minus(s.t.times(G)).minus(s.vy), f[4]),
        (2, paid.minus(s.vx), f[6]),
        (2, paid.plus(s.vx), f[7]),
        (8, told.minus(s.vy), f[10]),
        (8, s.vy.minus(told), f[11]),
        (7, wide.minus(s.t), left),
        (7, wide.plus(s.t), f[2]),
        (7, wide.minus(s.fuel), f[1]),
        (7, wide.plus(s.fuel), f[0]),
        (7, wide.minus(s.vx), f[6].plus(full)),
        (7, wide.plus(s.vx), f[7].plus(full)),
        (7, wide.minus(s.vy), f[4].plus(full).plus(f[2].times(G))),
        (7, wide.plus(s.vy), f[5].plus(left.times(G))),
        (7, wide.minus(s.x), f[9].plus(left.times(reach))),
        (7, wide.plus(s.x), f[8].plus(left.times(reach))),
        (7, wide.minus(s.y), f[CEILING].plus(left.times(BEST * FUEL)).plus(f[3].times(G))),
        (7, wide.plus(s.y), f[12]),
    ];
    for (law, says, why) in laws {
        ensure(says.covers(&why), Refusal::LawNotDerived(law))?;
    }
    Ok(())
}

/// Law 3: while flying, `f[CEILING] + f[ABOVE] >= 0`; at tick `last` it is `< 0`.
fn every_game_ends(f: &Facts, last: i64) -> bool {
    let Some(room) = f[CEILING].plus(f[ABOVE]).0 else {
        return false;
    };
    let Some(ticks) = (last >= 0)
        .then(|| last.checked_mul(last.checked_add(1)?).map(|v| v / 2))
        .flatten()
    else {
        return false;
    };
    let only_time = room[2..SUM] == [0; 5] && room[ENGINE] == 0;
    let total = room[T]
        .checked_mul(last)
        .and_then(|a| room[SUM].checked_mul(ticks)?.checked_add(a))
        .and_then(|b| room[0].checked_add(b));
    only_time && matches!(total, Some(v) if v < 0)
}

fn kept(f: usize, goal: &Facts, old: &Facts, known: &Known, sums: &Sums) -> bool {
    let Some((_, why)) = sums.iter().find(|s| s.0 == f) else {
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
