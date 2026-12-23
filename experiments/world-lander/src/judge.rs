//! Our own judge. It knows one idea: true at the start, kept true by every tick, so true for ever.
//! It adds and compares whole numbers. It does nothing else. It trusts no list: every law it names, it derives.
use crate::lander::{
    start, step, Craft, Num, Phase, Press, State, FUEL, G, M, PAD, PRESSES, SAFE_VX, SAFE_VY,
};

/// A number nobody has fixed yet: c0 + c1*t + c2*x + c3*y + c4*vx + c5*vy + c6*fuel + c7*sum + c8*engine.
/// `sum` is 1 + 2 + ... + t. `engine` is all the push told so far. The craft sees neither.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Line([i64; 9]);
const T: usize = 1;
pub const SUM: usize = 7;
pub const ENGINE: usize = 8;

impl Num for Line {
    fn n(k: i64) -> Line {
        Line([k, 0, 0, 0, 0, 0, 0, 0, 0])
    }
    fn plus(mut self, o: Line) -> Line {
        for (a, b) in self.0.iter_mut().zip(o.0) {
            *a = a.checked_add(b).expect("too big");
        }
        self
    }
    fn minus(mut self, o: Line) -> Line {
        for (a, b) in self.0.iter_mut().zip(o.0) {
            *a = a.checked_sub(b).expect("too big");
        }
        self
    }
}

impl Line {
    /// The `k`th unknown, alone.
    pub fn of(k: usize) -> Line {
        let mut c = [0; 9];
        c[k] = 1;
        Line(c)
    }
    pub fn times(mut self, k: i64) -> Line {
        for c in &mut self.0 {
            *c = c.checked_mul(k).expect("too big");
        }
        self
    }
    /// Is this the other line plus a plain number, zero or more?
    fn covers(&self, o: &Line) -> bool {
        self.0[1..] == o.0[1..] && self.0[0] >= o.0[0]
    }
    /// The plain number, when nothing unknown is left. A page uses it to show any case as a sum.
    pub fn plain(&self) -> Option<i64> {
        (self.0[1..] == [0; 8]).then_some(self.0[0])
    }
    /// A plain number, zero or more.
    fn settled(&self) -> bool {
        self.plain().is_some_and(|k| k >= 0)
    }
}

/// Any state at all, at this tilt.
pub fn anything(tilt: i64, phase: Phase) -> State<Line> {
    let v = Line::of;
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

pub const FACTS: usize = 15;
pub type Facts = [Line; FACTS];
/// These two hold only while flying. The other thirteen hold always.
const CEILING: usize = 13;
const ABOVE: usize = 14;

/// THE WHOLE PROOF, part one. Fifteen facts. Each line is zero or more, in every play, at every tick.
#[rustfmt::skip]
pub fn facts(c: &Craft, s: &State<Line>, sum: Line, engine: Line) -> Facts {
    let n = Line::n;
    let burnt = n(FUEL).minus(s.fuel);
    let climb = c.best * FUEL;
    let reach = 160 + climb;
    let told = engine.minus(s.t.times(G));
    [
        s.fuel,                                                            //  0 the tank is never below empty
        burnt,                                                             //  1 nor above full
        s.t,                                                               //  2 time never runs back
        sum,                                                               //  3 nor does the sum of the ticks
        burnt.times(c.best).minus(s.t.times(G)).minus(s.vy),               //  4 climbing is paid for in fuel
        s.vy.plus(s.t.times(G)),                                           //  5 falling is paid for in time
        n(160).plus(burnt.times(c.best)).minus(s.vx),                      //  6 going right is paid for in fuel
        n(160).plus(burnt.times(c.best)).plus(s.vx),                       //  7 so is going left
        s.x.plus(s.t.times(reach)),                                        //  8 not too far left
        n(83 * M).plus(s.t.times(reach)).minus(s.x),                       //  9 not too far right
        told.minus(s.vy),                                                  // 10 the explanation adds up...
        s.vy.minus(told),                                                  // 11 ...from both sides
        s.y,                                                               // 12 never under the ground
        n(150 * M).plus(s.t.times(climb)).minus(sum.times(G)).minus(s.y),  // 13 while flying: gravity wins in the end
        s.y.minus(n(1)),                                                   // 14 while flying: above the ground
    ]
}

/// A known fact, added so many times. `after` means the fact after the tick, already shown.
pub type Part = (bool, usize, i64);
/// Which fact it shows, and its parts. A part of zero times is no part.
pub type Sums = [(usize, [Part; 3]); 4];

/// THE WHOLE PROOF, part two. Four facts need a sum. What is left must be a plain number, zero or more.
pub fn sums(c: &Craft) -> Sums {
    [
        (3, [(false, 3, 1), (true, 2, 1), (true, 0, 0)]),
        (8, [(false, 8, 1), (false, 7, 1), (true, 0, c.best)]),
        (9, [(false, 9, 1), (false, 6, 1), (true, 0, c.best)]),
        (13, [(false, 13, 1), (false, 4, 1), (true, 0, c.best)]),
    ]
}

pub type Yes<'a> = &'a mut dyn FnMut(Line) -> bool;
pub type Tell<'a> = &'a mut dyn FnMut(i64, i64);
pub type Step<'a> = dyn Fn(State<Line>, Press, Yes, Tell) -> State<Line> + 'a;

/// What the judge is asked to read. A test may hand it broken ones.
pub struct Case<'a> {
    pub craft: &'a Craft,
    pub start: &'a dyn Fn(i64) -> State<Line>,
    pub step: &'a Step<'a>,
    pub facts: &'a dyn Fn(&State<Line>, Line, Line) -> Facts,
    pub sums: Sums,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Report {
    pub cases: u32,
    pub sums: u32,
}

/// What broke, which one, and where: the start or the tilt, and the press.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Refusal(pub &'static str, pub usize, pub i64, pub usize);

/// Read the shipped rules of one craft.
pub fn judge(c: &Craft) -> Result<Report, Refusal> {
    read(&Case {
        craft: c,
        start: &start::<Line>,
        step: &|s, i, yes, tell| step(c, s, i, &mut |v| yes(v), &mut |e, g| tell(e, g)),
        facts: &|s, sum, engine| facts(c, s, sum, engine),
        sums: sums(c),
    })
}

/// Every law but the sixth, for every play there can be.
pub fn read(c: &Case) -> Result<Report, Refusal> {
    let mut r = Report::default();
    let twice = (1..6).any(|a| PRESSES[..a].contains(&PRESSES[a]));
    ensure(!twice, Refusal("a press is missing", 0, 0, 0))?;
    at_the_start(c, &mut r)?;
    for tilt in -6..=6 {
        for p in 0..PRESSES.len() {
            let mut path = Path::default();
            loop {
                one_tick(c, tilt, p, &mut path, &mut r)?;
                if !path.next() {
                    break;
                }
            }
            the_end_is_final(c, tilt, p, &mut r)?;
        }
    }
    the_laws(c, &mut r)?;
    Ok(r)
}

/// One: every fact is true at every start.
fn at_the_start(c: &Case, r: &mut Report) -> Result<(), Refusal> {
    let zero = Line::n(0);
    for k in 0..64 {
        let s = (c.start)(k);
        let fresh = s.t == zero && s.tilt == 0 && s.phase == Phase::Flying;
        ensure(fresh, Refusal("a start is not a start", 0, k, 0))?;
        for (f, fact) in (c.facts)(&s, zero, zero).iter().enumerate() {
            r.sums += 1;
            ensure(fact.settled(), Refusal("fact false at the start", f, k, 0))?;
        }
    }
    Ok(())
}

/// Two: every tick keeps every fact true. Any numbers at all, one tilt, one press, one path of answers.
fn one_tick(c: &Case, tilt: i64, p: usize, path: &mut Path, r: &mut Report) -> Result<(), Refusal> {
    let n = Line::n;
    let no = |what, which| Refusal(what, which, tilt, p);
    let before = anything(tilt, Phase::Flying);
    let old = (c.facts)(&before, Line::of(SUM), Line::of(ENGINE));
    let mut known = Known::new(&old);
    let (mut q, mut engine, mut pull) = (0, Line::of(ENGINE), n(0));
    let mut yes = |v: Line| {
        let yes = path.answer(q);
        known.learn(if yes { v } else { n(-1).minus(v) });
        q += 1;
        yes
    };
    let mut tell = |e, g| {
        engine = engine.plus(n(e));
        pull = pull.plus(n(g));
    };
    let new = (c.step)(before, PRESSES[p], &mut yes, &mut tell);
    r.cases += 1;
    let next = before.t.plus(n(1));
    ensure(new.t == next, no("not one tick at a time", 0))?;
    ensure(pull == n(G), no("gravity is told wrong", 0))?;
    ensure(new.tilt.abs() <= 6, no("tilted too far", 0))?;
    let goal = (c.facts)(&new, Line::of(SUM).plus(new.t), engine);
    let flying = new.phase == Phase::Flying;
    for f in 0..if flying { FACTS } else { CEILING } {
        r.sums += 1;
        ensure(kept(c, f, &goal, &old, &known), no("fact not kept", f))?;
    }
    if flying {
        return Ok(());
    }
    // No play ends in the air: the last tick reached the ground, and the craft rests on it.
    let reached = n(0).minus(before.y.plus(new.vy));
    let rests = new.y == n(0) && known.gives(&reached);
    r.sums += 2;
    ensure(rests, no("ends in the air", 4))?;
    let landed = new.phase == Phase::Landed;
    let unfair = if landed {
        no("a landing not earned", 4)
    } else {
        no("a crash without a reason", 9)
    };
    ensure(fair(&new, &known, r), unfair)
}

/// Is fact `f` true after the tick? By its sum, or because it is a known fact and a plain number.
fn kept(c: &Case, f: usize, goal: &Facts, old: &Facts, known: &Known) -> bool {
    let Some((_, why)) = c.sums.iter().find(|s| s.0 == f) else {
        return known.gives(&goal[f]);
    };
    let fair = why
        .iter()
        .all(|&(after, k, times)| times >= 0 && (!after || k < f));
    let left = why.iter().fold(goal[f], |left, &(after, k, times)| {
        left.minus(if after { goal[k] } else { old[k] }.times(times))
    });
    fair && left.settled()
}

/// Law 4: a landing is earned. Law 9: a crash has a reason. A landing asks five things of an upright craft:
/// slow, straight both ways, past the left edge of the pad and before the right.
fn fair(s: &State<Line>, known: &Known, r: &mut Report) -> bool {
    let n = Line::n;
    let must = [
        s.vy.plus(n(SAFE_VY)),
        n(SAFE_VX).minus(s.vx),
        s.vx.plus(n(SAFE_VX)),
        s.x.minus(n(PAD.0)),
        n(PAD.1).minus(s.x),
    ];
    r.sums += must.len() as u32;
    if s.phase == Phase::Landed {
        s.tilt == 0 && must.iter().all(|g| known.gives(g))
    } else {
        s.tilt != 0 || must.iter().any(|&g| known.gives(&n(-1).minus(g)))
    }
}

/// Law 5. The end is final. After it the rules change nothing, ask nothing and tell nothing.
fn the_end_is_final(c: &Case, tilt: i64, p: usize, r: &mut Report) -> Result<(), Refusal> {
    for over in [Phase::Landed, Phase::Crashed] {
        let s = anything(tilt, over);
        let mut noise = 0;
        let mut yes = |_| {
            noise += 1;
            true
        };
        let mut told = 0;
        let same = (c.step)(s, PRESSES[p], &mut yes, &mut |_, _| told += 1) == s;
        r.sums += 1;
        let quiet = noise + told == 0;
        ensure(same && quiet, Refusal("the end is not final", 5, tilt, p))?;
    }
    Ok(())
}

/// Three: the other laws, each derived from the facts. Each row: the law, what it says, and the facts that say it.
fn the_laws(c: &Case, r: &mut Report) -> Result<(), Refusal> {
    let n = Line::n;
    let s = anything(0, Phase::Flying);
    let f = (c.facts)(&s, Line::of(SUM), Line::of(ENGINE));
    let (last, best) = (c.craft.last, c.craft.best);
    let no = |what, law, claim| Refusal(what, law, claim, 0);
    let ends = every_game_ends(&f, last);
    ensure(ends, no("a game may never end", 3, last))?;
    let sooner = every_game_ends(&f, last - 1);
    ensure(!sooner, no("claims a later end than it can show", 3, last))?;
    let table = c.craft.push.iter().flatten();
    let real = table.clone().any(|&(side, up)| side == best || up == best);
    ensure(real, no("claims a push no engine has", 2, best))?;
    let burnt = n(FUEL).minus(s.fuel);
    let paid = n(160).plus(burnt.times(best));
    let told = Line::of(ENGINE).minus(s.t.times(G));
    let left = n(last).minus(s.t);
    let reach = 160 + best * FUEL;
    let wide = n((1 << 31) - 1);
    let full = f[0].times(best);
    #[rustfmt::skip]
    let laws = [
        (1, s.fuel, f[0]),
        (1, burnt, f[1]),
        (2, burnt.times(best).minus(s.t.times(G)).minus(s.vy), f[4]),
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
        (7, wide.minus(s.y), f[CEILING].plus(left.times(best * FUEL)).plus(f[3].times(G))),
        (7, wide.plus(s.y), f[12]),
    ];
    for (law, says, why) in laws {
        r.sums += 1;
        ensure(says.covers(&why), no("law not derived", law, 0))?;
    }
    Ok(())
}

/// Law 3. While flying, the last two facts add up to a number that is zero or more.
/// At tick `last` it is less. So nobody is still flying, and nobody gets past it, one tick at a time.
fn every_game_ends(f: &Facts, last: i64) -> bool {
    let room = f[CEILING].plus(f[ABOVE]).0;
    let ticks: i64 = (1..=last).sum();
    let only_time = room[2..SUM] == [0; 5] && room[ENGINE] == 0;
    only_time && room[0] + room[T] * last + room[SUM] * ticks < 0
}

fn ensure(ok: bool, or: Refusal) -> Result<(), Refusal> {
    if ok {
        Ok(())
    } else {
        Err(or)
    }
}

/// The answers along one path, read as yes or no. The judge walks every path.
#[derive(Default)]
struct Path {
    answers: u32,
    len: u32,
}
impl Path {
    /// The answer to question `q`. A question nobody has met yet starts with yes.
    fn answer(&mut self, q: u32) -> bool {
        if q == self.len {
            self.answers |= 1 << q;
            self.len += 1;
        }
        self.answers >> q & 1 == 1
    }
    /// Turn the last yes into a no. False when every path has been walked.
    fn next(&mut self) -> bool {
        while self.len > 0 && self.answers >> (self.len - 1) & 1 == 0 {
            self.len -= 1;
        }
        if self.len == 0 {
            return false;
        }
        self.answers &= (1 << (self.len - 1)) - 1;
        true
    }
}

/// What is known inside one tick: the old facts, and what the answers taught.
struct Known {
    lines: [Line; FACTS + 16],
    len: usize,
}
impl Known {
    fn new(old: &Facts) -> Known {
        let mut lines = [Line::n(0); FACTS + 16];
        lines[..FACTS].copy_from_slice(old);
        Known { lines, len: FACTS }
    }
    fn learn(&mut self, l: Line) {
        self.lines[self.len] = l;
        self.len += 1;
    }
    /// A plain number, zero or more. Or one known line plus such a number.
    fn gives(&self, goal: &Line) -> bool {
        goal.settled() || self.lines[..self.len].iter().any(|k| goal.covers(k))
    }
}
