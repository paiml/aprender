//! The rules. One metre is 4096. One tick is 1/30 s.

/// A whole number the rules may add and subtract. The rules never learn which kind they hold.
pub trait Num: Copy {
    fn n(k: i64) -> Self;
    fn plus(self, o: Self) -> Self;
    fn minus(self, o: Self) -> Self;
}

impl Num for i64 {
    fn n(k: i64) -> i64 {
        k
    }
    fn plus(self, o: i64) -> i64 {
        self + o
    }
    fn minus(self, o: i64) -> i64 {
        self - o
    }
}

pub const M: i64 = 4096;
/// Gravity, per tick per tick: 1.62 m/s2 / 900 * 4096, rounded.
pub const G: i64 = 7;
/// Fuel at the start, in ticks of burn.
pub const FUEL: i64 = 420;
/// A safe touch-down: sideways and downward speed, per tick.
pub const SAFE_VX: i64 = 120;
pub const SAFE_VY: i64 = 240;
/// The pad, left and right edge.
pub const PAD: (i64, i64) = (112 * M, 136 * M);

/// One craft. `best` and `last` are claims. The judge checks that both are exact.
pub struct Craft {
    /// (sideways, up) by tilt, -6..=6 in steps of 15 degrees. A lighter craft reads a later row.
    pub push: &'static [[(i64, i64); 13]],
    /// The strongest push in the table.
    pub best: i64,
    /// The first tick at which nobody can still be flying.
    pub last: i64,
}

/// The simple craft: its push never changes.
#[rustfmt::skip]
pub const SIMPLE: Craft = Craft {
    push: &[[(-19, 0), (-18, 5), (-16, 10), (-13, 13), (-10, 16), (-5, 18), (0, 19), (5, 18), (10, 16), (13, 13), (16, 10), (18, 5), (19, 0)]],
    best: 19,
    last: 2354,
};

/// The real craft: it gets lighter as it burns, so its push grows from 14 to 26. Eight steps, no division.
#[rustfmt::skip]
pub const REAL: Craft = Craft {
    push: &[
        [(-14, 0), (-14, 4), (-13, 7), (-10, 10), (-7, 13), (-4, 14), (0, 14), (4, 14), (7, 13), (10, 10), (13, 7), (14, 4), (14, 0)],
        [(-15, 0), (-15, 4), (-13, 8), (-11, 11), (-8, 13), (-4, 15), (0, 15), (4, 15), (8, 13), (11, 11), (13, 8), (15, 4), (15, 0)],
        [(-17, 0), (-16, 4), (-14, 8), (-12, 12), (-8, 14), (-4, 16), (0, 17), (4, 16), (8, 14), (12, 12), (14, 8), (16, 4), (17, 0)],
        [(-18, 0), (-17, 5), (-16, 9), (-13, 13), (-9, 16), (-5, 17), (0, 18), (5, 17), (9, 16), (13, 13), (16, 9), (17, 5), (18, 0)],
        [(-19, 0), (-19, 5), (-17, 10), (-14, 14), (-10, 17), (-5, 19), (0, 19), (5, 19), (10, 17), (14, 14), (17, 10), (19, 5), (19, 0)],
        [(-21, 0), (-21, 6), (-18, 11), (-15, 15), (-11, 18), (-6, 21), (0, 21), (6, 21), (11, 18), (15, 15), (18, 11), (21, 6), (21, 0)],
        [(-24, 0), (-23, 6), (-20, 12), (-17, 17), (-12, 20), (-6, 23), (0, 24), (6, 23), (12, 20), (17, 17), (20, 12), (23, 6), (24, 0)],
        [(-26, 0), (-25, 7), (-23, 13), (-19, 19), (-13, 23), (-7, 25), (0, 26), (7, 25), (13, 23), (19, 19), (23, 13), (25, 7), (26, 0)],
    ],
    best: 26,
    last: 3175,
};

/// What a player, a script or a pilot may do in one tick. Six presses. There is no seventh: the type says so.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Press {
    pub burn: bool,
    pub turn: Turn,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Turn {
    Left = -1,
    None = 0,
    Right = 1,
}

/// A fourth turn would not compile here. Then `PRESSES`, and so the judge, would need its new presses.
const _: () = match Turn::None {
    Turn::Left | Turn::None | Turn::Right => (),
};

/// The six presses, in the order of their digits 0 to 5.
#[rustfmt::skip]
pub const PRESSES: [Press; 6] = [
    Press { burn: false, turn: Turn::Left },
    Press { burn: false, turn: Turn::None },
    Press { burn: false, turn: Turn::Right },
    Press { burn: true, turn: Turn::Left },
    Press { burn: true, turn: Turn::None },
    Press { burn: true, turn: Turn::Right },
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Flying,
    Landed,
    Crashed,
}

/// The whole state. Nothing else is remembered.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct State<N> {
    pub t: N,
    pub x: N,
    pub y: N,
    pub vx: N,
    pub vy: N,
    pub fuel: N,
    pub tilt: i64,
    pub phase: Phase,
}

/// The only way a play begins. There are 64 starts, 0 to 63.
pub fn start<N: Num>(k: i64) -> State<N> {
    let (x, vx) = (N::n((20 + k) * M), N::n(160 - 2 * k));
    State {
        t: N::n(0),
        x,
        y: N::n(150 * M),
        vx,
        vy: N::n(0),
        fuel: N::n(FUEL),
        tilt: 0,
        phase: Phase::Flying,
    }
}

/// The only way the world changes: one tick.
/// `yes(v)` answers "is v zero or more?". `tell` says what the engine gave and what gravity took.
pub fn step<N: Num>(
    c: &Craft,
    s: State<N>,
    i: Press,
    yes: &mut impl FnMut(N) -> bool,
    tell: &mut impl FnMut(i64, i64),
) -> State<N> {
    if s.phase != Phase::Flying {
        return s;
    }
    let one = N::n(1);
    let tilt = (s.tilt + i.turn as i64).clamp(-6, 6);
    let burns = i.burn && yes(s.fuel.minus(one));
    let (side, up) = if burns {
        c.push[row(c, s.fuel, yes)][(tilt + 6) as usize]
    } else {
        (0, 0)
    };
    tell(up, G);
    let fuel = if burns { s.fuel.minus(one) } else { s.fuel };
    let (vx, vy) = (s.vx.plus(N::n(side)), s.vy.plus(N::n(up)).minus(N::n(G)));
    let (t, x, y) = (s.t.plus(one), s.x.plus(vx), s.y.plus(vy));
    if yes(y.minus(one)) {
        return State {
            t,
            x,
            y,
            vx,
            vy,
            fuel,
            tilt,
            phase: Phase::Flying,
        };
    }
    let slow = yes(vy.plus(N::n(SAFE_VY)));
    let straight = yes(N::n(SAFE_VX).minus(vx)) && yes(vx.plus(N::n(SAFE_VX)));
    let on_pad = yes(x.minus(N::n(PAD.0))) && yes(N::n(PAD.1).minus(x));
    let phase = if slow && straight && tilt == 0 && on_pad {
        Phase::Landed
    } else {
        Phase::Crashed
    };
    State {
        t,
        x,
        y: N::n(0),
        vx,
        vy,
        fuel,
        tilt,
        phase,
    }
}

/// Which row of the push table: the first with enough fuel left.
fn row<N: Num>(c: &Craft, fuel: N, yes: &mut impl FnMut(N) -> bool) -> usize {
    let rows = c.push.len() as i64;
    let mut r = 0;
    while r + 1 < rows && !yes(fuel.minus(N::n(FUEL * (rows - 1 - r) / rows + 1))) {
        r += 1;
    }
    r as usize
}

/// One tick of a real flight.
pub fn fly(c: &Craft, s: State<i64>, i: Press) -> State<i64> {
    step(c, s, i, &mut |v| v >= 0, &mut |_, _| {})
}

/// Why a play ended. The world knows, because its own rules made it happen.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Because {
    StillFlying,
    TooFastDown,
    TooFastSideways,
    Tilted,
    OffPad,
    AllSafe,
}

pub fn why(s: &State<i64>) -> Because {
    if s.phase == Phase::Flying {
        Because::StillFlying
    } else if s.vy < -SAFE_VY {
        Because::TooFastDown
    } else if s.vx.abs() > SAFE_VX {
        Because::TooFastSideways
    } else if s.tilt != 0 {
        Because::Tilted
    } else if s.x < PAD.0 || s.x > PAD.1 {
        Because::OffPad
    } else {
        Because::AllSafe
    }
}

/// FNV-1a over the whole state. One number to compare on every machine.
pub fn hash(s: &State<i64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in [s.t, s.x, s.y, s.vx, s.vy, s.tilt, s.fuel, s.phase as i64] {
        for b in w.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}
