//! A lunar lander in whole numbers (`contracts/world-lander-v1.yaml`).
//! One metre is 4096, one tick is 1/30 s. No float, no clock, no random call, no allocation.
#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic, clippy::disallowed_types)]

#[cfg(kani)]
mod kani_proofs;

#[cfg(test)]
#[macro_use]
mod tests;

pub mod judge;
pub mod pilot;

/// A whole number the rules add and subtract without knowing which kind they hold.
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
/// The craft leans at most this many steps to either side.
pub const TILT: i64 = 6;
/// Fuel at the start, in ticks of burn.
pub const FUEL: i64 = 420;
/// The fastest safe touch-down, sideways and downward, per tick.
pub const SAFE_VX: i64 = 120;
pub const SAFE_VY: i64 = 240;
/// The pad, left and right edge.
pub const PAD: (i64, i64) = (112 * M, 136 * M);

/// (sideways, up) by tilt, -6..=6 in steps of 15 degrees. A lighter craft reads a later row,
/// so the push grows from 14 to 26 as the tank empties.
/// The rule, which a test repeats in whole numbers: for a row's force F and a tilt of t steps,
/// (side, up) = (F sin 15t, F cos 15t), each rounded to the nearest whole number.
/// F by row: 14.45, 15.25, 16.6, 18, 19.3, 21.3, 23.6, 26.3.
#[rustfmt::skip]
pub const PUSH: [[(i64, i64); 13]; 8] = [
    [(-14, 0), (-14, 4), (-13, 7), (-10, 10), (-7, 13), (-4, 14), (0, 14), (4, 14), (7, 13), (10, 10), (13, 7), (14, 4), (14, 0)],
    [(-15, 0), (-15, 4), (-13, 8), (-11, 11), (-8, 13), (-4, 15), (0, 15), (4, 15), (8, 13), (11, 11), (13, 8), (15, 4), (15, 0)],
    [(-17, 0), (-16, 4), (-14, 8), (-12, 12), (-8, 14), (-4, 16), (0, 17), (4, 16), (8, 14), (12, 12), (14, 8), (16, 4), (17, 0)],
    [(-18, 0), (-17, 5), (-16, 9), (-13, 13), (-9, 16), (-5, 17), (0, 18), (5, 17), (9, 16), (13, 13), (16, 9), (17, 5), (18, 0)],
    [(-19, 0), (-19, 5), (-17, 10), (-14, 14), (-10, 17), (-5, 19), (0, 19), (5, 19), (10, 17), (14, 14), (17, 10), (19, 5), (19, 0)],
    [(-21, 0), (-21, 6), (-18, 11), (-15, 15), (-11, 18), (-6, 21), (0, 21), (6, 21), (11, 18), (15, 15), (18, 11), (21, 6), (21, 0)],
    [(-24, 0), (-23, 6), (-20, 12), (-17, 17), (-12, 20), (-6, 23), (0, 24), (6, 23), (12, 20), (17, 17), (20, 12), (23, 6), (24, 0)],
    [(-26, 0), (-25, 7), (-23, 13), (-19, 19), (-13, 23), (-7, 25), (0, 26), (7, 25), (13, 23), (19, 19), (23, 13), (25, 7), (26, 0)],
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Turn {
    Left = -1,
    None = 0,
    Right = 1,
}

/// All a player, a script or a pilot may do in one tick.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Press {
    pub burn: bool,
    pub turn: Turn,
}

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

/// The only way a play begins. There are 64 starts, 0 to 63; any other number gives none.
pub fn start<N: Num>(k: i64) -> Option<State<N>> {
    (0..=63).contains(&k).then(|| State {
        t: N::n(0),
        x: N::n((20 + k) * M),
        y: N::n(150 * M),
        vx: N::n(160 - 2 * k),
        vy: N::n(0),
        fuel: N::n(FUEL),
        tilt: 0,
        phase: Phase::Flying,
    })
}

/// The only way the world changes: one tick.
/// `yes(v)` answers "is v zero or more?". `tell` says what the engine gave and gravity took.
pub fn step<N: Num>(
    s: State<N>,
    i: Press,
    yes: &mut impl FnMut(N) -> bool,
    tell: &mut impl FnMut(i64, i64),
) -> State<N> {
    if s.phase != Phase::Flying {
        return s;
    }
    let one = N::n(1);
    let tilt = (s.tilt + i.turn as i64).clamp(-TILT, TILT);
    let burns = i.burn && yes(s.fuel.minus(one));
    let (side, up) = if burns {
        PUSH[row(s.fuel, yes)][(tilt + TILT) as usize]
    } else {
        (0, 0)
    };
    tell(up, G);
    let fuel = if burns { s.fuel.minus(one) } else { s.fuel };
    let (vx, vy) = (s.vx.plus(N::n(side)), s.vy.plus(N::n(up)).minus(N::n(G)));
    let mut next = State {
        t: s.t.plus(one),
        x: s.x.plus(vx),
        y: s.y.plus(vy),
        vx,
        vy,
        fuel,
        tilt,
        phase: Phase::Flying,
    };
    if !yes(next.y.minus(one)) {
        next.phase = match touch_down(&next, yes) {
            Because::AllSafe => Phase::Landed,
            _ => Phase::Crashed,
        };
        next.y = N::n(0);
    }
    next
}

/// Which row of the push table: the first with enough fuel left.
fn row<N: Num>(fuel: N, yes: &mut impl FnMut(N) -> bool) -> usize {
    let rows = PUSH.len() as i64;
    let mut r = 0;
    while r + 1 < rows && !yes(fuel.minus(N::n(FUEL * (rows - 1 - r) / rows + 1))) {
        r += 1;
    }
    r as usize
}

/// Why a play ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Because {
    StillFlying,
    TooFastDown,
    TooFastSideways,
    Tilted,
    OffPad,
    AllSafe,
}

/// The questions of a touch-down, for `step` and `why` alike: all three tests are asked, and the
/// first that failed gives the reason.
fn touch_down<N: Num>(s: &State<N>, yes: &mut impl FnMut(N) -> bool) -> Because {
    let slow = yes(s.vy.plus(N::n(SAFE_VY)));
    let straight = yes(N::n(SAFE_VX).minus(s.vx)) && yes(s.vx.plus(N::n(SAFE_VX)));
    let on_pad = yes(s.x.minus(N::n(PAD.0))) && yes(N::n(PAD.1).minus(s.x));
    if !slow {
        Because::TooFastDown
    } else if !straight {
        Because::TooFastSideways
    } else if s.tilt != 0 {
        Because::Tilted
    } else if !on_pad {
        Because::OffPad
    } else {
        Because::AllSafe
    }
}

/// The reason for an ending, read from the state the rules left behind.
pub fn why(s: &State<i64>) -> Because {
    match s.phase {
        Phase::Flying => Because::StillFlying,
        _ => touch_down(s, &mut |v| v >= 0),
    }
}

/// The fingerprint of a play: begin with 0 and pass in the state after every tick.
/// FNV-1a over the eight whole numbers of the state, low byte first, chained by a turn of 5 bits.
/// It compares machines and is no seal: the turn comes round after 64 states, so two states
/// 64 places apart can change places unseen.
pub fn fingerprint(so_far: u64, s: &State<i64>) -> u64 {
    let words = [s.t, s.x, s.y, s.vx, s.vy, s.tilt, s.fuel, s.phase as i64];
    let bytes = words.iter().flat_map(|w| w.to_le_bytes());
    so_far.rotate_left(5)
        ^ bytes.fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
}
