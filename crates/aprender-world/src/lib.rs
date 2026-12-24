//! A lunar lander in whole numbers (`contracts/world-lander-v1.yaml`).
//! One metre is 4096, one tick is 1/30 s. No float, no clock, no random call, no allocation.
#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic, clippy::disallowed_types)]

#[cfg(test)]
mod tests;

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
/// Fuel at the start, in ticks of burn.
pub const FUEL: i64 = 420;

/// (sideways, up) by tilt, -6..=6 in steps of 15 degrees. A lighter craft reads a later row,
/// so the push grows from 14 to 26 as the tank empties.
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
}

/// The only way a play begins. There are 64 starts, 0 to 63.
pub fn start<N: Num>(k: i64) -> State<N> {
    State {
        t: N::n(0),
        x: N::n((20 + k) * M),
        y: N::n(150 * M),
        vx: N::n(160 - 2 * k),
        vy: N::n(0),
        fuel: N::n(FUEL),
        tilt: 0,
    }
}

/// The only way the world changes: one tick.
/// `yes(v)` answers "is v zero or more?". `tell` says what the engine gave and gravity took.
pub fn step<N: Num>(
    s: State<N>,
    i: Press,
    yes: &mut impl FnMut(N) -> bool,
    tell: &mut impl FnMut(i64, i64),
) -> State<N> {
    let one = N::n(1);
    let tilt = (s.tilt + i.turn as i64).clamp(-6, 6);
    let burns = i.burn && yes(s.fuel.minus(one));
    let (side, up) = if burns {
        PUSH[row(s.fuel, yes)][(tilt + 6) as usize]
    } else {
        (0, 0)
    };
    tell(up, G);
    let fuel = if burns { s.fuel.minus(one) } else { s.fuel };
    let (vx, vy) = (s.vx.plus(N::n(side)), s.vy.plus(N::n(up)).minus(N::n(G)));
    State {
        t: s.t.plus(one),
        x: s.x.plus(vx),
        y: s.y.plus(vy),
        vx,
        vy,
        fuel,
        tilt,
    }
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
