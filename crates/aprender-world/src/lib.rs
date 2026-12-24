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
pub fn step<N: Num>(s: State<N>) -> State<N> {
    let vy = s.vy.minus(N::n(G));
    State {
        t: s.t.plus(N::n(1)),
        x: s.x.plus(s.vx),
        y: s.y.plus(vy),
        vy,
        ..s
    }
}
