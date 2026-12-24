//! Every check takes a world. It must hold on the real one and fail on the empty one.
use crate::{start, step, State, FUEL, M};

type World = fn(State<i64>) -> State<i64>;

fn real(s: State<i64>) -> State<i64> {
    step(s)
}

/// A step that changes nothing.
fn empty(s: State<i64>) -> State<i64> {
    s
}

macro_rules! on_both {
    ($($check:ident)*) => {$(
        mod $check {
            #[test]
            fn real() {
                assert!(super::$check(super::real));
            }
            #[test]
            fn empty() {
                assert!(!super::$check(super::empty));
            }
        }
    )*};
}
on_both!(every_start_moves_one_tick gravity_adds_up);

/// The 64 starts differ in place and sideways speed, and in nothing else.
fn every_start_moves_one_tick(w: World) -> bool {
    (0..64).all(|k| {
        let s = w(start(k));
        let vx = 160 - 2 * k;
        (s.t, s.x, s.y) == (1, (20 + k) * M + vx, 150 * M - 7)
            && (s.vx, s.vy, s.fuel, s.tilt) == (vx, -7, FUEL, 0)
    })
}

fn gravity_adds_up(w: World) -> bool {
    let mut s = start(0);
    for _ in 0..100 {
        s = w(s);
    }
    (s.t, s.x, s.y, s.vy) == (100, 20 * M + 16_000, 150 * M - 35_350, -700)
}
