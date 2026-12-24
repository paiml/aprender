//! Every check takes a world. It must hold on the real one and fail on the empty one.
use crate::{start, step, Press, State, Turn, FUEL, G, M};

type World = fn(State<i64>, Press, &mut dyn FnMut(i64, i64)) -> State<i64>;

fn real(s: State<i64>, i: Press, tell: &mut dyn FnMut(i64, i64)) -> State<i64> {
    step(s, i, &mut |v| v >= 0, &mut |e, g| tell(e, g))
}

/// A step that changes nothing.
fn empty(s: State<i64>, _: Press, _: &mut dyn FnMut(i64, i64)) -> State<i64> {
    s
}

const fn press(burn: bool, turn: Turn) -> Press {
    Press { burn, turn }
}
const COAST: Press = press(false, Turn::None);
const BURN: Press = press(true, Turn::None);

/// One tick without listening to the account.
fn go(w: World, s: State<i64>, i: Press) -> State<i64> {
    w(s, i, &mut |_, _| {})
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
on_both!(every_start_moves_one_tick gravity_adds_up a_press_turns_and_pushes a_lighter_craft_pushes_harder);
on_both!(a_dry_tank_stays_dry the_account_adds_up no_number_leaves_32_bits);

/// The 64 starts differ in place and sideways speed, and in nothing else.
fn every_start_moves_one_tick(w: World) -> bool {
    (0..64).all(|k| {
        let s = go(w, start(k), COAST);
        let vx = 160 - 2 * k;
        (s.t, s.x, s.y) == (1, (20 + k) * M + vx, 150 * M - 7)
            && (s.vx, s.vy, s.fuel, s.tilt) == (vx, -7, FUEL, 0)
    })
}

fn gravity_adds_up(w: World) -> bool {
    let mut s = start(0);
    for _ in 0..100 {
        s = go(w, s, COAST);
    }
    (s.t, s.x, s.y, s.vy) == (100, 20 * M + 16_000, 150 * M - 35_350, -700)
}

/// The craft turns first and burns at the new tilt. It stops turning at six steps.
fn a_press_turns_and_pushes(w: World) -> bool {
    let s = go(w, start(0), press(true, Turn::Right));
    let mut left = start(0);
    for _ in 0..7 {
        left = go(w, left, press(false, Turn::Left));
    }
    (s.x, s.y, s.vx, s.vy, s.fuel, s.tilt) == (20 * M + 164, 150 * M + 7, 164, 7, FUEL - 1, 1)
        && left.tilt == -6
}

/// The upward push at both sides of each of the seven row borders, and at both ends of the tank.
fn a_lighter_craft_pushes_harder(w: World) -> bool {
    let up = |fuel| go(w, State { fuel, ..start(0) }, BURN).vy + 7;
    let at = [
        420, 368, 367, 316, 315, 263, 262, 211, 210, 158, 157, 106, 105, 53, 52, 1,
    ];
    at.map(up)
        == [
            14, 14, 15, 15, 17, 17, 18, 18, 19, 19, 21, 21, 24, 24, 26, 26,
        ]
}

/// The last unit of fuel burns, so the engine is there. After it only gravity acts.
fn a_dry_tank_stays_dry(w: World) -> bool {
    let last = go(
        w,
        State {
            fuel: 1,
            ..start(0)
        },
        BURN,
    );
    let s = go(w, last, BURN);
    (last.fuel, s.fuel) == (0, 0) && last.vy != -G && s.vy == last.vy - G
}

/// What the engine gave, less what gravity took, is the fall speed. The tank runs dry on the way.
fn the_account_adds_up(w: World) -> bool {
    let (mut s, mut given, mut taken) = (start(0), 0, 0);
    for _ in 0..500 {
        s = w(s, BURN, &mut |e, g| {
            given += e;
            taken += g;
        });
    }
    (s.t, s.fuel, taken) == (500, 0, 3_500) && s.vy == given - taken
}

/// Each of the six presses, held from each start for the longest a play may take, 3175 ticks.
fn no_number_leaves_32_bits(w: World) -> bool {
    let small = |v: i64| i32::try_from(v).is_ok();
    let one = go(w, start(0), BURN);
    let ran = one.fuel < FUEL && one.vy != -G;
    ran && [Turn::Left, Turn::None, Turn::Right].iter().all(|&turn| {
        [false, true].iter().all(|&burn| {
            (0..64).all(|k| {
                let mut s = start(k);
                let fits = (0..3_175).all(|_| {
                    s = go(w, s, press(burn, turn));
                    [s.x, s.y, s.vx, s.vy, s.fuel].iter().all(|&v| small(v))
                });
                fits && s.t == 3_175
            })
        })
    })
}
