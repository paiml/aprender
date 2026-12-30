//! Every check takes a world. It must hold on the real one and fail on the empty one.
extern crate alloc;
use super::pilot::play;
use super::*;

/// The account a step tells, and every question it asks.
type Tell<'a> = &'a mut dyn FnMut(i64, i64);
type Ask<'a> = &'a mut dyn FnMut(i64);
type World = fn(State<i64>, Press, Ask, Tell) -> State<i64>;

fn real(s: State<i64>, i: Press, ask: Ask, tell: Tell) -> State<i64> {
    let yes = &mut |v| {
        ask(v);
        v >= 0
    };
    step(s, i, yes, &mut |e, g| tell(e, g))
}

/// A step that changes nothing.
fn empty(s: State<i64>, _: Press, _: Ask, _: Tell) -> State<i64> {
    s
}

const fn press(burn: bool, turn: Turn) -> Press {
    Press { burn, turn }
}
const COAST: Press = press(false, Turn::None);
const BURN: Press = press(true, Turn::None);

/// A start that exists. It stands before `super::start`, which may refuse.
fn start(k: i64) -> State<i64> {
    super::start(k).expect("a start from 0 to 63")
}

/// One tick without listening.
fn go(w: World, s: State<i64>, i: Press) -> State<i64> {
    w(s, i, &mut |_| {}, &mut |_, _| {})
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
on_both!(every_end_has_its_reason the_end_is_final a_landing_asks_in_order the_fingerprint_never_moves);
on_both!(the_pilot_lands_every_start sixty_four_plays_never_move);
on_both!(only_the_64_starts_begin the_push_table_follows_its_rule);
on_both!(the_fingerprint_repeats_after_64_states);
on_both!(a_landed_craft_stays);
on_both!(noisy_replay_ends_and_covers_all_digits);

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
        s = w(s, BURN, &mut drop, &mut |e, g| {
            given += e;
            taken += g;
        });
    }
    (s.t, s.fuel, taken) == (500, 0, 3_500) && s.vy == given - taken
}

/// Each of the six presses, held from each start. Each of these plays ends within 3175 ticks.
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
                fits && s.phase != Phase::Flying
            })
        })
    })
}

/// A craft one tick above the ground.
fn low(x: i64, vx: i64, vy: i64, tilt: i64) -> State<i64> {
    State {
        x,
        y: 1,
        vx,
        vy,
        tilt,
        ..start(0)
    }
}

/// Every limit from both sides, the ground itself, and which wrong is named when several are.
fn every_end_has_its_reason(w: World) -> bool {
    let (safe, hard) = (7 - SAFE_VY, 6 - SAFE_VY);
    let cases = [
        (PAD.0 - SAFE_VX, SAFE_VX, safe, 0, Because::AllSafe),
        (PAD.1 + SAFE_VX, -SAFE_VX, safe, 0, Because::AllSafe),
        (PAD.0, 0, 6, 0, Because::AllSafe),
        (PAD.0, 0, 7, 0, Because::StillFlying),
        (PAD.0, 0, hard, 0, Because::TooFastDown),
        (0, SAFE_VX + 1, hard, 1, Because::TooFastDown),
        (0, SAFE_VX + 1, safe, 1, Because::TooFastSideways),
        (PAD.1, -SAFE_VX - 1, safe, 0, Because::TooFastSideways),
        (0, 0, safe, 1, Because::Tilted),
        (PAD.0, 0, safe, -1, Because::Tilted),
        (PAD.0 - 1, 0, safe, 0, Because::OffPad),
        (PAD.1 + 1, 0, safe, 0, Because::OffPad),
    ];
    cases.iter().all(|&(x, vx, vy, tilt, because)| {
        let end = go(w, low(x, vx, vy, tilt), COAST);
        let phase = match because {
            Because::StillFlying => Phase::Flying,
            Because::AllSafe => Phase::Landed,
            _ => Phase::Crashed,
        };
        why(&end) == because && end.phase == phase && (end.y == 0) == (phase != Phase::Flying)
    })
}

/// A coasting craft comes down. After that no press moves it, and nothing is told or asked.
fn the_end_is_final(w: World) -> bool {
    let mut s = start(0);
    for _ in 0..1_000 {
        s = go(w, s, COAST);
    }
    let (mut told, mut asked) = (0, 0);
    let turn = press(true, Turn::Right);
    let after = w(s, turn, &mut |_| asked += 1, &mut |_, _| told += 1);
    (s.phase, s.y) == (Phase::Crashed, 0) && after == s && (told, asked) == (0, 0)
}

/// A soft touch-down on the pad. After it no press moves the craft, tick after tick, and nothing is
/// told or asked.
fn a_landed_craft_stays(w: World) -> bool {
    let landed = go(w, low(PAD.0, 0, -100, 0), COAST);
    let mark = fingerprint(0, &landed);
    landed.phase == Phase::Landed
        && [Turn::Left, Turn::None, Turn::Right].iter().all(|&turn| {
            [false, true].iter().all(|&burn| {
                let (mut s, mut told, mut asked) = (landed, 0, 0);
                (0..64).all(|_| {
                    let i = press(burn, turn);
                    s = w(s, i, &mut |_| asked += 1, &mut |_, _| told += 1);
                    s == landed && fingerprint(0, &s) == mark && (told, asked) == (0, 0)
                })
            })
        })
}

/// The questions of a touch-down, in order. A pair stops at its first "no", the three tests do not.
fn a_landing_asks_in_order(w: World) -> bool {
    let asked = |s| {
        let mut q = alloc::vec::Vec::new();
        w(s, COAST, &mut |v| q.push(v), &mut |_, _| {});
        q
    };
    asked(low(PAD.0, 0, -100, 0)) == [-107, 133, 120, 120, 0, 24 * M]
        && asked(low(0, 121, -300, 0)) == [-307, -67, -1, 121 - PAD.0]
}

/// Three held presses, each a whole play of 3175 ticks, and one soft touch-down. Every machine
/// must get these numbers.
fn the_fingerprint_never_moves(w: World) -> bool {
    let play = |k, i| {
        let (mut s, mut h) = (start(k), 0);
        for _ in 0..3_175 {
            s = go(w, s, i);
            h = fingerprint(h, &s);
        }
        h
    };
    let soft = go(w, low(PAD.0, 0, -100, 0), COAST);
    play(0, COAST) == 9_536_877_553_622_689_668
        && play(63, BURN) == 16_351_617_684_925_696_436
        && play(31, press(true, Turn::Right)) == 567_462_038_833_410_585
        && fingerprint(0, &soft) == 17_296_170_468_119_063_043
}

/// From each of the 64 starts the pilot lands, all safe, in time.
fn the_pilot_lands_every_start(w: World) -> bool {
    (0..64).all(|k| {
        play(k, |s, i| go(w, s, i)).is_some_and(|end| {
            end.phase == Phase::Landed && why(&end) == Because::AllSafe && end.t <= 3_175
        })
    })
}

/// One number over every state of the pilot's 64 plays.
fn sixty_four_plays_never_move(w: World) -> bool {
    let mut h = 0;
    for k in 0..64 {
        play(k, |s, i| {
            let next = go(w, s, i);
            h = fingerprint(h, &next);
            next
        });
    }
    h == 1_256_559_200_517_713_651
}

/// A number outside 0 to 63 begins nothing: no state and no play.
fn only_the_64_starts_begin(w: World) -> bool {
    let refused = |&k: &i64| super::start::<i64>(k).is_none() && play(k, |s, _| s).is_none();
    [-1, 64, i64::MIN, i64::MAX].iter().all(refused)
        && [0, 63].iter().all(|&k| go(w, start(k), COAST).t == 1)
}

/// All 8 rows of 13, read through the world, against the rule written beside the table: sines in
/// millionths, forces in hundredths.
fn the_push_table_follows_its_rule(w: World) -> bool {
    const SIN: [i64; 7] = [0, 258_819, 500_000, 707_107, 866_025, 965_926, 1_000_000];
    const FORCE: [i64; 8] = [1_445, 1_525, 1_660, 1_800, 1_930, 2_130, 2_360, 2_630];
    let rounded = |v: i64| (v + 50_000_000) / 100_000_000;
    let rows = FORCE.iter().zip([420, 367, 315, 262, 210, 157, 105, 52]);
    rows.into_iter().all(|(f, fuel)| {
        (-6..=6).all(|tilt: i64| {
            let s = State {
                fuel,
                tilt,
                ..start(0)
            };
            let next = go(w, s, BURN);
            let lean = tilt.unsigned_abs() as usize;
            let side = tilt.signum() * rounded(f * SIN[lean]);
            (next.vx - s.vx, next.vy + 7) == (side, rounded(f * SIN[6 - lean]))
        })
    })
}

/// The limit of the fingerprint, shown openly. These states are no play.
fn the_fingerprint_repeats_after_64_states(w: World) -> bool {
    let a = start(0);
    let b = go(w, a, BURN);
    let chain = |first, last, apart: usize| {
        let between = core::iter::repeat_n(a, apart - 1);
        let states = [first].into_iter().chain(between).chain([last]);
        states.fold(0, |h, s| fingerprint(h, &s))
    };
    chain(a, b, 1) != chain(b, a, 1) && chain(a, b, 64) == chain(b, a, 64)
}

/// 200 deterministic noisy plays cover all 6 base-6 press digits, both landings and crashes,
/// round-trip `press_digit`/`digit_press`, and every play finishes within `LAST` ticks.
fn noisy_replay_ends_and_covers_all_digits(w: World) -> bool {
    let roundtrip = (0u8..6).all(|d| super::pilot::press_digit(super::pilot::digit_press(d)) == d);
    let mut z: u64 = 7;
    let noises = [0u64, 3, 10, 40, 100];
    let mut seen = [false; 6];
    let mut landed = 0u32;
    let mut crashed = 0u32;
    let all_ended = (0u64..200).all(|g| {
        let mut h = 0u64;
        let end = super::pilot::noisy_play(
            (g % 64) as i64,
            noises[(g % 5) as usize],
            &mut z,
            |s, i| go(w, s, i),
            |d, s| {
                seen[d as usize] = true;
                h = fingerprint(h, s);
            },
        );
        match end {
            Some(s) if s.phase == Phase::Landed => {
                landed += 1;
                h != 0
            }
            Some(s) if s.phase == Phase::Crashed => {
                crashed += 1;
                h != 0
            }
            _ => false,
        }
    });
    roundtrip && all_ended && landed > 0 && crashed > 0 && seen.iter().all(|&b| b)
}
