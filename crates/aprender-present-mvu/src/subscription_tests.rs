use super::*;

#[derive(Debug, Clone, PartialEq)]
enum Msg {
    TickA(u64),
    TickB(u64),
    Frame(f64),
}

#[test]
fn event_cx_fifo_and_drain() {
    let mut cx = EventCx::default();
    assert!(cx.take().is_empty());
    cx.emit(1);
    cx.emit(2);
    assert_eq!(cx.take(), vec![1, 2]);
    assert!(cx.take().is_empty());
}

#[test]
fn clock_ignores_nan_inf_backwards_and_zero_interval() {
    let mut clock = SubscriptionClock::new();
    let mut cx = EventCx::new();
    let sub = Subscription::Batch(vec![
        Subscription::None,
        Subscription::EveryMs {
            interval_ms: 0,
            on_tick: Msg::TickA,
        },
        Subscription::EveryMs {
            interval_ms: 100,
            on_tick: Msg::TickA,
        },
        Subscription::SimTick {
            on_frame: Msg::Frame,
        },
    ]);

    // Non-finite timestamps before init are ignored and do not poison clock.
    clock.step(&sub, f64::NAN, &mut cx);
    clock.step(&sub, f64::INFINITY, &mut cx);
    clock.step(&sub, f64::NEG_INFINITY, &mut cx);
    assert!(cx.take().is_empty());

    // First finite tick initializes baseline with dt=0 (no spurious emit).
    clock.step(&sub, 500.0, &mut cx);
    assert!(cx.take().is_empty());

    // Backwards and equal timestamps emit nothing and do not corrupt state.
    clock.step(&sub, 400.0, &mut cx);
    clock.step(&sub, 500.0, &mut cx);
    clock.step(&sub, f64::NAN, &mut cx);
    assert!(cx.take().is_empty());

    // Normal advance fires SimTick(150.0) and EveryMs(100) once at logical 100ms.
    clock.step(&sub, 650.0, &mut cx);
    assert_eq!(cx.take(), vec![Msg::TickA(100), Msg::Frame(150.0)]);
}

#[test]
fn batch_multiple_intervals_and_stall_clamp_stay_bounded_and_recover() {
    let mut clock = SubscriptionClock::new();
    let mut cx = EventCx::new();
    let sub = Subscription::Batch(vec![
        Subscription::EveryMs {
            interval_ms: 100,
            on_tick: Msg::TickA,
        },
        Subscription::EveryMs {
            interval_ms: 250,
            on_tick: Msg::TickB,
        },
        Subscription::SimTick {
            on_frame: Msg::Frame,
        },
    ]);

    clock.step(&sub, 0.0, &mut cx);
    assert!(cx.take().is_empty());

    // 1-hour tab stall clamps dt to MAX_SUBSCRIPTION_STEP_MS (1000ms):
    // TickA fires 10 times (100..=1000), TickB fires 4 times (250..=1000), SimTick(1000.0).
    clock.step(&sub, 3_600_000.0, &mut cx);
    let stalled = cx.take();
    assert_eq!(
        stalled
            .iter()
            .filter(|m| matches!(m, Msg::TickA(_)))
            .count(),
        10
    );
    assert_eq!(
        stalled
            .iter()
            .filter(|m| matches!(m, Msg::TickB(_)))
            .count(),
        4
    );
    assert!(stalled.contains(&Msg::TickA(100)));
    assert!(stalled.contains(&Msg::TickA(1_000)));
    assert!(stalled.contains(&Msg::TickB(250)));
    assert!(stalled.contains(&Msg::TickB(1_000)));
    assert!(stalled.contains(&Msg::Frame(MAX_SUBSCRIPTION_STEP_MS)));

    // Subsequent step after stall continues cleanly (never permanently halted).
    clock.step(&sub, 3_600_100.0, &mut cx);
    assert_eq!(cx.take(), vec![Msg::TickA(1_100), Msg::Frame(100.0)]);
}

#[test]
fn clamp_exact_boundary_plus_one_overflow_and_nested_batch() {
    // Exact boundary dt == 1000.0 and clamp+1 dt == 1001.0 (kills changing MAX or dropping min).
    let mut clock = SubscriptionClock::new();
    let mut cx = EventCx::new();
    let nested = Subscription::Batch(vec![Subscription::Batch(vec![
        Subscription::EveryMs {
            interval_ms: 500,
            on_tick: Msg::TickA,
        },
        Subscription::SimTick {
            on_frame: Msg::Frame,
        },
    ])]);
    clock.step(&nested, 0.0, &mut cx);
    clock.step(&nested, 1_000.0, &mut cx);
    assert_eq!(
        cx.take(),
        vec![Msg::TickA(500), Msg::TickA(1_000), Msg::Frame(1_000.0)]
    );
    // dt == 1001.0 clamps to 1000.0 (not 1001.0).
    clock.step(&nested, 2_001.0, &mut cx);
    assert_eq!(
        cx.take(),
        vec![Msg::TickA(1_500), Msg::TickA(2_000), Msg::Frame(1_000.0)]
    );

    // Huge interval_ms = u64::MAX and extreme finite timestamps (-1e308 -> 1e308) stay safe.
    let mut extreme = SubscriptionClock::new();
    let huge = Subscription::Batch(vec![
        Subscription::EveryMs {
            interval_ms: u64::MAX,
            on_tick: Msg::TickA,
        },
        Subscription::SimTick {
            on_frame: Msg::Frame,
        },
    ]);
    extreme.step(&huge, -1e308, &mut cx);
    extreme.step(&huge, 1e308, &mut cx);
    assert_eq!(cx.take(), vec![Msg::Frame(MAX_SUBSCRIPTION_STEP_MS)]);
}
