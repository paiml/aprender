use super::*;
use crate::state::{Command, State, Store};
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

#[derive(Debug, Clone, PartialEq)]
enum TestMsg {
    Tick(u64),
    Frame(f64),
}

#[derive(Clone, Default, Serialize, Deserialize)]
struct TickerState {
    ticks: Vec<u64>,
    frames: Vec<f64>,
    running: bool,
    bad_zero_period: bool,
}

impl State for TickerState {
    type Message = TestMsg;

    fn update(&mut self, msg: Self::Message) -> Command<Self::Message> {
        match msg {
            TestMsg::Tick(ts) => self.ticks.push(ts),
            TestMsg::Frame(ts) => self.frames.push(ts),
        }
        Command::None
    }

    fn subscriptions(&self) -> Subscription<Self::Message> {
        if self.bad_zero_period {
            return Subscription::batch([
                Subscription::animation_frame(1, TestMsg::Frame),
                Subscription::Interval {
                    id: 2,
                    period_ms: 0,
                    on_tick: TestMsg::Tick,
                },
            ]);
        }
        if !self.running {
            return Subscription::None;
        }
        Subscription::batch([
            Subscription::interval(10, 50, TestMsg::Tick).expect("valid interval"),
            Subscription::animation_frame(20, TestMsg::Frame),
        ])
    }
}

#[test]
fn interval_rejects_zero_period_both_in_constructor_and_direct_variant() {
    assert_eq!(
        Subscription::interval(1, 0, TestMsg::Tick),
        Err("period_ms must be > 0")
    );
    let direct = Subscription::Interval {
        id: 1,
        period_ms: 0,
        on_tick: TestMsg::Tick,
    };
    assert_eq!(
        direct.collect_messages(0, 100, None),
        Err("period_ms must be > 0")
    );
}

#[test]
fn collect_messages_enforces_monotonic_time_and_frame_timestamp_validity() {
    let sub = Subscription::animation_frame(1, TestMsg::Frame);
    assert_eq!(
        sub.collect_messages(100, 99, Some(16.0)),
        Err("monotonic time violation")
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.001] {
        assert_eq!(
            sub.collect_messages(0, 16, Some(bad)),
            Err("invalid frame timestamp")
        );
    }
    assert_eq!(
        sub.collect_messages(0, 0, Some(0.0)).expect("zero frame"),
        vec![TestMsg::Frame(0.0)]
    );
    assert_eq!(sub.collect_messages(0, 16, None).expect("no frame"), vec![]);
}

#[test]
fn interval_boundaries_overflow_safety_and_burst_cap() {
    let sub = Subscription::interval(7, 50, TestMsg::Tick).expect("50ms");
    assert_eq!(sub.collect_messages(0, 0, None).expect("same ts"), vec![]);
    assert_eq!(
        sub.collect_messages(0, 49, None).expect("before first"),
        vec![]
    );
    assert_eq!(
        sub.collect_messages(0, 50, None).expect("exact first"),
        vec![TestMsg::Tick(50)]
    );
    assert_eq!(
        sub.collect_messages(0, 100, None).expect("two ticks"),
        vec![TestMsg::Tick(50), TestMsg::Tick(100)]
    );
    assert_eq!(
        sub.collect_messages(50, 99, None).expect("between ticks"),
        vec![]
    );
    assert_eq!(
        sub.collect_messages(50, 100, None).expect("next tick"),
        vec![TestMsg::Tick(100)]
    );

    let one_ms = Subscription::interval(8, 1, TestMsg::Tick).expect("1ms");
    assert_eq!(
        one_ms
            .collect_messages(u64::MAX, u64::MAX, None)
            .expect("u64::MAX no overflow"),
        vec![]
    );
    let exact_cap = one_ms
        .collect_messages(0, MAX_TICKS_PER_STEP, None)
        .expect("exact cap accepted");
    assert_eq!(exact_cap.len(), MAX_TICKS_PER_STEP as usize);
    assert_eq!(exact_cap.first(), Some(&TestMsg::Tick(1)));
    assert_eq!(exact_cap.last(), Some(&TestMsg::Tick(MAX_TICKS_PER_STEP)));
    assert_eq!(
        one_ms.collect_messages(0, MAX_TICKS_PER_STEP + 1, None),
        Err("tick burst exceeds cap")
    );
}

#[test]
fn batch_flattens_none_singletons_and_nested_batches() {
    assert_eq!(
        Subscription::<TestMsg>::batch([Subscription::None, Subscription::None]),
        Subscription::None
    );
    let f = Subscription::animation_frame(1, TestMsg::Frame);
    assert_eq!(Subscription::batch([Subscription::None, f.clone()]), f);
    let nested = Subscription::batch([
        Subscription::batch([Subscription::interval(1, 10, TestMsg::Tick).expect("10ms")]),
        Subscription::animation_frame(2, TestMsg::Frame),
    ]);
    assert_eq!(
        nested.collect_messages(0, 20, Some(16.5)).expect("nested"),
        vec![TestMsg::Tick(10), TestMsg::Tick(20), TestMsg::Frame(16.5)]
    );
}

#[test]
fn store_step_subscriptions_dispatches_notifies_and_rolls_back_on_error() {
    let mut store = Store::new(TickerState {
        running: true,
        ..TickerState::default()
    });
    let notified = Arc::new(AtomicUsize::new(0));
    let n = Arc::clone(&notified);
    store.subscribe(move |_| {
        n.fetch_add(1, Ordering::SeqCst);
    });

    let cmds = store
        .step_subscriptions(0, 100, Some(16.0))
        .expect("step ok");
    assert_eq!(cmds.len(), 3);
    assert_eq!(store.state().ticks, vec![50, 100]);
    assert_eq!(store.state().frames, vec![16.0]);
    assert_eq!(notified.load(Ordering::SeqCst), 3);

    // Atomic fail-closed: invalid batch does NOT dispatch earlier AnimationFrame.
    let mut bad_store = Store::new(TickerState {
        bad_zero_period: true,
        ..TickerState::default()
    });
    assert_eq!(
        bad_store.step_subscriptions(0, 100, Some(16.0)).err(),
        Some("period_ms must be > 0")
    );
    assert!(bad_store.state().frames.is_empty());
    assert!(bad_store.state().ticks.is_empty());
}
