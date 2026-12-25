//! Subscriptions drive a `Store` and its command executor.

use presentar_core::{default_executor, Command, Router, State, Store, Subscription};
use serde::{Deserialize, Serialize};

#[derive(Clone, Default, Serialize, Deserialize)]
struct TimerApp {
    ticks: u64,
    frames: u64,
    total_dt_ms: f64,
    active: bool,
}

enum TimerMsg {
    Tick(u64),
    Frame(f64),
}

impl State for TimerApp {
    type Message = TimerMsg;

    fn update(&mut self, msg: Self::Message) -> Command<Self::Message> {
        match msg {
            TimerMsg::Tick(t) => {
                self.ticks += 1;
                Command::Navigate {
                    route: format!("/tick/{t}"),
                }
            }
            TimerMsg::Frame(dt) => {
                self.frames += 1;
                self.total_dt_ms += dt;
                Command::None
            }
        }
    }

    fn subscriptions(&self) -> Subscription<Self::Message> {
        if !self.active {
            return Subscription::None;
        }
        Subscription::Batch(vec![
            Subscription::EveryMs {
                interval_ms: 50,
                on_tick: TimerMsg::Tick,
            },
            Subscription::SimTick {
                on_frame: TimerMsg::Frame,
            },
        ])
    }
}

#[test]
fn store_and_command_executor_drive_typed_subscriptions_end_to_end() {
    let executor = default_executor();
    let mut store = Store::new(TimerApp {
        ticks: 0,
        frames: 0,
        total_dt_ms: 0.0,
        active: true,
    });

    // Baseline tick at t=0.
    assert!(executor.step_store(&mut store, 0.0).is_empty());
    assert_eq!(store.state().ticks, 0);
    assert_eq!(store.state().frames, 0);

    // Advance 120ms -> 2 EveryMs(50) ticks (50, 100) + 1 SimTick(120.0).
    let results = executor.step_store(&mut store, 120.0);
    assert_eq!(results.len(), 3);
    assert_eq!(store.state().ticks, 2);
    assert_eq!(store.state().frames, 1);
    assert!((store.state().total_dt_ms - 120.0).abs() < 1e-9);
    assert_eq!(executor.router().current_route(), "/tick/100");

    // Default State::subscriptions() returns Subscription::None (no messages on CounterState).
    let mut counter = Store::with_history_limit(presentar_core::CounterState::default(), 4);
    assert!(executor.step_store(&mut counter, 0.0).is_empty());
    assert!(executor.step_store(&mut counter, 500.0).is_empty());
    assert_eq!(counter.state().count, 0);
}
