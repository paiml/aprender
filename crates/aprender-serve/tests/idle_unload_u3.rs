//! Falsification tests for CRUX Magnitude U-3 (#8150) idle-unload keep-alive state machine.

use realizar::idle_unload::{KeepAliveState, LifecycleAction};

#[test]
fn u3_negative_control_in_flight_request_is_never_unloaded() {
    let mut state = KeepAliveState::new_loaded(0, 1_000);
    assert_eq!(state.on_request_start(100), LifecycleAction::KeepLoaded);
    // Even way past keep_alive AND under OS memory pressure, in_flight > 0 blocks unload.
    assert_eq!(state.poll(999_999, true), LifecycleAction::KeepLoaded);
    assert!(state.loaded);
    assert_eq!(state.unload_count, 0);
}

#[test]
fn u3_negative_control_keep_alive_zero_unloads_after_each_request_and_reloads() {
    let mut state = KeepAliveState::new_loaded(0, 0);
    assert_eq!(state.on_request_start(10), LifecycleAction::KeepLoaded);
    assert_eq!(state.on_request_end(20), LifecycleAction::Unload);
    assert!(!state.loaded);
    assert_eq!(state.unload_count, 1);

    // Next request must reload.
    assert_eq!(state.on_request_start(30), LifecycleAction::Reload);
    assert!(state.loaded);
    assert_eq!(state.load_count, 2);
}

#[test]
fn u3_idle_timeout_and_memory_pressure_unload_then_reload_on_next_request() {
    let mut state = KeepAliveState::new_loaded(1_000, 5_000);
    assert_eq!(state.poll(5_999, false), LifecycleAction::KeepLoaded);
    assert_eq!(state.poll(6_000, false), LifecycleAction::Unload);
    assert!(!state.loaded);
    assert_eq!(state.poll(7_000, false), LifecycleAction::StayUnloaded);
    assert_eq!(state.on_request_start(8_000), LifecycleAction::Reload);
    assert_eq!(state.on_request_end(8_100), LifecycleAction::KeepLoaded);
    // Memory pressure unloads immediately when idle.
    assert_eq!(state.poll(8_200, true), LifecycleAction::Unload);
}
