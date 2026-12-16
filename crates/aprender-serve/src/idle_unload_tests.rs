//! Falsification tests for U-3 & P-07 (#6570) idle-unload keep-alive state machine.

use crate::idle_unload::{KeepAlivePolicy, KeepAliveState, LifecycleAction, ModelResidency};

#[test]
fn u3_negative_control_in_flight_request_is_never_unloaded() {
    let mut state = KeepAliveState::new_loaded(0, KeepAlivePolicy::DurationMs(1_000), 0);
    assert_eq!(state.on_request_start(100), LifecycleAction::KeepLoaded);
    assert_eq!(state.poll(999_999, true), LifecycleAction::KeepLoaded);
    assert!(state.is_loaded());
    assert_eq!(state.unload_count, 0);
}

#[test]
fn u3_keep_alive_immediate_unloads_after_request_and_reloads_through_4_states() {
    let mut state = KeepAliveState::new_loaded(0, KeepAlivePolicy::Immediate, 0);
    assert_eq!(state.on_request_start(10), LifecycleAction::KeepLoaded);
    assert_eq!(state.on_request_end(20), LifecycleAction::Unload);
    assert_eq!(state.residency, ModelResidency::Unloading);
    state.finish_unload();
    assert_eq!(state.residency, ModelResidency::Unloaded);
    assert_eq!(state.unload_count, 1);

    assert_eq!(state.on_request_start(30), LifecycleAction::Reload);
    assert_eq!(state.residency, ModelResidency::Loading);
    state.finish_load(40);
    assert_eq!(state.residency, ModelResidency::Loaded);
    assert_eq!(state.load_count, 2);
}

#[test]
fn p07_pressure_plus_fresh_load_does_not_unload_inside_min_residency() {
    let mut state = KeepAliveState::new_loaded(1_000, KeepAlivePolicy::DurationMs(5_000), 3_000);
    // Under OS memory pressure during min_residency (1_000..4_000): must NOT unload.
    assert_eq!(state.poll(2_500, true), LifecycleAction::KeepLoaded);
    assert_eq!(state.residency, ModelResidency::Loaded);
    assert_eq!(state.poll(3_999, true), LifecycleAction::KeepLoaded);

    // Once residency elapses (t=4_000), pressure unloads cleanly.
    assert_eq!(state.poll(4_000, true), LifecycleAction::Unload);
    assert_eq!(state.residency, ModelResidency::Unloading);
    state.finish_unload();
    assert_eq!(state.residency, ModelResidency::Unloaded);

    // Reload at t=4_500 resets loaded_at_ms on finish_load(4_600) -> protected until 7_600.
    assert_eq!(state.on_request_start(4_500), LifecycleAction::Reload);
    state.finish_load(4_600);
    assert_eq!(state.on_request_end(4_700), LifecycleAction::KeepLoaded);
    assert_eq!(state.poll(7_599, true), LifecycleAction::KeepLoaded);
    assert_eq!(state.poll(7_600, true), LifecycleAction::Unload);
}

#[test]
fn p07_forever_policy_never_idle_unloads_and_tracks_reloads_per_100() {
    let mut state = KeepAliveState::new_loaded(0, KeepAlivePolicy::Forever, 1_000);
    assert_eq!(state.on_request_start(100), LifecycleAction::KeepLoaded);
    assert_eq!(state.on_request_end(200), LifecycleAction::KeepLoaded);
    assert_eq!(state.poll(999_999_999, false), LifecycleAction::KeepLoaded);
    assert_eq!(state.reloads_per_100_requests(), 0.0);
}

#[test]
fn p07_immediate_policy_respects_min_residency_ms() {
    let mut state = KeepAliveState::new_loaded(0, KeepAlivePolicy::Immediate, 10_000);
    assert_eq!(state.on_request_start(100), LifecycleAction::KeepLoaded);
    assert_eq!(state.on_request_end(200), LifecycleAction::KeepLoaded);
    assert_eq!(state.residency, ModelResidency::Loaded);

    // Once min_residency_ms elapses, Immediate unloads cleanly.
    assert_eq!(state.on_request_start(9_900), LifecycleAction::KeepLoaded);
    assert_eq!(state.on_request_end(10_000), LifecycleAction::Unload);
    assert_eq!(state.residency, ModelResidency::Unloading);
}

#[test]
fn p07_fail_load_recovers_from_loading_without_wedging() {
    let mut state = KeepAliveState::new_loaded(0, KeepAlivePolicy::Immediate, 0);
    assert_eq!(state.on_request_start(10), LifecycleAction::KeepLoaded);
    assert_eq!(state.on_request_end(20), LifecycleAction::Unload);
    state.finish_unload();
    assert_eq!(state.residency, ModelResidency::Unloaded);

    assert_eq!(state.on_request_start(30), LifecycleAction::Reload);
    assert_eq!(state.residency, ModelResidency::Loading);
    state.fail_load();
    assert_eq!(state.residency, ModelResidency::Unloaded);
    assert_eq!(state.in_flight, 1);
    assert_eq!(state.on_request_end(35), LifecycleAction::KeepLoaded);
    assert_eq!(state.in_flight, 0);

    // Subsequent request can reload cleanly.
    assert_eq!(state.on_request_start(40), LifecycleAction::Reload);
    assert_eq!(state.residency, ModelResidency::Loading);
    state.finish_load(50);
    assert_eq!(state.residency, ModelResidency::Loaded);
}

#[test]
fn p07_request_start_during_unloading_requests_reload() {
    let mut state = KeepAliveState::new_loaded(0, KeepAlivePolicy::Immediate, 0);
    assert_eq!(state.on_request_start(10), LifecycleAction::KeepLoaded);
    assert_eq!(state.on_request_end(20), LifecycleAction::Unload);
    assert_eq!(state.residency, ModelResidency::Unloading);
    let loads_before = state.load_count;

    // Request arrives while weights are being freed: must Reload, never KeepLoaded.
    assert_eq!(state.on_request_start(25), LifecycleAction::Reload);
    assert_eq!(state.residency, ModelResidency::Loading);
    assert_eq!(state.load_count, loads_before + 1);
    // Stale finish_unload must not clobber Loading.
    state.finish_unload();
    assert_eq!(state.residency, ModelResidency::Loading);
    state.finish_load(35);
    assert_eq!(state.residency, ModelResidency::Loaded);
}

#[test]
fn p07_fail_load_does_not_double_decrement_concurrent_in_flight() {
    let mut state = KeepAliveState::new_loaded(0, KeepAlivePolicy::DurationMs(1_000), 0);
    assert_eq!(state.poll(2_000, false), LifecycleAction::Unload);
    state.finish_unload();
    assert_eq!(state.residency, ModelResidency::Unloaded);

    // Request A triggers reload; Request B arrives while Loading.
    assert_eq!(state.on_request_start(3_000), LifecycleAction::Reload);
    assert_eq!(state.on_request_start(3_001), LifecycleAction::KeepLoaded);
    assert_eq!(state.in_flight, 2);

    // Load fails and Request A finishes: B is still in flight (in_flight == 1, NOT 0).
    state.fail_load();
    assert_eq!(state.residency, ModelResidency::Unloaded);
    assert_eq!(state.in_flight, 2);
    assert_eq!(state.on_request_end(3_002), LifecycleAction::KeepLoaded);
    assert_eq!(state.in_flight, 1);

    // Request C reloads & completes; while B is still active, memory pressure must NOT unload.
    assert_eq!(state.on_request_start(3_010), LifecycleAction::Reload);
    state.finish_load(3_020);
    assert_eq!(state.on_request_end(3_030), LifecycleAction::KeepLoaded);
    assert_eq!(state.in_flight, 1);
    assert_eq!(state.poll(999_999, true), LifecycleAction::KeepLoaded);

    // Once B finally ends (in_flight == 0), pressure unloads cleanly.
    assert_eq!(state.on_request_end(3_040), LifecycleAction::KeepLoaded);
    assert_eq!(state.in_flight, 0);
    assert_eq!(state.poll(999_999, true), LifecycleAction::Unload);
}
