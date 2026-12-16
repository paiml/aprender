//! CRUX Magnitude U-3 (#8150): idle-unload keep-alive & memory-pressure state machine.
//!
//! Tracks loaded state, in-flight request count, idle duration against
//! `--keep-alive <dur>`, and OS memory-pressure triggers. Guarantees that an
//! in-flight request is NEVER unloaded, while `--keep-alive 0` unloads
//! immediately after each request finishes and reloads on the next request.

use serde::{Deserialize, Serialize};

/// Action decided by the keep-alive state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LifecycleAction {
    /// Keep the model resident in memory.
    KeepLoaded,
    /// Unload the model to return VRAM/RAM to baseline.
    Unload,
    /// Reload the model before serving an incoming request.
    Reload,
    /// Model is already unloaded and idle.
    StayUnloaded,
}

/// State machine for `apr serve run --keep-alive`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeepAliveState {
    /// Whether model weights are currently resident in VRAM/RAM.
    pub loaded: bool,
    /// Number of active in-flight inference requests.
    pub in_flight: usize,
    /// Monotonic timestamp (ms) of the last request completion or load.
    pub last_activity_ms: u64,
    /// Configured `--keep-alive` duration in milliseconds (`0` = unload after each request).
    pub keep_alive_ms: u64,
    /// Total number of model loads performed (for reload observability).
    pub load_count: u64,
    /// Total number of model unloads performed.
    pub unload_count: u64,
}

impl KeepAliveState {
    /// Create a new state with the model initially loaded at `now_ms`.
    #[must_use]
    pub const fn new_loaded(now_ms: u64, keep_alive_ms: u64) -> Self {
        Self {
            loaded: true,
            in_flight: 0,
            last_activity_ms: now_ms,
            keep_alive_ms,
            load_count: 1,
            unload_count: 0,
        }
    }

    /// Begin serving a request at `now_ms`, reloading if currently unloaded.
    pub fn on_request_start(&mut self, now_ms: u64) -> LifecycleAction {
        self.in_flight = self.in_flight.saturating_add(1);
        self.last_activity_ms = now_ms;
        if !self.loaded {
            self.loaded = true;
            self.load_count = self.load_count.saturating_add(1);
            LifecycleAction::Reload
        } else {
            LifecycleAction::KeepLoaded
        }
    }

    /// Complete one in-flight request at `now_ms`.
    ///
    /// When `keep_alive_ms == 0` and no other requests remain in flight, unloads immediately.
    pub fn on_request_end(&mut self, now_ms: u64) -> LifecycleAction {
        self.in_flight = self.in_flight.saturating_sub(1);
        self.last_activity_ms = now_ms;
        if self.in_flight == 0 && self.loaded && self.keep_alive_ms == 0 {
            self.loaded = false;
            self.unload_count = self.unload_count.saturating_add(1);
            return LifecycleAction::Unload;
        }
        LifecycleAction::KeepLoaded
    }

    /// Poll idle timeout and OS memory-pressure trigger at `now_ms`.
    ///
    /// Never unloads while `in_flight > 0`.
    pub fn poll(&mut self, now_ms: u64, memory_pressure: bool) -> LifecycleAction {
        if !self.loaded {
            return LifecycleAction::StayUnloaded;
        }
        if self.in_flight > 0 {
            return LifecycleAction::KeepLoaded;
        }
        let idle_ms = now_ms.saturating_sub(self.last_activity_ms);
        if memory_pressure || idle_ms >= self.keep_alive_ms {
            self.loaded = false;
            self.unload_count = self.unload_count.saturating_add(1);
            LifecycleAction::Unload
        } else {
            LifecycleAction::KeepLoaded
        }
    }
}

#[cfg(test)]
#[path = "idle_unload_tests.rs"]
mod tests;
