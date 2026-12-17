//! CRUX Magnitude U-3 & P-07 (#6570): idle-unload keep-alive & memory-pressure state machine.
//!
//! Tracks explicit 4-state residency (`Unloaded`, `Loading`, `Loaded`, `Unloading`),
//! minimum residency after load (anti-thrash under memory pressure), in-flight count,
//! and explicit `KeepAlivePolicy` (`Immediate`, `DurationMs`, `Forever`).

use serde::{Deserialize, Serialize};

/// Four-state model residency lifecycle (P-07).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelResidency {
    /// Model weights are not resident in VRAM/RAM.
    Unloaded,
    /// Model weights are currently being loaded into VRAM/RAM.
    Loading,
    /// Model weights are resident and ready to serve requests.
    Loaded,
    /// Model weights are currently being unloaded to baseline.
    Unloading,
}

/// Explicit `--keep-alive` policy (P-07).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KeepAlivePolicy {
    /// Unload immediately after the last in-flight request completes (`--keep-alive 0`).
    Immediate,
    /// Unload after `ms` milliseconds of idle time.
    DurationMs(u64),
    /// Never idle-unload (`--keep-alive forever`); only OS memory pressure after residency may unload.
    Forever,
}

/// Action decided by the keep-alive state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LifecycleAction {
    /// Keep the model resident in memory (or in-progress load).
    KeepLoaded,
    /// Begin unloading the model to return VRAM/RAM to baseline.
    Unload,
    /// Begin reloading the model before serving an incoming request.
    Reload,
    /// Model is already unloaded and idle.
    StayUnloaded,
}

/// State machine for `apr serve run --keep-alive`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeepAliveState {
    /// Current 4-state residency lifecycle.
    pub residency: ModelResidency,
    /// Number of active in-flight inference requests.
    pub in_flight: usize,
    /// Monotonic timestamp (ms) of the last request activity or load.
    pub last_activity_ms: u64,
    /// Monotonic timestamp (ms) when the current `Loaded` residency began.
    pub loaded_at_ms: u64,
    /// Minimum residency duration (ms) after load before pressure/idle may unload.
    pub min_residency_ms: u64,
    /// Configured `--keep-alive` policy.
    pub policy: KeepAlivePolicy,
    /// Total number of requests started.
    pub request_count: u64,
    /// Total number of model loads performed.
    pub load_count: u64,
    /// Total number of model unloads completed.
    pub unload_count: u64,
}

impl KeepAliveState {
    /// Create a new state with the model initially `Loaded` at `now_ms`.
    #[must_use]
    pub const fn new_loaded(now_ms: u64, policy: KeepAlivePolicy, min_residency_ms: u64) -> Self {
        Self {
            residency: ModelResidency::Loaded,
            in_flight: 0,
            last_activity_ms: now_ms,
            loaded_at_ms: now_ms,
            min_residency_ms,
            policy,
            request_count: 0,
            load_count: 1,
            unload_count: 0,
        }
    }

    /// Convenience helper for whether weights are currently `Loaded`.
    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        matches!(self.residency, ModelResidency::Loaded)
    }

    /// Reloads per 100 requests (reloads = loads beyond the initial load).
    #[must_use]
    pub fn reloads_per_100_requests(&self) -> f64 {
        if self.request_count == 0 {
            return 0.0;
        }
        let reloads = self.load_count.saturating_sub(1);
        (reloads as f64) * 100.0 / (self.request_count as f64)
    }

    /// Begin serving a request at `now_ms`.
    ///
    /// Transitions `Unloaded` or `Unloading` -> `Loading` (`Reload`) so a request never
    /// serves against weights the caller is actively freeing, and keeps `Loaded`/`Loading` active.
    pub fn on_request_start(&mut self, now_ms: u64) -> LifecycleAction {
        self.in_flight = self.in_flight.saturating_add(1);
        self.request_count = self.request_count.saturating_add(1);
        self.last_activity_ms = now_ms;
        match self.residency {
            ModelResidency::Loaded | ModelResidency::Loading => LifecycleAction::KeepLoaded,
            ModelResidency::Unloading | ModelResidency::Unloaded => {
                self.residency = ModelResidency::Loading;
                self.load_count = self.load_count.saturating_add(1);
                LifecycleAction::Reload
            },
        }
    }

    /// Mark an in-progress `Loading` transition complete at `now_ms`.
    pub fn finish_load(&mut self, now_ms: u64) {
        if self.residency == ModelResidency::Loading {
            self.residency = ModelResidency::Loaded;
            self.loaded_at_ms = now_ms;
            self.last_activity_ms = now_ms;
        }
    }

    /// Roll back a failed `Loading` transition to `Unloaded` so the state machine never wedges.
    ///
    /// Does not modify `in_flight`: [`Self::on_request_end`] is the sole decrementer for every
    /// [`Self::on_request_start`], preventing double-decrement when concurrent requests overlap.
    pub fn fail_load(&mut self) {
        if self.residency == ModelResidency::Loading {
            self.residency = ModelResidency::Unloaded;
        }
    }

    /// Mark an in-progress `Unloading` transition complete.
    pub fn finish_unload(&mut self) {
        if self.residency == ModelResidency::Unloading {
            self.residency = ModelResidency::Unloaded;
            self.unload_count = self.unload_count.saturating_add(1);
        }
    }

    /// Complete one in-flight request at `now_ms`.
    ///
    /// When `policy == KeepAlivePolicy::Immediate`, no other requests remain in flight,
    /// and `min_residency_ms` has elapsed since `loaded_at_ms`, transitions `Loaded` -> `Unloading`.
    pub fn on_request_end(&mut self, now_ms: u64) -> LifecycleAction {
        self.in_flight = self.in_flight.saturating_sub(1);
        self.last_activity_ms = now_ms;
        if self.in_flight == 0
            && self.residency == ModelResidency::Loaded
            && self.policy == KeepAlivePolicy::Immediate
            && now_ms.saturating_sub(self.loaded_at_ms) >= self.min_residency_ms
        {
            self.residency = ModelResidency::Unloading;
            return LifecycleAction::Unload;
        }
        LifecycleAction::KeepLoaded
    }

    /// Poll idle timeout and OS memory-pressure trigger at `now_ms`.
    ///
    /// Never unloads while `in_flight > 0`, while `Loading`/`Unloading`, or inside `min_residency_ms`.
    pub fn poll(&mut self, now_ms: u64, memory_pressure: bool) -> LifecycleAction {
        match self.residency {
            ModelResidency::Unloaded | ModelResidency::Unloading => {
                return LifecycleAction::StayUnloaded;
            },
            ModelResidency::Loading => return LifecycleAction::KeepLoaded,
            ModelResidency::Loaded => {},
        }
        if self.in_flight > 0 {
            return LifecycleAction::KeepLoaded;
        }
        let resident_ms = now_ms.saturating_sub(self.loaded_at_ms);
        if resident_ms < self.min_residency_ms {
            return LifecycleAction::KeepLoaded;
        }
        let idle_ms = now_ms.saturating_sub(self.last_activity_ms);
        let idle_expired = match self.policy {
            KeepAlivePolicy::Immediate => true,
            KeepAlivePolicy::DurationMs(d) => idle_ms >= d,
            KeepAlivePolicy::Forever => false,
        };
        if memory_pressure || idle_expired {
            self.residency = ModelResidency::Unloading;
            LifecycleAction::Unload
        } else {
            LifecycleAction::KeepLoaded
        }
    }
}

#[cfg(test)]
#[path = "idle_unload_tests.rs"]
mod tests;
