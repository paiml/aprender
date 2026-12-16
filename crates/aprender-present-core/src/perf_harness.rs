//! #8970 PT-1: Shared headless WASM/TUI presentation perf harness, batched
//! typed-array command ring (WP-07), per-frame arena reset (WP-08), and
//! state-hash frame-skipping (WP-18).

use serde::{Deserialize, Serialize};

/// Target 120 Hz frame budget in milliseconds (WP-16).
pub const BUDGET_120HZ_MS: f64 = 8.333;
/// Target 60 Hz frame budget in milliseconds (WP-16).
pub const BUDGET_60HZ_MS: f64 = 16.667;

/// Compact render command stored in a pre-allocated typed-array command ring (WP-07).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedDrawOp {
    pub opcode: u32,
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
    pub payload_id: u32,
}

/// Pre-allocated batched command ring that avoids per-node JS/WASM boundary calls
/// and resets in O(1) per frame without freeing backing storage (WP-07, WP-08).
#[derive(Debug, Clone)]
pub struct FrameCommandRing {
    ops: Vec<PackedDrawOp>,
    capacity_cap: usize,
    dropped: usize,
}

impl FrameCommandRing {
    /// Allocate a fixed-capacity ring upfront so steady-state rendering never reallocates.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            ops: Vec::with_capacity(capacity),
            capacity_cap: capacity,
            dropped: 0,
        }
    }

    /// Reset for the next frame in O(1) while preserving allocated capacity.
    pub fn reset(&mut self) {
        self.ops.clear();
        self.dropped = 0;
    }

    /// Push one draw op; returns `false` if ring capacity is exhausted (no hidden realloc).
    pub fn push(&mut self, op: PackedDrawOp) -> bool {
        if self.ops.len() >= self.capacity_cap {
            self.dropped += 1;
            return false;
        }
        self.ops.push(op);
        true
    }

    /// Number of queued draw ops in the current frame.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the ring is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Backing capacity (must stay invariant across steady-state frames).
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.ops.capacity()
    }

    /// Number of ops dropped due to bounded capacity.
    #[must_use]
    pub fn dropped(&self) -> usize {
        self.dropped
    }
}

/// Deterministic `state_hash` frame-skipper (WP-18): skips DOM/ANSI flush when
/// consecutive frames hash identically.
#[derive(Debug, Default, Clone)]
pub struct StateHashFrameSkipper {
    last_hash: Option<[u8; 32]>,
    pub flushed_frames: u64,
    pub skipped_frames: u64,
}

impl StateHashFrameSkipper {
    /// Returns `true` when the frame must be flushed, `false` when safely skipped.
    pub fn should_flush(&mut self, state_hash: [u8; 32]) -> bool {
        if self.last_hash == Some(state_hash) {
            self.skipped_frames += 1;
            false
        } else {
            self.last_hash = Some(state_hash);
            self.flushed_frames += 1;
            true
        }
    }
}

/// Frame-timing percentile summary for headless primitive benchmarks (TP-24).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FramePerfSummary {
    pub frames: usize,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub within_budget: bool,
}

/// Compute p50, p99, max and budget verdict over measured frame durations (ms).
#[must_use]
pub fn summarize_frame_times(samples_ms: &[f64], budget_ms: f64) -> Option<FramePerfSummary> {
    if samples_ms.is_empty()
        || !budget_ms.is_finite()
        || budget_ms <= 0.0
        || samples_ms.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return None;
    }
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let p50_ms = sorted[(n - 1) / 2];
    let p99_idx = ((n - 1) * 99) / 100;
    let p99_ms = sorted[p99_idx];
    let max_ms = sorted[n - 1];
    Some(FramePerfSummary {
        frames: n,
        p50_ms,
        p99_ms,
        max_ms,
        within_budget: p99_ms <= budget_ms,
    })
}

#[cfg(test)]
#[path = "perf_harness_tests.rs"]
mod tests;
