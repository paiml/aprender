//! #8970 Row PT-6: `wasm32`-compatible 60fps presentation-layer frame-time,
//! dirty-node, and buffer-growth budget enforcer with deterministic integer percentiles.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fmt;

pub const DEFAULT_FRAME_BUDGET_US: u64 = 16_667;
pub const DEFAULT_MAX_DIRTY_NODES: usize = 4_096;
pub const DEFAULT_MAX_BUFFER_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_WINDOW_CAPACITY: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameBudget {
    pub frame_budget_us: u64,
    pub max_dirty_nodes: usize,
    pub max_buffer_bytes: usize,
}

impl Default for FrameBudget {
    fn default() -> Self {
        Self {
            frame_budget_us: DEFAULT_FRAME_BUDGET_US,
            max_dirty_nodes: DEFAULT_MAX_DIRTY_NODES,
            max_buffer_bytes: DEFAULT_MAX_BUFFER_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameSample {
    pub frame_us: u64,
    pub dirty_nodes: usize,
    pub buffer_bytes: usize,
}

impl FrameSample {
    /// Construct from millisecond float; fails closed on NaN, infinity, negative, or overflow.
    pub fn from_millis(
        ms: f64,
        dirty_nodes: usize,
        buffer_bytes: usize,
    ) -> Result<Self, FrameBudgetError> {
        if !ms.is_finite() || ms < 0.0 {
            return Err(FrameBudgetError::InvalidBudget {
                reason: format!("invalid frame_ms: {ms}"),
            });
        }
        let us = (ms * 1000.0).round();
        if !us.is_finite() || us >= u64::MAX as f64 {
            return Err(FrameBudgetError::InvalidBudget {
                reason: format!("invalid frame_ms: {ms}"),
            });
        }
        Ok(Self {
            frame_us: us as u64,
            dirty_nodes,
            buffer_bytes,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FramePercentiles {
    pub count: usize,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameBudgetError {
    InvalidBudget {
        reason: String,
    },
    FrameTimeExceeded {
        observed_us: u64,
        budget_us: u64,
    },
    DirtyNodeExplosion {
        dirty_nodes: usize,
        max_dirty_nodes: usize,
    },
    BufferGrowthExceeded {
        bytes: usize,
        max_bytes: usize,
    },
}

impl fmt::Display for FrameBudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for FrameBudgetError {}

fn nearest_rank(sorted: &[u64], pct: usize) -> u64 {
    sorted[(sorted.len() * pct)
        .div_ceil(100)
        .saturating_sub(1)
        .min(sorted.len() - 1)]
}

/// Rolling presentation-layer frame budget tracker (`wasm32`-compatible, zero host I/O).
#[derive(Debug, Clone)]
pub struct FrameBudgetTracker {
    budget: FrameBudget,
    capacity: usize,
    samples_us: VecDeque<u64>,
}

impl FrameBudgetTracker {
    pub fn new(budget: FrameBudget, capacity: usize) -> Result<Self, FrameBudgetError> {
        if budget.frame_budget_us == 0
            || budget.max_dirty_nodes == 0
            || budget.max_buffer_bytes == 0
            || capacity == 0
        {
            return Err(FrameBudgetError::InvalidBudget {
                reason: "all budget limits and capacity must be > 0".into(),
            });
        }
        Ok(Self {
            budget,
            capacity,
            samples_us: VecDeque::with_capacity(capacity),
        })
    }

    pub fn record_frame_us(&mut self, frame_us: u64) {
        if self.samples_us.len() == self.capacity {
            let _ = self.samples_us.pop_front();
        }
        self.samples_us.push_back(frame_us);
    }

    pub fn check_frame(&mut self, s: FrameSample) -> Result<(), FrameBudgetError> {
        let b = self.budget;
        if s.dirty_nodes > b.max_dirty_nodes {
            return Err(FrameBudgetError::DirtyNodeExplosion {
                dirty_nodes: s.dirty_nodes,
                max_dirty_nodes: b.max_dirty_nodes,
            });
        }
        if s.buffer_bytes > b.max_buffer_bytes {
            return Err(FrameBudgetError::BufferGrowthExceeded {
                bytes: s.buffer_bytes,
                max_bytes: b.max_buffer_bytes,
            });
        }
        if s.frame_us > b.frame_budget_us {
            return Err(FrameBudgetError::FrameTimeExceeded {
                observed_us: s.frame_us,
                budget_us: b.frame_budget_us,
            });
        }
        self.record_frame_us(s.frame_us);
        Ok(())
    }

    pub fn percentiles(&self) -> Result<FramePercentiles, FrameBudgetError> {
        if self.samples_us.is_empty() {
            return Err(FrameBudgetError::InvalidBudget {
                reason: "no frame samples recorded".into(),
            });
        }
        let mut s: Vec<u64> = self.samples_us.iter().copied().collect();
        s.sort_unstable();
        Ok(FramePercentiles {
            count: s.len(),
            p50_us: nearest_rank(&s, 50),
            p95_us: nearest_rank(&s, 95),
            p99_us: nearest_rank(&s, 99),
        })
    }

    pub fn check_p99(&self) -> Result<FramePercentiles, FrameBudgetError> {
        let p = self.percentiles()?;
        if p.p99_us > self.budget.frame_budget_us {
            return Err(FrameBudgetError::FrameTimeExceeded {
                observed_us: p.p99_us,
                budget_us: self.budget.frame_budget_us,
            });
        }
        Ok(p)
    }
}

#[cfg(test)]
#[path = "frame_budget_tests.rs"]
mod tests;
