//! Pure-Rust MVU real-time tracing monitor (`TraceMonitorApp`) for `apr profile --serve-trace`.
//!
//! Stores real hardware/runtime `BrickTraceFrame` samples (`F-PROF-001..006`) in a bounded
//! ring buffer with zero `Instant::now()` reads in `update`/`state_node`.

use crate::mvu::MvuApp;
use crate::state_hash::StateNode;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Default ring-buffer capacity for [`TraceMonitorApp`].
pub const MAX_TRACE_FRAMES: usize = 256;

/// One real hardware/runtime tracing frame emitted by `BrickProfiler` + `apr trace`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrickTraceFrame {
    pub brick_name: String,
    pub brick_ms: f32,
    pub alloc_count: u64,
    pub h2d_count: u64,
    pub sync_count: u64,
    pub tok_s: f32,
}

/// Closed message algebra for [`TraceMonitorApp`].
#[derive(Debug, Clone, PartialEq)]
pub enum TraceMsg {
    Sample(BrickTraceFrame),
    TogglePause,
    Reset,
    SelectBrick(usize),
}

/// Pure-Rust MVU state for real-time `BrickProfiler` + GPU trace visualization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceMonitorApp {
    frames: VecDeque<BrickTraceFrame>,
    paused: bool,
    selected_brick: Option<usize>,
    capacity: usize,
}

impl TraceMonitorApp {
    /// Create a trace monitor retaining at most `capacity.max(1)` recent frames.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            frames: VecDeque::new(),
            paused: false,
            selected_brick: None,
            capacity: capacity.max(1),
        }
    }

    #[must_use]
    pub const fn frames(&self) -> &VecDeque<BrickTraceFrame> {
        &self.frames
    }

    #[must_use]
    pub const fn paused(&self) -> bool {
        self.paused
    }

    #[must_use]
    pub const fn selected_brick(&self) -> Option<usize> {
        self.selected_brick
    }

    /// Serialize the current trace monitor snapshot as deterministic JSON.
    pub fn export_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}

impl MvuApp for TraceMonitorApp {
    type Msg = TraceMsg;

    fn update(&mut self, msg: Self::Msg) -> Vec<Self::Msg> {
        match msg {
            TraceMsg::Sample(frame) => {
                if !self.paused {
                    while self.frames.len() >= self.capacity {
                        self.frames.pop_front();
                    }
                    self.frames.push_back(frame);
                }
            }
            TraceMsg::TogglePause => {
                self.paused = !self.paused;
            }
            TraceMsg::Reset => {
                self.frames.clear();
                self.selected_brick = None;
            }
            TraceMsg::SelectBrick(idx) => {
                self.selected_brick = (idx < self.frames.len()).then_some(idx);
            }
        }
        Vec::new()
    }

    fn state_node(&self) -> StateNode {
        let Self {
            frames,
            paused,
            selected_brick,
            capacity,
        } = self;
        let children = frames
            .iter()
            .map(|f| {
                let BrickTraceFrame {
                    brick_name,
                    brick_ms,
                    alloc_count,
                    h2d_count,
                    sync_count,
                    tok_s,
                } = f;
                StateNode {
                    x: *brick_ms,
                    y: *tok_s,
                    width: *alloc_count as f32,
                    height: *h2d_count as f32,
                    visible: true,
                    dirty: false,
                    label: format!("{brick_name}:{alloc_count}:{h2d_count}:{sync_count}"),
                    children: Vec::new(),
                }
            })
            .collect();
        StateNode {
            x: 0.0,
            y: 0.0,
            width: *capacity as f32,
            height: frames.len() as f32,
            visible: true,
            dirty: *paused,
            label: format!("trace-monitor:{capacity}:{selected_brick:?}"),
            children,
        }
    }
}
