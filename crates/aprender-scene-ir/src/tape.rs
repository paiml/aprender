//! `EventTape`: the frame-indexed, deterministic inputs a scene step consumes (`U-21`).
//!
//! A live simulation records the user's inputs as a tape; replayed headless, the same tape
//! gives the same frames. No inputs means an empty tape.

use alloc::vec::Vec;

use crate::hash::Sha256;
use crate::safety::{BudgetError, MAX_EVENTS};

/// One input applied on a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TapeEvent {
    /// Set live parameter `param_id` to `value` (same rules as `AprScene::set_param_live`).
    ParamSet {
        /// Live parameter identifier.
        param_id: u16,
        /// Target value.
        value: f64,
    },
    /// Pointer impulse in normalized scene coordinates.
    PointerImpulse {
        /// Horizontal position.
        x: f32,
        /// Vertical position.
        y: f32,
    },
    /// Switch to another scenario.
    ScenarioSwitch {
        /// Scenario identifier.
        scenario_id: u16,
    },
}

/// Frame-indexed list of inputs, kept sorted by frame. Events on one frame keep their
/// insertion order, so replay order is fixed by the tape alone.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EventTape {
    entries: Vec<(u64, TapeEvent)>,
}

impl EventTape {
    /// An empty tape (no inputs).
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Append `event` on frame `frame_index`.
    ///
    /// # Errors
    ///
    /// [`BudgetError::CardinalityExceeded`] if that frame already holds [`MAX_EVENTS`] events.
    pub fn push(&mut self, frame_index: u64, event: TapeEvent) -> Result<(), BudgetError> {
        if self.events_at(frame_index).count() >= MAX_EVENTS {
            return Err(BudgetError::CardinalityExceeded);
        }
        let at = self.entries.partition_point(|(f, _)| *f <= frame_index);
        self.entries.insert(at, (frame_index, event));
        Ok(())
    }

    /// The events recorded on `frame_index`, in insertion order.
    pub fn events_at(&self, frame_index: u64) -> impl Iterator<Item = &TapeEvent> + '_ {
        let lo = self.entries.partition_point(|(f, _)| *f < frame_index);
        let hi = self.entries.partition_point(|(f, _)| *f <= frame_index);
        self.entries[lo..hi].iter().map(|(_, event)| event)
    }

    /// Total number of recorded events, over all frames.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// `true` when the tape holds no events.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate over all `(frame_index, event)` entries in deterministic replay order.
    pub fn iter(&self) -> impl Iterator<Item = (u64, &TapeEvent)> {
        self.entries.iter().map(|(frame, event)| (*frame, event))
    }

    /// Canonical 32-byte SHA-256 digest of the sorted tape entries (`-0.0` normalized to `+0.0`).
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"APR-EVENT-TAPE-V1");
        h.update(&(self.entries.len() as u64).to_le_bytes());
        for &(frame, event) in &self.entries {
            h.update(&frame.to_le_bytes());
            match event {
                TapeEvent::ParamSet { param_id, value } => {
                    h.update(&[0]);
                    h.update(&param_id.to_le_bytes());
                    let bits = if value == 0.0 { 0 } else { value.to_bits() };
                    h.update(&bits.to_le_bytes());
                }
                TapeEvent::PointerImpulse { x, y } => {
                    h.update(&[1]);
                    for v in [x, y] {
                        let bits = if v == 0.0 { 0 } else { v.to_bits() };
                        h.update(&bits.to_le_bytes());
                    }
                }
                TapeEvent::ScenarioSwitch { scenario_id } => {
                    h.update(&[2]);
                    h.update(&scenario_id.to_le_bytes());
                }
            }
        }
        h.finalize()
    }
}
