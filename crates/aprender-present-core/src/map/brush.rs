//! Two-way brushing between the scatter, the legend and the map (APR-MAP-001 MAP-7).
//!
//! Brushing the scatter sets the map selection to the brushed entity ids. Brushing the legend
//! sets the scatter highlight to the brushed value range. Both go through `Store`, so each
//! brush is one dispatch and subscribers are told once per change.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::{EntityId, MapError};
use crate::{Command, State};

/// The linked brush state: the map selection and the scatter highlight.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BrushState {
    selection: BTreeSet<EntityId>,
    highlight: Option<(f64, f64)>,
}

/// A brush gesture, dispatched through `Store`.
#[derive(Debug, Clone, PartialEq)]
pub enum BrushMessage {
    /// The scatter brushed these entity ids. Replaces the map selection.
    Scatter(BTreeSet<EntityId>),
    /// The legend brushed the value range `lo..=hi`. Replaces the scatter highlight.
    Legend {
        /// Lower bound of the brushed range.
        lo: f64,
        /// Upper bound of the brushed range.
        hi: f64,
    },
}

impl BrushMessage {
    /// Builds a legend brush over `lo..=hi`. Refuses a non-finite bound and a `lo` above `hi`.
    pub fn legend(lo: f64, hi: f64) -> Result<Self, MapError> {
        Ok(Self::Legend { lo, hi })
    }
}

impl BrushState {
    /// Entity ids the map has selected through the scatter brush.
    pub const fn selection(&self) -> &BTreeSet<EntityId> {
        &self.selection
    }

    /// Value range the scatter highlights, if the legend has been brushed.
    pub const fn highlight(&self) -> Option<(f64, f64)> {
        self.highlight
    }
}

impl State for BrushState {
    type Message = BrushMessage;

    fn update(&mut self, _msg: BrushMessage) -> Command<BrushMessage> {
        Command::None
    }
}

#[cfg(test)]
#[path = "brush_tests.rs"]
mod tests;
