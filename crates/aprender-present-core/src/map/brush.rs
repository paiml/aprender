//! Two-way brushing between the scatter, the legend and the map (APR-MAP-001 MAP-7).
//!
//! Brushing the scatter sets the map selection to the brushed entity ids. Brushing the legend
//! sets the scatter highlight to the brushed value range. Both go through `Store`, so each
//! brush is one dispatch and subscribers are told once per change.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::lens::Lens;
use super::{check_finite, EntityId, MapError};
use crate::{Command, SelectionBus, State};

/// A validated value range `lo..=hi`: both bounds finite and `lo <= hi`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValueRange {
    lo: f64,
    hi: f64,
}

impl ValueRange {
    /// Builds the range `lo..=hi`. Refuses a non-finite bound and a `lo` above `hi`.
    pub fn new(lo: f64, hi: f64) -> Result<Self, MapError> {
        check_finite(lo, "legend")?;
        check_finite(hi, "legend")?;
        if lo > hi {
            return Err(MapError::InvertedBounds);
        }
        Ok(Self { lo, hi })
    }

    /// Lower bound of the range.
    pub const fn lo(self) -> f64 {
        self.lo
    }

    /// Upper bound of the range.
    pub const fn hi(self) -> f64 {
        self.hi
    }

    /// True when `v` lies in `lo..=hi`, both bounds included.
    pub fn contains(self, v: f64) -> bool {
        (self.lo..=self.hi).contains(&v)
    }

    /// Ids of the cells with data whose value the range contains. Cells without data are never
    /// selected, whatever the bounds.
    pub fn select(self, lens: &Lens) -> BTreeSet<EntityId> {
        lens.values()
            .iter()
            .enumerate()
            .filter_map(|(cell, v)| {
                let v = (*v)?;
                let id = u64::try_from(cell).ok()?;
                (lens.color_t(v).is_some() && self.contains(v)).then_some(id)
            })
            .collect()
    }
}

/// The linked brush state: the map selection and the scatter highlight.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BrushState {
    selection: SelectionBus<EntityId>,
    highlight: Option<(f64, f64)>,
}

/// A brush gesture, dispatched through `Store`.
#[derive(Debug, Clone, PartialEq)]
pub enum BrushMessage {
    /// The scatter brushed these entity ids. Replaces the map selection.
    Scatter(BTreeSet<EntityId>),
    /// The legend brushed this value range. Replaces the scatter highlight.
    Legend(ValueRange),
}

impl BrushMessage {
    /// Builds a legend brush over `lo..=hi`. Refuses a non-finite bound and a `lo` above `hi`.
    pub fn legend(lo: f64, hi: f64) -> Result<Self, MapError> {
        Ok(Self::Legend(ValueRange::new(lo, hi)?))
    }
}

impl BrushState {
    /// Entity ids the map has selected through the scatter brush.
    pub const fn selection(&self) -> &BTreeSet<EntityId> {
        self.selection.selected()
    }

    /// Monotone revision of the linked selection bus.
    pub const fn selection_revision(&self) -> u64 {
        self.selection.revision()
    }

    /// Value range the scatter highlights, if the legend has been brushed.
    pub const fn highlight(&self) -> Option<(f64, f64)> {
        self.highlight
    }
}

impl State for BrushState {
    type Message = BrushMessage;

    fn update(&mut self, msg: BrushMessage) -> Command<BrushMessage> {
        match msg {
            BrushMessage::Scatter(ids) => {
                self.selection.replace(ids);
            }
            BrushMessage::Legend(range) => self.highlight = Some((range.lo(), range.hi())),
        }
        Command::None
    }
}

#[cfg(test)]
#[path = "brush_tests.rs"]
mod tests;
