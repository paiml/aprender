//! Shared revision-tracked selection bus for linked 2D/3D brushing.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Revision-tracked ordered selection set shared across linked 2D charts and 3D viewports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectionBus<Id: Ord> {
    selected: BTreeSet<Id>,
    revision: u64,
}

impl<Id: Ord> Default for SelectionBus<Id> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Id: Ord> SelectionBus<Id> {
    /// Create an empty selection bus at revision `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            selected: BTreeSet::new(),
            revision: 0,
        }
    }

    /// Monotone revision counter incremented once per actual selection change.
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Currently selected identifiers in deterministic ascending order.
    #[must_use]
    pub const fn selected(&self) -> &BTreeSet<Id> {
        &self.selected
    }

    /// Insert `id`. Returns `true` and advances `revision` iff `id` was not already selected.
    pub fn select(&mut self, id: Id) -> bool {
        let changed = self.selected.insert(id);
        if changed {
            self.revision += 1;
        }
        changed
    }

    /// Replace the selection with `ids`. Returns `true` and advances `revision` iff the set changed.
    pub fn replace(&mut self, ids: BTreeSet<Id>) -> bool {
        if self.selected == ids {
            return false;
        }
        self.selected = ids;
        self.revision += 1;
        true
    }
}
