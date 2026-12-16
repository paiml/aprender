//! #8970 PT-2: Dirty-subtree damage tracker (WP-13) and O(1) virtualized
//! viewport windowing for large lists/tables (WP-15, TP-23).

use serde::{Deserialize, Serialize};

/// Bitset-backed dirty-subtree tracker for O(N) single-pass layout skipping (WP-13).
#[derive(Debug, Clone)]
pub struct DirtySubtreeTracker {
    dirty: Vec<bool>,
    dirty_count: usize,
}

impl DirtySubtreeTracker {
    /// Create a tracker for `node_count` layout nodes (all initially clean).
    #[must_use]
    pub fn new(node_count: usize) -> Self {
        Self {
            dirty: vec![false; node_count],
            dirty_count: 0,
        }
    }

    /// Mark node `idx` as dirty; returns `false` if out of bounds.
    pub fn mark_dirty(&mut self, idx: usize) -> bool {
        let Some(slot) = self.dirty.get_mut(idx) else {
            return false;
        };
        if !*slot {
            *slot = true;
            self.dirty_count += 1;
        }
        true
    }

    /// Check whether node `idx` requires re-layout.
    #[must_use]
    pub fn is_dirty(&self, idx: usize) -> bool {
        self.dirty.get(idx).copied().unwrap_or(false)
    }

    /// Count of nodes marked dirty in the current frame.
    #[must_use]
    pub fn dirty_count(&self) -> usize {
        self.dirty_count
    }

    /// Clear all dirty flags after a layout pass.
    pub fn clear_all(&mut self) {
        self.dirty.fill(false);
        self.dirty_count = 0;
    }
}

/// Visible slice computed in O(1) for virtualized lists/tables (WP-15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualWindow {
    pub start_row: usize,
    pub end_row: usize,
    pub total_rows: usize,
}

impl VirtualWindow {
    /// Number of rows materialized for the current viewport.
    #[must_use]
    pub const fn visible_count(self) -> usize {
        self.end_row.saturating_sub(self.start_row)
    }
}

/// Compute the O(1) visible row window `[start_row, end_row)` including `overscan` rows.
#[must_use]
pub fn compute_virtual_window(
    total_rows: usize,
    row_height_px: u32,
    scroll_offset_px: u32,
    viewport_height_px: u32,
    overscan: usize,
) -> VirtualWindow {
    if total_rows == 0 || row_height_px == 0 || viewport_height_px == 0 {
        return VirtualWindow {
            start_row: 0,
            end_row: 0,
            total_rows,
        };
    }
    let first = (scroll_offset_px / row_height_px) as usize;
    let visible = viewport_height_px.div_ceil(row_height_px) as usize;
    let start_row = first.saturating_sub(overscan).min(total_rows);
    let end_row = first
        .saturating_add(visible)
        .saturating_add(overscan)
        .min(total_rows);
    VirtualWindow {
        start_row,
        end_row,
        total_rows,
    }
}

#[cfg(test)]
#[path = "dirty_layout_tests.rs"]
mod tests;
