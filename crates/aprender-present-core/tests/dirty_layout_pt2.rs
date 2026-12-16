//! Falsification tests for #8970 PT-2 (dirty-subtree skipping & O(1) virtualized window).

use presentar_core::dirty_layout::{compute_virtual_window, DirtySubtreeTracker};

#[test]
fn pt2_dirty_subtree_tracks_only_modified_nodes_and_clears() {
    let mut tracker = DirtySubtreeTracker::new(10_000);
    assert_eq!(tracker.dirty_count(), 0);
    assert!(tracker.mark_dirty(42));
    assert!(tracker.mark_dirty(42)); // idempotent
    assert!(tracker.mark_dirty(9_999));
    assert!(!tracker.mark_dirty(10_000)); // out of bounds refused
    assert_eq!(tracker.dirty_count(), 2);
    assert!(tracker.is_dirty(42));
    assert!(!tracker.is_dirty(43));
    tracker.clear_all();
    assert_eq!(tracker.dirty_count(), 0);
}

#[test]
fn pt2_virtual_window_is_o1_bounded_for_100k_rows() {
    let win = compute_virtual_window(100_000, 20, 50_000, 400, 2);
    // first = 2500, visible = 20, overscan = 2 => [2498, 2522) = 24 rows materialized out of 100k.
    assert_eq!(win.start_row, 2498);
    assert_eq!(win.end_row, 2522);
    assert_eq!(win.visible_count(), 24);

    // Zero height or zero rows returns empty window cleanly.
    assert_eq!(compute_virtual_window(100, 0, 0, 400, 2).visible_count(), 0);
    assert_eq!(compute_virtual_window(0, 20, 0, 400, 2).visible_count(), 0);
}
