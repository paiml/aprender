//! Falsification tests for #8970 PT-2 (dirty-subtree skipping & O(1) virtualized window).

use crate::dirty_layout::{compute_virtual_window, DirtySubtreeTracker};
use crate::state_hash::{hash_state_node, StateNode};
use proptest::prelude::*;

fn render_slot(idx: usize, val: i32) -> StateNode {
    StateNode {
        x: (idx as f32) * 10.0,
        y: (val as f32) * 2.0,
        width: 100.0,
        height: 24.0,
        visible: val >= 0,
        dirty: val % 2 != 0,
        label: format!("slot-{idx}:{val}"),
        children: vec![StateNode {
            x: 2.0,
            y: (val as f32),
            width: 40.0,
            height: 12.0,
            visible: true,
            dirty: val < 0,
            label: format!("leaf-{idx}:{val}"),
            children: Vec::new(),
        }],
    }
}

fn root_node(children: Vec<StateNode>) -> StateNode {
    StateNode {
        x: 0.0,
        y: 0.0,
        width: 800.0,
        height: 600.0,
        visible: true,
        dirty: false,
        label: "root".to_string(),
        children,
    }
}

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

proptest! {
    /// MVU-FALSIFY-001 (O3): incremental dirty-subtree rendering MUST match full rendering
    /// bit-for-bit on BLAKE3 StateDigest across arbitrary mutation sequences.
    #[test]
    fn incremental_render_matches_full_render_digest(
        ops in prop::collection::vec((0usize..8, -50i32..50), 1..48)
    ) {
        const N: usize = 8;
        let mut model = [0i32; N];
        let mut tracker = DirtySubtreeTracker::new(N);
        let mut cached: Vec<StateNode> = (0..N).map(|i| render_slot(i, 0)).collect();

        for (idx, val) in ops {
            model[idx] = val;
            assert!(tracker.mark_dirty(idx));

            let mut touched = 0usize;
            for i in 0..N {
                if tracker.is_dirty(i) {
                    cached[i] = render_slot(i, model[i]);
                    touched += 1;
                }
            }
            prop_assert_eq!(touched, 1);
            tracker.clear_all();

            let full: Vec<StateNode> = (0..N).map(|i| render_slot(i, model[i])).collect();
            let inc_digest = hash_state_node(&root_node(cached.clone())).expect("inc digest");
            let full_digest = hash_state_node(&root_node(full)).expect("full digest");
            prop_assert_eq!(inc_digest, full_digest);
        }
    }
}

fn apply_incremental(tracker: &mut DirtySubtreeTracker, model: &[i32], cached: &mut [StateNode]) {
    for i in 0..model.len() {
        if tracker.is_dirty(i) {
            cached[i] = render_slot(i, model[i]);
        }
    }
    tracker.clear_all();
}

/// MVU-FALSIFY-001 (O3): skipping a single `mark_dirty` MUST cause incremental vs full
/// StateDigest divergence (proves the oracle catches missed dirty invalidations).
#[test]
fn skip_one_dirty_mark_mutant_diverges_from_full_render() {
    const N: usize = 4;
    let mut model = [0i32; N];
    let base_cached: Vec<StateNode> = (0..N).map(|i| render_slot(i, 0)).collect();
    model[0] = 3;
    model[2] = 7;
    let full: Vec<StateNode> = (0..N).map(|i| render_slot(i, model[i])).collect();
    let full_digest = hash_state_node(&root_node(full)).expect("full digest");

    // Control: marking BOTH mutated nodes (0 and 2) produces exact full_digest parity.
    let mut tracker_ok = DirtySubtreeTracker::new(N);
    let mut cached_ok = base_cached.clone();
    assert!(tracker_ok.mark_dirty(0));
    assert!(tracker_ok.mark_dirty(2));
    assert_eq!(tracker_ok.dirty_count(), 2);
    apply_incremental(&mut tracker_ok, &model, &mut cached_ok);
    let ok_digest = hash_state_node(&root_node(cached_ok)).expect("ok digest");
    assert_eq!(ok_digest, full_digest, "marking both nodes must match full");

    // Mutant: omitting mark_dirty(2) makes the exact same pass diverge from full_digest.
    let mut tracker_skip = DirtySubtreeTracker::new(N);
    let mut cached_skip = base_cached;
    assert!(tracker_skip.mark_dirty(0));
    assert_eq!(tracker_skip.dirty_count(), 1);
    apply_incremental(&mut tracker_skip, &model, &mut cached_skip);
    let skip_digest = hash_state_node(&root_node(cached_skip)).expect("skip digest");
    assert_ne!(
        skip_digest, full_digest,
        "omitting mark_dirty(2) must diverge from full render"
    );
}
