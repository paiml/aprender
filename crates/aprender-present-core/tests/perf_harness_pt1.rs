//! Falsification tests for #8970 PT-1 (command ring, state_hash skip, p99 budget).

use presentar_core::perf_harness::{
    summarize_frame_times, FrameCommandRing, PackedDrawOp, StateHashFrameSkipper, BUDGET_120HZ_MS,
};

#[test]
fn pt1_command_ring_bounded_and_zero_realloc_across_resets() {
    let mut ring = FrameCommandRing::with_capacity(4);
    let initial_cap = ring.capacity();
    let op = PackedDrawOp {
        opcode: 1,
        x: 0,
        y: 0,
        w: 10,
        h: 10,
        payload_id: 7,
    };
    for _ in 0..4 {
        assert!(ring.push(op));
    }
    assert!(!ring.push(op));
    assert_eq!(ring.dropped(), 1);
    assert_eq!(ring.capacity(), initial_cap);

    ring.reset();
    assert!(ring.is_empty());
    assert_eq!(ring.capacity(), initial_cap);
}

#[test]
fn pt1_state_hash_skips_identical_frames() {
    let mut skipper = StateHashFrameSkipper::default();
    let h1 = [1u8; 32];
    let h2 = [2u8; 32];
    assert!(skipper.should_flush(h1));
    assert!(!skipper.should_flush(h1));
    assert!(!skipper.should_flush(h1));
    assert!(skipper.should_flush(h2));
    assert_eq!(skipper.flushed_frames, 2);
    assert_eq!(skipper.skipped_frames, 2);
}

#[test]
fn pt1_frame_budget_catches_p99_overrun() {
    let fast = vec![2.0; 100];
    let ok = summarize_frame_times(&fast, BUDGET_120HZ_MS).expect("valid");
    assert!(ok.within_budget);

    let mut slow = vec![2.0; 98];
    slow.push(12.0);
    slow.push(15.0);
    let bad = summarize_frame_times(&slow, BUDGET_120HZ_MS).expect("valid");
    assert!(!bad.within_budget);
    assert!(summarize_frame_times(&[], BUDGET_120HZ_MS).is_none());
}
