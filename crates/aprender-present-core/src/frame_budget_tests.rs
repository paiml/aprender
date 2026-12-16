//! Unit tests for #8970 Row PT-6 presentation-layer frame budget enforcer.

use super::*;

#[test]
fn pt6_valid_60fps_frames_pass_and_record_percentiles() {
    let mut tracker = FrameBudgetTracker::new(FrameBudget::default(), DEFAULT_WINDOW_CAPACITY)
        .expect("default budget valid");
    for us in [4_000, 8_500, 12_000, 16_667] {
        tracker
            .check_frame(FrameSample {
                frame_us: us,
                dirty_nodes: 128,
                buffer_bytes: 512 * 1024,
            })
            .expect("60fps frame passes");
    }
    let p = tracker.check_p99().expect("p99 within 60fps budget");
    assert_eq!(p.count, 4);
    assert_eq!(p.p99_us, 16_667);
}

#[test]
fn pt6_frame_time_exceeded_fails_closed() {
    let mut tracker =
        FrameBudgetTracker::new(FrameBudget::default(), 16).expect("default budget valid");
    let err = tracker
        .check_frame(FrameSample {
            frame_us: DEFAULT_FRAME_BUDGET_US + 1,
            dirty_nodes: 10,
            buffer_bytes: 1024,
        })
        .expect_err("over-budget frame must fail closed");
    assert_eq!(
        err,
        FrameBudgetError::FrameTimeExceeded {
            observed_us: DEFAULT_FRAME_BUDGET_US + 1,
            budget_us: DEFAULT_FRAME_BUDGET_US,
        }
    );
}

#[test]
fn pt6_dirty_node_explosion_fails_closed() {
    let mut tracker =
        FrameBudgetTracker::new(FrameBudget::default(), 16).expect("default budget valid");
    let err = tracker
        .check_frame(FrameSample {
            frame_us: 2_000,
            dirty_nodes: DEFAULT_MAX_DIRTY_NODES + 1,
            buffer_bytes: 1024,
        })
        .expect_err("dirty node explosion must fail closed");
    assert_eq!(
        err,
        FrameBudgetError::DirtyNodeExplosion {
            dirty_nodes: DEFAULT_MAX_DIRTY_NODES + 1,
            max_dirty_nodes: DEFAULT_MAX_DIRTY_NODES,
        }
    );
}

#[test]
fn pt6_buffer_growth_exceeded_fails_closed() {
    let mut tracker =
        FrameBudgetTracker::new(FrameBudget::default(), 16).expect("default budget valid");
    let err = tracker
        .check_frame(FrameSample {
            frame_us: 2_000,
            dirty_nodes: 16,
            buffer_bytes: DEFAULT_MAX_BUFFER_BYTES + 1,
        })
        .expect_err("excessive buffer growth must fail closed");
    assert_eq!(
        err,
        FrameBudgetError::BufferGrowthExceeded {
            bytes: DEFAULT_MAX_BUFFER_BYTES + 1,
            max_bytes: DEFAULT_MAX_BUFFER_BYTES,
        }
    );
}

#[test]
fn pt6_zero_budget_and_non_finite_ms_refused() {
    let zero_time = FrameBudget {
        frame_budget_us: 0,
        ..FrameBudget::default()
    };
    assert!(matches!(
        FrameBudgetTracker::new(zero_time, 16),
        Err(FrameBudgetError::InvalidBudget { .. })
    ));
    let zero_dirty = FrameBudget {
        max_dirty_nodes: 0,
        ..FrameBudget::default()
    };
    assert!(matches!(
        FrameBudgetTracker::new(zero_dirty, 16),
        Err(FrameBudgetError::InvalidBudget { .. })
    ));
    let zero_buf = FrameBudget {
        max_buffer_bytes: 0,
        ..FrameBudget::default()
    };
    assert!(matches!(
        FrameBudgetTracker::new(zero_buf, 16),
        Err(FrameBudgetError::InvalidBudget { .. })
    ));
    assert!(matches!(
        FrameBudgetTracker::new(FrameBudget::default(), 0),
        Err(FrameBudgetError::InvalidBudget { .. })
    ));
    for bad_ms in [
        f64::NAN,
        f64::INFINITY,
        -0.0004,
        -1.0,
        18_446_744_073_709_552.0,
    ] {
        assert!(matches!(
            FrameSample::from_millis(bad_ms, 0, 0),
            Err(FrameBudgetError::InvalidBudget { .. })
        ));
    }
}

#[test]
fn pt6_deterministic_nearest_rank_percentiles_and_p99_gate() {
    let mut tracker = FrameBudgetTracker::new(FrameBudget::default(), 100).expect("valid");
    // 100 samples: 100, 200, ..., 10_000 us (inserted in reverse order to test sorting)
    for i in (1u64..=100).rev() {
        tracker.record_frame_us(i * 100);
    }
    let p = tracker.check_p99().expect("p99 9_900 <= 16_667 passes");
    assert_eq!(p.count, 100);
    assert_eq!(p.p50_us, 5_000);
    assert_eq!(p.p95_us, 9_500);
    assert_eq!(p.p99_us, 9_900);

    // Push two spikes exceeding 16_667 us so p99 crosses the budget (rolling window evicts oldest).
    tracker.record_frame_us(25_000);
    tracker.record_frame_us(30_000);
    let err = tracker.check_p99().expect_err("p99 spike must fail closed");
    assert_eq!(
        err,
        FrameBudgetError::FrameTimeExceeded {
            observed_us: 25_000,
            budget_us: DEFAULT_FRAME_BUDGET_US,
        }
    );
}
