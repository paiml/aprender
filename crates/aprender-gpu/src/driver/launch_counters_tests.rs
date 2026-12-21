use std::sync::Mutex;

use super::*;

static TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn record_and_snapshot_tracks_distinct_and_repeated_launches() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_kernel_launches();

    record_kernel_launch("rmsnorm");
    assert_eq!(snapshot_kernel_launches().get("rmsnorm"), Some(&1));

    record_kernel_launch("rmsnorm");
    record_kernel_launch("gemv");
    let snap = snapshot_kernel_launches();
    assert_eq!(snap.get("rmsnorm"), Some(&2));
    assert_eq!(snap.get("gemv"), Some(&1));
    assert_eq!(total_kernel_launches(), 3);

    reset_kernel_launches();
    assert!(snapshot_kernel_launches().is_empty());
    assert_eq!(total_kernel_launches(), 0);
}

#[test]
fn saturating_counter_and_total_never_wrap_or_panic_at_u64_max() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_kernel_launches();

    {
        let mut map = KERNEL_LAUNCHES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.insert("hot_kernel".to_owned(), u64::MAX);
        map.insert("other_kernel".to_owned(), 7);
    }

    // Incrementing an already-saturated entry must stay at u64::MAX without wrapping/panicking.
    record_kernel_launch("hot_kernel");
    assert_eq!(
        snapshot_kernel_launches().get("hot_kernel"),
        Some(&u64::MAX)
    );
    // Summing u64::MAX + 7 must saturate at u64::MAX without wrapping/panicking.
    assert_eq!(total_kernel_launches(), u64::MAX);

    reset_kernel_launches();
}
