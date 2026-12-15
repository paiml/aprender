//! Thread-safe kernel launch counters (compiled unconditionally for CPU-only CI).

use std::collections::BTreeMap;
use std::sync::Mutex;

static KERNEL_LAUNCHES: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());

/// Record a successful kernel launch under `name`.
pub fn record_kernel_launch(name: &str) {
    let mut map = KERNEL_LAUNCHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *map.entry(name.to_owned()).or_insert(0) += 1;
}

/// Return a snapshot of per-kernel launch counts.
#[must_use]
pub fn snapshot_kernel_launches() -> BTreeMap<String, u64> {
    KERNEL_LAUNCHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Reset all kernel launch counters to zero.
pub fn reset_kernel_launches() {
    KERNEL_LAUNCHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}

/// Return the total number of recorded kernel launches.
#[must_use]
pub fn total_kernel_launches() -> u64 {
    KERNEL_LAUNCHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .values()
        .sum()
}
