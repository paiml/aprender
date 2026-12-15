//! Thread-safe kernel launch counters (compiled unconditionally for CPU-only CI).

use std::collections::BTreeMap;
use std::sync::Mutex;

static KERNEL_LAUNCHES: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());

/// Record a successful kernel launch under `name`.
pub fn record_kernel_launch(name: &str) {
    if let Ok(mut map) = KERNEL_LAUNCHES.lock() {
        *map.entry(name.to_owned()).or_insert(0) += 1;
    }
}

/// Return a snapshot of per-kernel launch counts.
#[must_use]
pub fn snapshot_kernel_launches() -> BTreeMap<String, u64> {
    KERNEL_LAUNCHES
        .lock()
        .map(|map| map.clone())
        .unwrap_or_default()
}

/// Reset all kernel launch counters to zero.
pub fn reset_kernel_launches() {
    if let Ok(mut map) = KERNEL_LAUNCHES.lock() {
        map.clear();
    }
}

/// Return the total number of recorded kernel launches.
#[must_use]
pub fn total_kernel_launches() -> u64 {
    KERNEL_LAUNCHES
        .lock()
        .map(|map| map.values().sum())
        .unwrap_or(0)
}
