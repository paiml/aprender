//! Tuner module tests.
//!
//! Organized into focused test groups:
//! - `model_accuracy`: Tests F001-F020 for model prediction accuracy
//! - `feature_engineering`: Tests F021-F040 for feature normalization
//! - `training_data`: Tests F041-F060 for training data validation
//! - `integration`: Tests F061-F080 for component integration
//! - `generalization`: Tests F081-F100 for model generalization
//! - `classifiers`: Additional classifier and bottleneck tests
//! - `coverage`: Additional coverage for builder, error, and config tests

mod classifiers;
mod coverage;
mod data_collector_coverage;
mod evolution;
mod feature_engineering;
mod generalization;
mod integration;
mod model_accuracy;
mod training_data;

/// Return a process- and invocation-unique temp path under `std::env::temp_dir()`
/// so parallel unit tests never race on shared `/tmp/trueno_test_*` directories.
pub(super) fn unique_temp_path(tag: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("trueno_test_{tag}_{}_{}", std::process::id(), seq))
}
