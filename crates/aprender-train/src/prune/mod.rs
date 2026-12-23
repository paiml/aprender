//! Neural network pruning schedules, configuration, and calibration helpers for Entrenar
//!
//! This module provides pruning schedules, calibration collectors, and sparse
//! export helpers. `PruningCallback` and `PruneTrainer` do not hold a model and
//! refuse execution rather than simulating pruning; apply real pruning with
//! `apr prune` or `aprender::pruning`.
//!
//! - **Pruning Schedules**: OneShot, Gradual, and Cubic sparsity schedules
//! - **Calibration Collector**: Welford activation statistics for Wanda/SparseGPT
//! - **Sparse Export**: Sparse tensor packaging helpers
//!
//! # References
//!
//! - Han, S., et al. (2015). Learning both weights and connections. NeurIPS.
//! - Sun, M., et al. (2023). A simple and effective pruning approach. arXiv:2306.11695.
//! - Zhu, M., & Gupta, S. (2017). To prune, or not to prune. arXiv:1710.01878.

mod calibrate;
mod callback;
mod config;
mod data_loader;
#[cfg(test)]
mod falsification_checklist;
#[cfg(test)]
mod golden_traces;
mod pipeline;
mod schedule;
#[cfg(test)]
mod snapshot_tests;
mod trainer_integration;

pub use calibrate::{CalibrationCollector, CalibrationConfig};
pub use callback::PruningCallback;
pub use config::{PruneMethod, PruningConfig, SparsityPatternConfig};
pub use data_loader::{CalibrationDataConfig, CalibrationDataLoader};
pub use pipeline::{PruneFinetunePipeline, PruningMetrics, PruningStage};
pub use schedule::PruningSchedule;
pub use trainer_integration::{PruneTrainer, PruneTrainerConfig};
