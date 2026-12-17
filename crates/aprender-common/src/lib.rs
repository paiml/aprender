//! Shared utilities for the Batuta stack.
//!
//! Provides consistent formatting, system information, and display helpers
//! used across pmat, trueno-viz, aprender, and other Batuta crates.
//!
//! # Modules
//!
//! - [`fmt`] — Byte, percentage, duration, and number formatting
//! - [`sys`] — System information (cgroup detection, CPU info)
//! - [`display`] — Column alignment, truncation, and builder traits
//! - `cli_roles` — typed CLI argument roles (feature `cli-roles`, #3745)

// `.unwrap()` is banned in production via workspace `.clippy.toml`, but is
// idiomatic in `#[cfg(test)]` assertions. Allow it only under `cfg(test)`.
#![cfg_attr(test, allow(clippy::disallowed_methods))]

#[cfg(feature = "cli-roles")]
pub mod cli_roles;
pub mod commit_sha;
pub mod compression;
pub use commit_sha::{CommitSha, InvalidCommitSha};
pub mod display;
pub mod fmt;
pub mod hardware_tuple;
pub use hardware_tuple::{HardwareCell, HardwareReceipt, HardwareReceiptError, MeasurementState};
pub mod math;
pub mod sys;
