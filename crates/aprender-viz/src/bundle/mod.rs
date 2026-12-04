//! Parquet bundle (`bundle` feature, APR-MAP-001 MAP-4 slices S1-S3).
//!
//! Synchronous and in-memory: no filesystem access and no clock. Corrupt input is an error,
//! never a panic.

#[cfg(feature = "bundle-build")]
pub mod build;
#[cfg(feature = "bundle-build")]
pub mod cli;
pub mod decode;
pub mod manifest;
pub mod source;
pub mod store;
pub mod verify;
pub mod write;

#[cfg(all(test, feature = "bundle-build"))]
#[path = "build_tests.rs"]
mod build_tests;

#[cfg(all(test, feature = "bundle-build"))]
#[path = "cli_tests.rs"]
mod cli_tests;

#[cfg(test)]
#[path = "decode_tests.rs"]
mod decode_tests;
