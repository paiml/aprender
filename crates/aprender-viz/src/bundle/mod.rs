//! Parquet bundle (`bundle` feature, APR-MAP-001 MAP-4 slices S1-S3).
//!
//! Synchronous and in-memory: no filesystem access and no clock. Corrupt input is an error,
//! never a panic.

pub mod decode;
pub mod manifest;
pub mod source;
pub mod verify;
pub mod write;

#[cfg(test)]
#[path = "decode_tests.rs"]
mod decode_tests;
