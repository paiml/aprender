//! Parquet bundle decode (`bundle` feature, APR-MAP-001 MAP-4 slice S1).
//!
//! Synchronous and in-memory: no filesystem access and no clock. Corrupt input is an error,
//! never a panic.

pub mod decode;

#[cfg(test)]
#[path = "decode_tests.rs"]
mod decode_tests;
