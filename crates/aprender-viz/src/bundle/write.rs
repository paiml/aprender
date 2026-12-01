//! Deterministic bundle writer (`bundle` feature, APR-MAP-001 MAP-4 slice S3). RED stub.

use std::collections::BTreeMap;

use arrow_array::RecordBatch;

use super::decode::BundleError;
use super::manifest::PartKind;

/// The `created_by` written into the manifest and into every parquet footer.
pub const CREATED_BY: &str = "aprender-viz bundle v1";

/// Collects parts and writes a bundle. RED stub: nothing is written yet.
pub struct BundleWriter;

impl BundleWriter {
    /// A writer for a bundle with the given hex layout.
    #[must_use]
    pub fn new(_hex_size: f64, _projection: &str) -> Self {
        Self
    }

    /// Add one part. RED stub.
    ///
    /// # Errors
    ///
    /// Not yet refused.
    pub fn add_part(
        &mut self,
        _name: &str,
        _kind: PartKind,
        _table: &str,
        _batches: &[RecordBatch],
    ) -> Result<(), BundleError> {
        Ok(())
    }

    /// Write the manifest bytes and the part bytes. RED stub.
    ///
    /// # Errors
    ///
    /// Not yet refused.
    pub fn finish(self) -> Result<(Vec<u8>, BTreeMap<String, Vec<u8>>), BundleError> {
        Ok((Vec::new(), BTreeMap::new()))
    }
}

#[cfg(test)]
#[path = "write_tests.rs"]
mod write_tests;
