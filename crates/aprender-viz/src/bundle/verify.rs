//! Open a bundle: verify every eager part, decode it, and serve lazy parts on first use.
//!
//! Order is the contract. Every eager part is fetched and hash-checked before any eager part is
//! decoded, so bytes that fail the hash are never parsed. A lazy part is never fetched by
//! `open`; it is fetched, verified and decoded at most once, and its result (even an error) is
//! cached, so the source is asked for it exactly once.

use std::cell::OnceCell;
use std::collections::BTreeMap;

use arrow_array::RecordBatch;

use super::decode::BundleError;
use super::manifest::Manifest;
use super::source::PartSource;

/// An opened bundle.
pub struct Bundle<S: PartSource> {
    manifest: Manifest,
    source: S,
    /// Decoded eager parts, keyed by table name.
    eager: BTreeMap<String, Vec<RecordBatch>>,
    /// One cell per lazy part, keyed by part name; filled on first `lazy()` use.
    lazy: BTreeMap<String, OnceCell<Result<Vec<RecordBatch>, BundleError>>>,
}

impl<S: PartSource> Bundle<S> {
    /// Parse the manifest, verify and decode every eager part, and leave lazy parts unfetched.
    ///
    /// # Errors
    ///
    /// Any manifest refusal, a [`BundleError::MissingPart`] or [`BundleError::PartMismatch`]
    /// for an eager part, or [`BundleError::Decode`] for an eager part that verified but is not
    /// parquet.
    pub fn open(manifest_bytes: &[u8], source: S) -> Result<Self, BundleError> {
        todo!("MAP-4 S2 RED: Bundle::open is not implemented yet ({})", manifest_bytes.len())
    }

    /// The verified manifest.
    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// The decoded batches of an eager table, if the manifest has one.
    #[must_use]
    pub fn eager(&self, table: &str) -> Option<&[RecordBatch]> {
        self.eager.get(table).map(Vec::as_slice)
    }

    /// The batches of a lazy table. The first call fetches, verifies and decodes the part; later
    /// calls return the cached result, including a cached error. The source is never asked twice.
    ///
    /// # Errors
    ///
    /// [`BundleError::NoTable`] when no lazy part has this table name; otherwise the error the
    /// first fetch produced, which is returned again on every later call.
    pub fn lazy(&self, table: &str) -> Result<&[RecordBatch], BundleError> {
        todo!("MAP-4 S2 RED: Bundle::lazy is not implemented yet ({table})")
    }
}

#[cfg(test)]
#[path = "verify_tests.rs"]
mod verify_tests;
