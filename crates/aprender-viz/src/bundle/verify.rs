//! Open a bundle: verify every eager part, decode it, and serve lazy parts on first use.
//!
//! Order is the contract. Every eager part is fetched and hash-checked before any eager part is
//! decoded, so bytes that fail the hash are never parsed. A lazy part is never fetched by
//! `open`; it is fetched, verified and decoded at most once, and its result (even an error) is
//! cached, so the source is asked for it exactly once.

use std::cell::OnceCell;
use std::collections::BTreeMap;

use arrow_array::RecordBatch;

use super::decode::{decode_parquet, BundleError, Mismatch};
use super::manifest::{Manifest, Part, PartKind};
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
        let manifest = Manifest::parse(manifest_bytes)?;

        // Phase 1: fetch and hash-check every eager part. Nothing is decoded in this phase.
        let mut verified: Vec<(String, Vec<u8>)> = Vec::new();
        for part in manifest.parts.iter().filter(|p| p.kind == PartKind::Eager) {
            verified.push((part.table.clone(), fetch_verified(&source, part)?));
        }

        // Phase 2: decode, only once every eager part has passed phase 1.
        let mut eager = BTreeMap::new();
        for (table, bytes) in verified {
            eager.insert(table, decode_parquet(&bytes)?);
        }

        let lazy = manifest
            .parts
            .iter()
            .filter(|p| p.kind == PartKind::Lazy)
            .map(|p| (p.name.clone(), OnceCell::new()))
            .collect();
        Ok(Self { manifest, source, eager, lazy })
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
        // The manifest gives each table to exactly one part, so a single lookup is unambiguous.
        let part = self
            .manifest
            .parts
            .iter()
            .find(|p| p.table == table)
            .filter(|p| p.kind == PartKind::Lazy)
            .ok_or_else(|| BundleError::NoTable { table: table.to_string() })?;
        let cell = self.lazy.get(&part.name).expect("open gives every lazy part a cell");
        // The closure runs at most once per cell; its error is cached like a success.
        cell.get_or_init(|| {
            fetch_verified(&self.source, part).and_then(|bytes| decode_parquet(&bytes))
        })
        .as_ref()
        .map(Vec::as_slice)
        .map_err(Clone::clone)
    }
}

/// Fetch one part and check its length, then its SHA-256, against the manifest entry.
fn fetch_verified<S: PartSource>(source: &S, part: &Part) -> Result<Vec<u8>, BundleError> {
    let bytes = source.fetch(&part.name)?;
    if bytes.len() as u64 != part.bytes {
        return Err(BundleError::PartMismatch { name: part.name.clone(), what: Mismatch::Length });
    }
    if crate::manifest::digest_bytes(&bytes) != part.sha256 {
        return Err(BundleError::PartMismatch { name: part.name.clone(), what: Mismatch::Sha256 });
    }
    Ok(bytes)
}

#[cfg(test)]
#[path = "verify_tests.rs"]
mod verify_tests;
