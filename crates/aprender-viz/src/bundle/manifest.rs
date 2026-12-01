//! The bundle manifest (`manifest.json`): parsed with serde, refused field by field.
//!
//! Every refusal names the offending field, so a bad manifest says what to fix.

use serde::{Deserialize, Serialize};

use super::decode::BundleError;

/// The manifest of a map bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// Must be `apr-map-bundle`.
    pub format: String,
    /// Must be `1`.
    pub version: u32,
    /// Free-form producer identity, recorded and never checked.
    pub created_by: String,
    /// Hex-grid layout parameters.
    pub hex: Hex,
    /// Parts, sorted by name, names unique.
    pub parts: Vec<Part>,
}

/// Hex-grid layout parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hex {
    /// Hex circumradius; must be `> 0` and finite.
    pub size: f64,
    /// Projection name, recorded and never checked here.
    pub projection: String,
}

/// Whether a part is fetched and decoded at open, or only on first `lazy()` use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartKind {
    /// Verified and decoded by `Bundle::open`.
    Eager,
    /// Never touched by `Bundle::open`; verified and decoded on first use.
    Lazy,
}

/// One part of the bundle: a parquet file and its integrity record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Part {
    /// Unique part name; not empty, not absolute, no `..`.
    pub name: String,
    /// Eager or lazy.
    pub kind: PartKind,
    /// Table name the decoded batches are reachable under.
    pub table: String,
    /// Exact byte length of the part.
    pub bytes: u64,
    /// Row count, recorded and never checked here.
    pub rows: u64,
    /// Column names and types, recorded and never checked here.
    pub columns: Vec<Column>,
    /// SHA-256 of the part bytes: 64 lowercase hex characters.
    pub sha256: String,
}

/// One column of a part.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Column {
    /// Column name.
    pub name: String,
    /// Column type name, e.g. `Utf8`.
    #[serde(rename = "type")]
    pub column_type: String,
}

impl Manifest {
    /// Parse and validate manifest bytes.
    ///
    /// # Errors
    ///
    /// [`BundleError::Json`] when the bytes are not the manifest schema;
    /// [`BundleError::Manifest`] naming the field when a validation rule fails.
    pub fn parse(bytes: &[u8]) -> Result<Self, BundleError> {
        todo!("MAP-4 S2 RED: Manifest::parse is not implemented yet")
    }
}

#[cfg(test)]
#[path = "manifest_tests.rs"]
mod manifest_tests;
