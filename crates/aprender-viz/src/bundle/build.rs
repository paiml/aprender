//! Bundle builder (`bundle-build` feature, APR-MAP-001 MAP-4 slice S4). Native only: the browser
//! never builds bundles, it only opens them.
//!
//! Shapes and a CSV go in; the parts of a bundle come out, written through [`BundleWriter`].
//! RED stub: every input is refused until the builder lands.

use std::collections::BTreeMap;

use super::decode::BundleError;

/// Which shapes format the input text is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapesFormat {
    /// GeoJSON text.
    GeoJson,
    /// TopoJSON text.
    TopoJson,
}

/// Everything the builder needs.
#[derive(Debug, Clone, Copy)]
pub struct BuildInput<'a> {
    /// Shapes text, GeoJSON or TopoJSON.
    pub shapes: &'a str,
    /// Which format `shapes` is in.
    pub shapes_format: ShapesFormat,
    /// The feature property that joins a shape to a CSV key, e.g. `iso_a3`.
    pub join_property: &'a str,
    /// The CSV text.
    pub csv: &'a str,
    /// The CSV column that holds the join key.
    pub key_column: &'a str,
    /// The CSV columns to carry as values.
    pub value_columns: &'a [&'a str],
    /// Hex circumradius, in projected units.
    pub hex_radius: f64,
}

/// A built bundle: the manifest bytes and every part, keyed by part name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltBundle {
    /// The manifest JSON bytes.
    pub manifest: Vec<u8>,
    /// Part bytes, keyed by part name.
    pub parts: BTreeMap<String, Vec<u8>>,
    /// Sum of the gzip lengths of the eager parts at level 9. Recorded, not gated.
    pub eager_gzip_bytes: u64,
}

/// Build a bundle from shapes and CSV. RED: not implemented yet.
///
/// # Errors
///
/// Always refuses, until the builder is implemented.
pub fn build_bundle(_input: &BuildInput) -> Result<BuiltBundle, BundleError> {
    Err(BundleError::Manifest {
        field: "build".into(),
        reason: "bundle builder is not implemented".into(),
    })
}
