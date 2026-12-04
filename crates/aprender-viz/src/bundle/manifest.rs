//! The bundle manifest (`manifest.json`): parsed with serde, refused field by field.
//!
//! Every refusal names the offending field, so a bad manifest says what to fix.

use std::collections::BTreeMap;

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
    /// Table name the decoded batches are reachable under; not empty.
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
        let manifest: Self =
            serde_json::from_slice(bytes).map_err(|e| BundleError::Json(e.to_string()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Every rule in the design, each refusing with the field that broke it.
    fn validate(&self) -> Result<(), BundleError> {
        self.check_header()?;
        for (i, part) in self.parts.iter().enumerate() {
            check_part(i, part)?;
        }
        check_order(&self.parts)?;
        check_tables(&self.parts)
    }

    fn check_header(&self) -> Result<(), BundleError> {
        if self.format != FORMAT {
            return Err(refuse("format", format!("must be `{FORMAT}`, got `{}`", self.format)));
        }
        if self.version != 1 {
            return Err(refuse("version", format!("must be 1, got {}", self.version)));
        }
        if !(self.hex.size > 0.0 && self.hex.size.is_finite()) {
            return Err(refuse(
                "hex.size",
                format!("must be > 0 and finite, got {}", self.hex.size),
            ));
        }
        Ok(())
    }
}

fn check_part(index: usize, part: &Part) -> Result<(), BundleError> {
    check_part_name(index, &part.name)?;
    if part.table.is_empty() {
        return Err(refuse(format!("parts[{index}].table"), "must not be empty"));
    }
    if !is_sha256_hex(&part.sha256) {
        return Err(refuse(
            format!("parts[{index}].sha256"),
            "must be 64 lowercase hex characters",
        ));
    }
    Ok(())
}

/// Sorting makes duplicates adjacent, so one pass over neighbours finds both.
fn check_order(parts: &[Part]) -> Result<(), BundleError> {
    for (i, pair) in parts.windows(2).enumerate() {
        let (prev, next) = (&pair[0].name, &pair[1].name);
        if prev == next {
            return Err(refuse(format!("parts[{}].name", i + 1), format!("duplicates `{next}`")));
        }
        if prev > next {
            return Err(refuse("parts", "must be sorted by name"));
        }
    }
    Ok(())
}

/// A table names exactly one part, eager or lazy, so `Bundle::lazy` can look a table up
/// unambiguously.
fn check_tables(parts: &[Part]) -> Result<(), BundleError> {
    let mut owner: BTreeMap<&str, &str> = BTreeMap::new();
    for (i, part) in parts.iter().enumerate() {
        if let Some(first) = owner.insert(part.table.as_str(), part.name.as_str()) {
            return Err(refuse(
                format!("parts[{i}].table"),
                format!(
                    "table `{}` of part `{}` is already used by part `{first}`",
                    part.table, part.name
                ),
            ));
        }
    }
    Ok(())
}

const FORMAT: &str = "apr-map-bundle";

fn refuse(field: impl Into<String>, reason: impl Into<String>) -> BundleError {
    BundleError::Manifest { field: field.into(), reason: reason.into() }
}

fn check_part_name(index: usize, name: &str) -> Result<(), BundleError> {
    let field = format!("parts[{index}].name");
    if name.is_empty() {
        return Err(refuse(field, "must not be empty"));
    }
    if let Some(c) = name.chars().find(|c| c.is_control()) {
        return Err(refuse(
            field,
            format!("must not contain control character U+{:04X}", c as u32),
        ));
    }
    if name.contains('\\') {
        return Err(refuse(field, "must not contain `\\`"));
    }
    if name.contains(':') {
        return Err(refuse(field, "must not contain `:`"));
    }
    // The browser loader fetches `{base}/{name}` as a URL: `%` smuggles percent-encoded dot
    // segments (`%2e%2e`), `?` and `#` change which resource is fetched. Refuse them so the
    // native file path and the URL always name the same bytes.
    if let Some(c) = name.chars().find(|c| matches!(c, '%' | '?' | '#')) {
        return Err(refuse(field, format!("must not contain `{c}` (URL-significant)")));
    }
    check_segments(&field, name)
}

/// Each `/`-separated segment is checked on its own: `a..b.parquet` is a name, `a/../b` is not.
/// A leading `/`, a trailing `/` and a doubled `/` all produce an empty segment.
fn check_segments(field: &str, name: &str) -> Result<(), BundleError> {
    for segment in name.split('/') {
        match segment {
            "" => {
                return Err(refuse(
                    field,
                    "must not contain an empty segment (`/` at an end, or `//`)",
                ))
            }
            "." => return Err(refuse(field, "must not contain a `.` segment")),
            ".." => return Err(refuse(field, "must not contain a `..` segment")),
            _ => {}
        }
    }
    Ok(())
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(test)]
#[path = "manifest_tests.rs"]
mod manifest_tests;
