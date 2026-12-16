//! Sovereign Local Hub artifact kinds & BLAKE3 Merkle bundle manifests (`HUB-01`, `#8662`).

use crate::error::{PachaError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;
use std::str::FromStr;

/// The 5 sovereign Hub artifact kinds (`pacha://`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HubArtifactKind {
    Model,
    Dataset,
    Recipe,
    Space,
    Visualization,
}

impl HubArtifactKind {
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Dataset => "dataset",
            Self::Recipe => "recipe",
            Self::Space => "space",
            Self::Visualization => "visualization",
        }
    }
}

impl fmt::Display for HubArtifactKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for HubArtifactKind {
    type Err = PachaError;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "model" => Ok(Self::Model),
            "dataset" => Ok(Self::Dataset),
            "recipe" => Ok(Self::Recipe),
            "space" => Ok(Self::Space),
            "visualization" => Ok(Self::Visualization),
            _ => Err(PachaError::Validation(format!("unknown hub artifact kind: '{s}'"))),
        }
    }
}

/// One content-addressed file inside a sovereign Hub bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleEntry {
    pub rel_path: String,
    pub size_bytes: u64,
    pub blake3: String,
}

impl BundleEntry {
    /// Builds a validated [`BundleEntry`] from `rel_path` and raw file `bytes`.
    pub fn from_bytes(rel_path: impl Into<String>, bytes: &[u8]) -> Result<Self> {
        let rel_path = rel_path.into();
        validate_rel_path(&rel_path)?;
        Ok(Self {
            rel_path,
            size_bytes: bytes.len() as u64,
            blake3: blake3::hash(bytes).to_hex().to_string(),
        })
    }
}

/// Validates a bundle-relative POSIX path: refuses empty, absolute, backslash, drive-colon, NUL, or `..` segments.
pub fn validate_rel_path(path: &str) -> Result<()> {
    if path.is_empty()
        || path.starts_with('/')
        || path.contains('\\')
        || path.contains(':')
        || path.contains('\0')
        || path.split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(PachaError::Validation(format!("unsafe bundle path refused: '{path}'")));
    }
    Ok(())
}

/// Deterministic BLAKE3 Merkle bundle manifest for `Space`, `Visualization`, or any Hub artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleManifest {
    pub schema_version: u32,
    pub kind: HubArtifactKind,
    pub name: String,
    pub version: String,
    pub entries: Vec<BundleEntry>,
    pub merkle_root: String,
}

impl BundleManifest {
    /// Builds a canonical sorted [`BundleManifest`] and computes its BLAKE3 `merkle_root`.
    pub fn build(
        kind: HubArtifactKind,
        name: impl Into<String>,
        version: impl Into<String>,
        mut entries: Vec<BundleEntry>,
    ) -> Result<Self> {
        let name = name.into();
        let version = version.into();
        if name.trim().is_empty()
            || version.trim().is_empty()
            || name.contains('\0')
            || version.contains('\0')
        {
            return Err(PachaError::Validation(
                "bundle name and version must be non-empty without NUL bytes".into(),
            ));
        }
        entries.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        let mut seen = BTreeSet::new();
        for e in &entries {
            validate_rel_path(&e.rel_path)?;
            if e.blake3.len() != 64
                || !e.blake3.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            {
                return Err(PachaError::Validation(format!(
                    "invalid blake3 hex for '{}'",
                    e.rel_path
                )));
            }
            if !seen.insert(e.rel_path.as_str()) {
                return Err(PachaError::Validation(format!(
                    "duplicate bundle path: '{}'",
                    e.rel_path
                )));
            }
        }
        let merkle_root = compute_merkle_root(kind, &name, &version, &entries);
        Ok(Self { schema_version: 1, kind, name, version, entries, merkle_root })
    }

    /// Recomputes and verifies `schema_version`, `merkle_root`, and every entry invariant.
    pub fn verify_integrity(&self) -> Result<()> {
        if self.schema_version != 1 {
            return Err(PachaError::Validation(format!(
                "unsupported bundle schema_version: {}",
                self.schema_version
            )));
        }
        let rebuilt =
            Self::build(self.kind, self.name.clone(), self.version.clone(), self.entries.clone())?;
        if rebuilt.merkle_root != self.merkle_root {
            return Err(PachaError::Validation(format!(
                "merkle_root mismatch: expected {}, got {}",
                rebuilt.merkle_root, self.merkle_root
            )));
        }
        Ok(())
    }
}

fn hash_len_str(h: &mut blake3::Hasher, s: &str) {
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

/// Computes the canonical BLAKE3 Merkle root over sorted `(rel_path, size_bytes, blake3)` leaves.
#[must_use]
pub fn compute_merkle_root(
    kind: HubArtifactKind,
    name: &str,
    version: &str,
    sorted_entries: &[BundleEntry],
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"pacha-bundle-v1\0");
    h.update(&1u32.to_le_bytes());
    hash_len_str(&mut h, kind.as_str());
    hash_len_str(&mut h, name);
    hash_len_str(&mut h, version);
    h.update(&(sorted_entries.len() as u64).to_le_bytes());
    for e in sorted_entries {
        h.update(b"\x1e");
        hash_len_str(&mut h, &e.rel_path);
        h.update(&e.size_bytes.to_le_bytes());
        hash_len_str(&mut h, &e.blake3);
    }
    h.finalize().to_hex().to_string()
}
