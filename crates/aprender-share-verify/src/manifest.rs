use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Supported artifact classes in `VERIFY.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BundleKind {
    Simulation,
    Model,
    Wasm,
    Notebook,
}

impl BundleKind {
    /// Canonical lowercase representation used in RDF triples and attestations.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simulation => "simulation",
            Self::Model => "model",
            Self::Wasm => "wasm",
            Self::Notebook => "notebook",
        }
    }
}

impl std::fmt::Display for BundleKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strict schema for `VERIFY.toml` and `<slug>.verify.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifyManifest {
    pub slug: String,
    pub kind: BundleKind,
    pub version: String,
    pub rev: String,
    #[serde(default)]
    pub archive: Option<String>,
    #[serde(default)]
    pub archive_sha256: Option<String>,
    pub assets: BTreeMap<String, String>,
    pub max_gzip_bytes: u64,
    pub replay_seed: u64,
    pub replay_hash: String,
    pub zero_js: bool,
    pub no_panic: bool,
    pub title: String,
    pub summary: String,
    pub canonical_url: String,
    pub og_image: String,
}

/// Resolved file paths for either per-bundle directory layout or flat `<slug>.*` layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleLayout {
    pub root_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub contract_path: PathBuf,
    pub shapes_path: PathBuf,
    pub ontology_path: Option<PathBuf>,
    pub is_flat: bool,
}

/// Resolve `<target>` (bundle dir, `VERIFY.toml`, or `<slug>.verify.toml`) to its 3-file layout.
///
/// # Errors
///
/// Returns `Err` if `<target>` has an unsupported extension or empty stem.
pub fn resolve_bundle_layout(target: &Path) -> Result<BundleLayout, String> {
    if let Ok(meta) = std::fs::symlink_metadata(target) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "symlink forbidden for bundle target `{}`",
                target.display()
            ));
        }
    }
    if target.is_dir() {
        let ontology = target.join("ontology.yaml");
        return Ok(BundleLayout {
            root_dir: target.to_path_buf(),
            manifest_path: target.join("VERIFY.toml"),
            contract_path: target.join("contract.yaml"),
            shapes_path: target.join("shapes.yaml"),
            ontology_path: std::fs::symlink_metadata(&ontology)
                .is_ok()
                .then_some(ontology),
            is_flat: false,
        });
    }

    let root_dir = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("invalid bundle target path `{}`", target.display()))?;
    let ontology = root_dir.join("ontology.yaml");
    let ontology_path = std::fs::symlink_metadata(&ontology)
        .is_ok()
        .then_some(ontology);

    if file_name == "VERIFY.toml" {
        return Ok(BundleLayout {
            root_dir: root_dir.clone(),
            manifest_path: target.to_path_buf(),
            contract_path: root_dir.join("contract.yaml"),
            shapes_path: root_dir.join("shapes.yaml"),
            ontology_path,
            is_flat: false,
        });
    }

    if let Some(slug) = file_name.strip_suffix(".verify.toml") {
        if slug.is_empty() {
            return Err(format!("empty bundle slug in `{file_name}`"));
        }
        return Ok(BundleLayout {
            root_dir: root_dir.clone(),
            manifest_path: target.to_path_buf(),
            contract_path: root_dir.join(format!("{slug}.contract.yaml")),
            shapes_path: root_dir.join(format!("{slug}.shapes.yaml")),
            ontology_path,
            is_flat: true,
        });
    }

    Err(format!(
        "unsupported bundle target `{}`: expected a directory, VERIFY.toml, or <slug>.verify.toml",
        target.display()
    ))
}

/// Case-insensitive file extension predicate via [`Path::extension`].
#[must_use]
pub fn has_ext(path: &str, expected: &str) -> bool {
    Path::new(path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(expected))
}

/// Returns `true` iff `path` is a clean relative path with no traversal, root, or backslashes.
#[must_use]
pub fn is_safe_rel_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') || path.contains('\0') {
        return false;
    }
    Path::new(path)
        .components()
        .all(|c| matches!(c, Component::Normal(_)))
}

/// Returns `true` iff `s` has exact `expected_len` lowercase hexadecimal ASCII characters.
#[must_use]
pub fn is_lower_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Compute lowercase 64-hex SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Returns `true` when `text` contains the standalone word `proven` (case-insensitive).
/// Schema identifiers like `provenance` or `PROVENANCE` are not matched.
#[must_use]
pub fn contains_banned_proven_word(text: &str) -> bool {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok.eq_ignore_ascii_case("proven"))
}

/// Scan `text` for whole-word SATD markers (`TODO`, `FIXME`, `HACK`).
#[must_use]
pub fn find_satd(text: &str) -> Option<&'static str> {
    for tok in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        match tok {
            "TODO" => return Some("TODO"),
            "FIXME" => return Some("FIXME"),
            "HACK" => return Some("HACK"),
            _ => {}
        }
    }
    None
}

/// Serialize `val` to canonical JSON bytes, propagating serialization errors loudly.
///
/// # Errors
///
/// Returns `Err` if `serde_json::to_vec` fails.
pub fn to_canonical_json_bytes<T: serde::Serialize>(val: &T) -> Result<Vec<u8>, String> {
    serde_json::to_vec(val).map_err(|e| format!("JSON serialization error: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_kind_and_layout_cover_all_forms() {
        for (kind, s) in [
            (BundleKind::Simulation, "simulation"),
            (BundleKind::Model, "model"),
            (BundleKind::Wasm, "wasm"),
            (BundleKind::Notebook, "notebook"),
        ] {
            assert_eq!(kind.as_str(), s);
            assert_eq!(kind.to_string(), s);
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let l_dir = resolve_bundle_layout(dir.path()).expect("dir layout");
        assert!(!l_dir.is_flat);
        assert_eq!(l_dir.manifest_path, dir.path().join("VERIFY.toml"));
        assert!(l_dir.ontology_path.is_none());

        std::fs::write(dir.path().join("ontology.yaml"), "schema: x\n").expect("write ont");
        let v_path = dir.path().join("VERIFY.toml");
        let l_v = resolve_bundle_layout(&v_path).expect("VERIFY.toml layout");
        assert!(!l_v.is_flat);
        assert_eq!(l_v.ontology_path, Some(dir.path().join("ontology.yaml")));

        let flat_path = dir.path().join("demo.verify.toml");
        let l_flat = resolve_bundle_layout(&flat_path).expect("flat layout");
        assert!(l_flat.is_flat);
        assert_eq!(l_flat.contract_path, dir.path().join("demo.contract.yaml"));
        assert_eq!(l_flat.shapes_path, dir.path().join("demo.shapes.yaml"));

        let bad_flat = dir.path().join("other.toml");
        assert!(resolve_bundle_layout(&bad_flat).is_err());

        assert!(resolve_bundle_layout(Path::new(".verify.toml")).is_err());
        assert!(resolve_bundle_layout(Path::new("bad.yaml")).is_err());
        assert!(resolve_bundle_layout(Path::new("nonexistent/..")).is_err());
        assert!(has_ext("model.WASM", "wasm"));
    }

    struct FailSer;
    impl serde::Serialize for FailSer {
        fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom("cannot serialize"))
        }
    }

    #[test]
    fn path_hex_proven_and_satd_helpers_behave_strictly() {
        assert!(is_safe_rel_path("dist/sim.wasm"));
        assert!(!is_safe_rel_path(""));
        assert!(!is_safe_rel_path("/abs/file.wasm"));
        assert!(!is_safe_rel_path("../escape.wasm"));
        assert!(!is_safe_rel_path("sub\\win.wasm"));
        assert!(!is_safe_rel_path("a\0b"));
        assert!(!is_safe_rel_path("./dot"));

        let empty_sha = sha256_hex(b"");
        assert_eq!(
            empty_sha,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert!(is_lower_hex(&empty_sha, 64));
        assert!(!is_lower_hex(&empty_sha.to_ascii_uppercase(), 64));
        assert!(!is_lower_hex("abc", 4));

        assert!(contains_banned_proven_word("This engine is Proven safe."));
        assert!(!contains_banned_proven_word("provenance metadata"));
        assert!(!contains_banned_proven_word("PROVENANCE.toml"));

        assert_eq!(find_satd("// TODO: fix"), Some("TODO"));
        assert_eq!(find_satd("# FIXME"), Some("FIXME"));
        assert_eq!(find_satd("/* HACK */"), Some("HACK"));
        assert_eq!(find_satd("biohacking primer"), None);

        assert!(to_canonical_json_bytes(&FailSer).is_err());
        assert!(to_canonical_json_bytes(&"ok").is_ok());
    }
}
