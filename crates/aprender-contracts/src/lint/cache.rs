//! PV-ENT-03: Cryptographic, atomic content-addressable lint cache.
//!
//! Replaces `DefaultHasher` + non-atomic `fs::write` with length-prefixed SHA-256
//! over `(pv_build_id, yaml_sha256, artifact_sha256, rule_config, binding_sha256,
//! ontology_sha256)`, atomic temp+rename writes, and explicit `clean: false` trust
//! taint on any cache hit (use `--no-cache` for cold-recheck `clean: true` verdicts).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::finding::LintFinding;

/// Build identity mixed into every cache key so `pv` upgrades invalidate stale entries.
pub const PV_BUILD_ID: &str = concat!(env!("CARGO_PKG_NAME"), "@", env!("CARGO_PKG_VERSION"));

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// All cryptographic inputs that uniquely determine a cached lint result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheKeyInput<'a> {
    pub pv_build_id: &'a str,
    pub yaml_sha256: &'a str,
    pub artifact_sha256: &'a str,
    pub rule_config: &'a str,
    pub binding_sha256: &'a str,
    pub ontology_sha256: &'a str,
}

/// Cache entry for one contract's lint results (integrity-checked via `payload_sha256`).
#[derive(Debug, Serialize, Deserialize)]
#[rustfmt::skip]
pub struct CacheEntry { pub content_hash: String, pub payload_sha256: String, pub findings: Vec<LintFinding> }

/// Trust provenance derived from cache usage (`clean: false` on any cache hit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[rustfmt::skip]
pub struct CacheTrust { pub clean: bool, pub cache_hits: usize }

#[rustfmt::skip]
impl Default for CacheTrust { fn default() -> Self { Self { clean: true, cache_hits: 0 } } }

/// Cache statistics.
#[derive(Debug, Clone, Default)]
#[rustfmt::skip]
pub struct CacheStats { pub total: usize, pub hits: usize, pub misses: usize }

impl CacheStats {
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.hits as f64 / self.total as f64
        }
    }

    /// Derive cache trust provenance: any cache hit taints `clean = false` unless cold-rechecked.
    #[must_use]
    pub const fn trust(&self, cold_recheck: bool) -> CacheTrust {
        CacheTrust {
            clean: cold_recheck || self.hits == 0,
            cache_hits: if cold_recheck { 0 } else { self.hits },
        }
    }
}

/// Compute lowercase hex SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Compute length-prefixed SHA-256 cache key across all 6 provenance inputs.
#[must_use]
pub fn compute_cache_key(input: &CacheKeyInput<'_>) -> String {
    let mut h = Sha256::new();
    for field in [
        input.pv_build_id,
        input.yaml_sha256,
        input.artifact_sha256,
        input.rule_config,
        input.binding_sha256,
        input.ontology_sha256,
    ] {
        h.update((field.len() as u64).to_le_bytes());
        h.update(field.as_bytes());
    }
    format!("{:x}", h.finalize())
}

/// The key inputs every contract of one run shares: the binding file and the ontology files, read and hashed once.
#[derive(Debug, Clone)]
pub struct KeyContext<'a> {
    contract_dir: &'a Path,
    binding_sha256: String,
    ontology_sha256: String,
}

impl<'a> KeyContext<'a> {
    /// Hash the binding file and `contract_dir`'s ontology files as they are now.
    #[must_use]
    #[rustfmt::skip]
    pub fn new(contract_dir: &'a Path, binding_path: Option<&Path>) -> Self {
        let binding_sha256 = match binding_path { None => "none".into(), Some(p) => std::fs::read(p).map(|b| sha256_hex(&b)).unwrap_or_else(|_| format!("missing:{}", p.display())) };
        let mut ont_hasher = Sha256::new();
        for name in ["ontology.yaml", "ontology.ofn", "tbox-report.json"] {
            if let Ok(b) = std::fs::read(contract_dir.join(name)) { ont_hasher.update((name.len() as u64).to_le_bytes()); ont_hasher.update(name.as_bytes()); ont_hasher.update((b.len() as u64).to_le_bytes()); ont_hasher.update(&b); }
        }
        let ontology_sha256 = format!("{:x}", ont_hasher.finalize());
        Self { contract_dir, binding_sha256, ontology_sha256 }
    }

    /// The full provenance key of one contract: `yaml_content` is its text and `doc` that text parsed (`None` when
    /// it does not parse), which names the optional artifact to hash.
    #[must_use]
    #[rustfmt::skip]
    pub fn key(&self, yaml_content: &str, doc: Option<&serde_yaml::Value>, rule_config: &str) -> String {
        let yaml_sha = sha256_hex(yaml_content.as_bytes());
        let base = self.contract_dir.parent().unwrap_or(self.contract_dir);
        let artifact_sha = doc
            .and_then(|v| v.get("artifact").and_then(serde_yaml::Value::as_str))
            .and_then(|rel| std::fs::read(base.join(rel)).ok())
            .map(|b| sha256_hex(&b)).unwrap_or_default();
        compute_cache_key(&CacheKeyInput { pv_build_id: PV_BUILD_ID, yaml_sha256: &yaml_sha, artifact_sha256: &artifact_sha, rule_config, binding_sha256: &self.binding_sha256, ontology_sha256: &self.ontology_sha256 })
    }
}

/// Compute a full provenance cache key hashing YAML, optional artifact, binding, and ontology files. A caller with
/// many contracts builds one [`KeyContext`] instead.
#[must_use]
#[rustfmt::skip]
pub fn contract_cache_key(yaml_content: &str, rule_config: &str, contract_dir: &Path, binding_path: Option<&Path>) -> String {
    let doc = serde_yaml::from_str::<serde_yaml::Value>(yaml_content).ok();
    KeyContext::new(contract_dir, binding_path).key(yaml_content, doc.as_ref(), rule_config)
}

/// Hash all `.rs` source files under an optional `crate_dir` for Gate 7 cache soundness.
#[must_use]
#[rustfmt::skip]
pub fn hash_crate_sources(crate_dir: Option<&Path>) -> String {
    let Some(root) = crate_dir else { return "none".into(); };
    if !root.is_dir() { return format!("missing:{}", root.display()); }
    hash_crate_sources_with_reader(root, &|d| std::fs::read_dir(d).map(|rd| rd.flatten().map(|e| e.path()).collect()).unwrap_or_default())
}

#[rustfmt::skip]
pub(crate) fn hash_crate_sources_with_reader(root: &Path, reader: &dyn Fn(&Path) -> Vec<PathBuf>) -> String {
    fn walk(d: &Path, r: &dyn Fn(&Path) -> Vec<PathBuf>, seen: &mut std::collections::BTreeSet<PathBuf>, out: &mut Vec<PathBuf>) {
        let Ok(cd) = std::fs::canonicalize(d) else { return }; if !seen.insert(cd) { return; }
        let mut ents = r(d); ents.sort();
        for p in ents { if p.is_dir() && !matches!(p.file_name().and_then(|n| n.to_str()), Some("target"|".git")) { walk(&p, r, seen, out); } else if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("rs") { out.push(p); } }
    }
    let (mut seen, mut files, mut h) = (std::collections::BTreeSet::new(), Vec::new(), Sha256::new()); walk(root, reader, &mut seen, &mut files); files.sort();
    for f in files { let rel = f.strip_prefix(root).unwrap_or(&f).as_os_str().as_encoded_bytes(); let b = std::fs::read(&f).unwrap_or_default(); h.update((rel.len() as u64).to_le_bytes()); h.update(rel); h.update((b.len() as u64).to_le_bytes()); h.update(&b); }
    format!("{:x}", h.finalize())
}

/// Compute a SHA-256 content hash for `(yaml_content, rule_config)` bound to `PV_BUILD_ID`.
#[must_use]
pub fn content_hash(yaml_content: &str, rule_config: &str) -> String {
    let yaml_sha = sha256_hex(yaml_content.as_bytes());
    compute_cache_key(&CacheKeyInput {
        pv_build_id: PV_BUILD_ID,
        yaml_sha256: &yaml_sha,
        artifact_sha256: "",
        rule_config,
        binding_sha256: "",
        ontology_sha256: "",
    })
}

fn is_safe_cache_key(hash: &str) -> bool {
    !hash.is_empty()
        && hash
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Get the cache directory path.
#[must_use]
pub fn cache_dir(base: &Path) -> PathBuf {
    base.join(".pv").join("cache").join("lint")
}

fn payload_digest(findings: &[LintFinding]) -> Result<String, String> {
    let raw = serde_json::to_string(findings)
        .map_err(|e| format!("Failed to serialize findings for digest: {e}"))?;
    Ok(sha256_hex(raw.as_bytes()))
}

/// Look up a cached result; returns `None` on invalid key, I/O error, mismatched hash, or tampered payload.
#[must_use]
pub fn cache_get(cache_root: &Path, hash: &str) -> Option<CacheEntry> {
    if !is_safe_cache_key(hash) {
        return None;
    }
    let path = cache_root.join(format!("{hash}.json"));
    let content = std::fs::read_to_string(path).ok()?;
    let entry: CacheEntry = serde_json::from_str(&content).ok()?;
    let expected_payload = payload_digest(&entry.findings).ok()?;
    (entry.content_hash == hash && entry.payload_sha256 == expected_payload).then_some(entry)
}

/// Atomically store a lint result in the cache via unique temp file + rename.
pub fn cache_put(cache_root: &Path, hash: &str, findings: &[LintFinding]) -> Result<(), String> {
    if !is_safe_cache_key(hash) {
        return Err(format!("invalid cache key: `{hash}`"));
    }
    std::fs::create_dir_all(cache_root).map_err(|e| format!("Failed to create cache dir: {e}"))?;

    let entry = CacheEntry {
        content_hash: hash.to_string(),
        payload_sha256: payload_digest(findings)?,
        findings: findings.to_vec(),
    };
    let json = serde_json::to_string(&entry)
        .map_err(|e| format!("Failed to serialize cache entry: {e}"))?;

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = cache_root.join(format!(".{hash}.{}.{seq}.tmp", std::process::id()));
    let final_path = cache_root.join(format!("{hash}.json"));

    if let Err(e) = std::fs::write(&tmp_path, json) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("Failed to write temp cache entry: {e}"));
    }
    if let Err(e) = std::fs::rename(&tmp_path, &final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("Failed to commit cache entry: {e}"));
    }
    Ok(())
}

/// Clear all cached results.
pub fn cache_clear(cache_root: &Path) -> Result<usize, String> {
    let mut count = 0;
    if cache_root.is_dir() {
        let entries =
            std::fs::read_dir(cache_root).map_err(|e| format!("Failed to read cache dir: {e}"))?;
        for entry in entries.flatten() {
            if entry.path().extension().and_then(|e| e.to_str()) == Some("json") {
                let _ = std::fs::remove_file(entry.path());
                count += 1;
            }
        }
    }
    Ok(count)
}

#[cfg(test)]
#[path = "cache_tests.rs"]
mod tests;
