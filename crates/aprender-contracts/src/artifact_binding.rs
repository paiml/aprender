//! On-disk `artifact:` + `artifact_sha256:` byte verification for entity contracts (PV-ENT-02c).

use std::path::{Component, Path, PathBuf};

use sha2::{Digest, Sha256};

/// Verified on-disk artifact binding metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactBindingReport {
    pub path: PathBuf,
    pub sha256: String,
    pub byte_len: usize,
}

fn is_safe_relative_path(raw: &str) -> bool {
    if raw.is_empty() || raw.contains(['\\', '\0']) {
        return false;
    }
    let p = Path::new(raw);
    !p.is_absolute()
        && p.components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
}

fn parse_expected_sha256(val: &serde_yaml::Value) -> Result<String, String> {
    let raw = val
        .as_str()
        .map(str::trim)
        .ok_or_else(|| "artifact_sha256 must be a string".to_string())?;
    let hex = raw.strip_prefix("sha256:").unwrap_or(raw);
    if hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        Ok(hex.to_string())
    } else {
        Err(format!(
            "artifact_sha256 must be 64 lowercase hex digits, got `{raw}`"
        ))
    }
}

fn read_verified_bytes(base_dir: &Path, rel: &str) -> Result<(PathBuf, Vec<u8>), String> {
    let target = base_dir.join(rel);
    let meta = std::fs::symlink_metadata(&target)
        .map_err(|e| format!("artifact `{rel}` not readable: {e}"))?;
    if meta.file_type().is_symlink() {
        return Err(format!("artifact `{rel}` must not be a symlink"));
    }
    if !meta.is_file() {
        return Err(format!("artifact `{rel}` must be a regular file"));
    }
    let base_c =
        std::fs::canonicalize(base_dir).map_err(|e| format!("base dir unreadable: {e}"))?;
    let targ_c =
        std::fs::canonicalize(&target).map_err(|e| format!("artifact `{rel}` unreadable: {e}"))?;
    if !targ_c.starts_with(&base_c) {
        return Err(format!("artifact `{rel}` escapes contract directory"));
    }
    let bytes =
        std::fs::read(&targ_c).map_err(|e| format!("failed to read artifact `{rel}`: {e}"))?;
    if bytes.is_empty() {
        return Err(format!("artifact `{rel}` is empty (0 bytes)"));
    }
    Ok((target, bytes))
}

/// Verify optional `artifact:` and `artifact_sha256:` fields in a contract YAML against disk.
///
/// Returns `Ok(None)` when neither key is declared, `Ok(Some(report))` when the on-disk file
/// exists, is a non-empty regular non-symlink file, and matches any declared `artifact_sha256`,
/// or `Err(reason)` on any violation.
pub fn verify_contract_artifact(
    base_dir: &Path,
    yaml: &str,
) -> Result<Option<ArtifactBindingReport>, String> {
    let Ok(serde_yaml::Value::Mapping(map)) = serde_yaml::from_str::<serde_yaml::Value>(yaml)
    else {
        return Ok(None);
    };
    let art_val = map.get(serde_yaml::Value::String("artifact".to_string()));
    let sha_val = map.get(serde_yaml::Value::String("artifact_sha256".to_string()));
    let Some(art_v) = art_val else {
        return if sha_val.is_some() {
            Err("artifact_sha256 declared without artifact path".to_string())
        } else {
            Ok(None)
        };
    };
    let rel = art_v
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "artifact must be a non-empty relative path string".to_string())?;
    if !is_safe_relative_path(rel) {
        return Err(format!(
            "artifact `{rel}` must be a safe relative path without '..' or root prefix"
        ));
    }
    let (target, bytes) = read_verified_bytes(base_dir, rel)?;
    let actual = format!("{:x}", Sha256::digest(&bytes));
    if let Some(sv) = sha_val {
        let expected = parse_expected_sha256(sv)?;
        if actual != expected {
            return Err(format!(
                "artifact_sha256 mismatch for `{rel}`: expected {expected}, got {actual}"
            ));
        }
    }
    Ok(Some(ArtifactBindingReport {
        path: target,
        sha256: actual,
        byte_len: bytes.len(),
    }))
}

#[cfg(test)]
#[path = "artifact_binding_tests.rs"]
mod tests;
