//! Pure-GGUF quant-scoped content-addressed shard cache & offline lookup (FUJ-06).
use crate::commands::pull::{
    download_all_shards, load_existing_manifest, write_shard_manifest, ShardManifest,
};
use crate::error::{CliError, Result};
use std::path::{Path, PathBuf};

/// Sanitize a quant tag for use as a filesystem directory component.
fn sanitize_quant_slug(quant: Option<&str>) -> String {
    match quant.map(str::trim).filter(|q| !q.is_empty()) {
        Some(q) => q
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect(),
        None => "default".to_string(),
    }
}

/// Content-addressed quant-scoped directory key (`<slug>-<blake3_16>`).
pub(crate) fn quant_cache_key(
    org: &str,
    repo: &str,
    quant: Option<&str>,
    revision: &str,
) -> String {
    let slug = sanitize_quant_slug(quant);
    let rev = if revision.is_empty() {
        "main"
    } else {
        revision
    };
    let hash = blake3::hash(format!("{org}/{repo}:{slug}:{rev}").as_bytes())
        .to_hex()
        .to_string();
    format!("{slug}-{}", &hash[..16])
}

/// Quant-scoped cache directory under `<repo_cache_dir>/<quant_cache_key>`.
pub(crate) fn quant_shard_cache_dir(
    repo_cache_dir: &Path,
    org: &str,
    repo: &str,
    quant: Option<&str>,
    revision: &str,
) -> PathBuf {
    repo_cache_dir.join(quant_cache_key(org, repo, quant, revision))
}

/// Infer a quant tag from a shard filename like `UD-Q4_K_M-00001-of-00002.gguf`.
pub(crate) fn infer_quant_from_shard(shard_file: &str) -> Option<String> {
    let lower = shard_file.to_ascii_lowercase();
    let stem = lower.strip_suffix(".gguf")?;
    let (prefix_and_part, _) = stem.rsplit_once("-of-")?;
    let (prefix, _) = prefix_and_part.rsplit_once('-')?;
    let base = prefix.rsplit_once('/').map_or(prefix, |(_, b)| b);
    (!base.is_empty()).then(|| base.to_string())
}

/// Verify all shards recorded in `.apr-manifest.json` exist with matching size and return shard 1.
/// Performs ZERO network I/O (safe for `--offline`).
pub(crate) fn find_cached_gguf_shards(cache_dir: &Path) -> Option<PathBuf> {
    let manifest_path = cache_dir.join(".apr-manifest.json");
    let text = std::fs::read_to_string(&manifest_path).ok()?;
    let manifest: ShardManifest = serde_json::from_str(&text).ok()?;
    if manifest.files.is_empty() {
        return None;
    }
    let mut names: Vec<&String> = manifest.files.keys().collect();
    names.sort();
    for name in &names {
        let expected = manifest.files.get(*name)?;
        let p = cache_dir.join(name);
        let meta = std::fs::metadata(&p).ok()?;
        if !meta.is_file() || meta.len() == 0 || meta.len() != expected.size {
            return None;
        }
    }
    Some(cache_dir.join(names[0]))
}

/// Pull pure-GGUF shards into a quant-scoped cache directory without SafeTensors companion gates
/// or 2x disk merges. Serves cache hits with zero outbound TCP (including under `--offline`).
pub(crate) fn pull_pure_gguf_shards(
    cache_dir: &Path,
    org: &str,
    repo: &str,
    base_url: &str,
    shard_files: &[String],
    force: bool,
    offline: bool,
) -> Result<PathBuf> {
    if shard_files.is_empty() {
        return Err(CliError::ValidationFailed(
            "No GGUF shards provided".to_string(),
        ));
    }
    let offline = offline || super::offline::network_forbidden();
    if !force {
        if let Some(first_shard) = find_cached_gguf_shards(cache_dir) {
            return Ok(first_shard);
        }
    }
    if offline {
        return Err(CliError::ValidationFailed(format!(
            "OFFLINE MODE: GGUF shards for {org}/{repo} not cached in {}",
            cache_dir.display()
        )));
    }
    std::fs::create_dir_all(cache_dir)?;
    let manifest_path = cache_dir.join(".apr-manifest.json");
    let existing = load_existing_manifest(&manifest_path, force);
    let checksums =
        download_all_shards(cache_dir, base_url, shard_files, force, existing.as_ref())?;
    write_shard_manifest(&manifest_path, org, repo, checksums)?;
    Ok(cache_dir.join(&shard_files[0]))
}

#[cfg(test)]
#[path = "gguf_shard_cache_tests.rs"]
mod tests;
