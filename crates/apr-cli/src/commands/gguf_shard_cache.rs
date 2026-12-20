//! Quant-scoped GGUF shard cache layout and streaming BLAKE3 verification (FUJ-06a).
use crate::commands::pull::ShardManifest;
use crate::error::{CliError, Result};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(serde::Serialize, serde::Deserialize)]
struct MergedCacheMeta {
    size: u64,
    blake3: String,
    shards: Vec<String>,
}

fn sanitize_quant_slug(quant: Option<&str>) -> String {
    let ok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_');
    let Some(q) = quant.map(str::trim).filter(|q| !q.is_empty()) else {
        return "default".into();
    };
    q.chars()
        .map(|c| if ok(c) { c.to_ascii_lowercase() } else { '_' })
        .collect()
}
pub(crate) fn is_safe_shard_name(name: &str) -> bool {
    !name.is_empty() && !name.contains("..") && !name.contains('/') && !name.contains('\\')
}
pub(crate) fn validate_shard_names(shards: &[String]) -> Result<()> {
    if shards.is_empty() || shards.iter().any(|s| !is_safe_shard_name(s)) {
        return Err(CliError::ValidationFailed(
            "Invalid or empty GGUF shard list".into(),
        ));
    }
    Ok(())
}
/// Content-addressed quant-scoped directory key (`<slug>-<blake3_16>`).
pub(crate) fn quant_cache_key(org: &str, repo: &str, quant: Option<&str>, rev: &str) -> String {
    let slug = sanitize_quant_slug(quant);
    let raw_q = quant
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .unwrap_or("default");
    let r = if rev.is_empty() { "main" } else { rev };
    let hash = blake3::hash(format!("{org}/{repo}:{raw_q}:{r}").as_bytes()).to_hex();
    format!("{slug}-{}", &hash.as_str()[..16])
}
/// Infer a quant tag from a shard filename like `UD-Q4_K_M-00001-of-00002.gguf`.
pub(crate) fn infer_quant_from_shard(shard_file: &str) -> Option<String> {
    let low = shard_file.to_ascii_lowercase();
    let (prefix_part, _) = low.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (prefix, _) = prefix_part.rsplit_once('-')?;
    let base = prefix.rsplit_once('/').map_or(prefix, |(_, b)| b);
    (!base.is_empty()).then(|| base.into())
}
/// Resolve the quant-scoped subdirectory under `cache_dir` for a shard set.
pub(crate) fn quant_shard_cache_dir(
    cache_dir: &Path,
    org: &str,
    repo: &str,
    shard_files: &[String],
    rev: &str,
) -> PathBuf {
    let quant = shard_files.first().and_then(|f| infer_quant_from_shard(f));
    cache_dir.join(quant_cache_key(org, repo, quant.as_deref(), rev))
}
/// Stream-hash `r` with a fixed 64 KiB buffer to avoid whole-file OOM on multi-GB shards.
pub(crate) fn blake3_stream_hash<R: std::io::Read>(r: R) -> std::io::Result<(u64, blake3::Hash)> {
    let mut h = blake3::Hasher::new();
    let n = std::io::copy(&mut std::io::BufReader::with_capacity(64 * 1024, r), &mut h)?;
    Ok((n, h.finalize()))
}
fn load_matching_manifest(dir: &Path, expected: &[String]) -> Option<ShardManifest> {
    let text = std::fs::read_to_string(dir.join(".apr-manifest.json")).ok()?;
    let manifest: ShardManifest = serde_json::from_str(&text).ok()?;
    let uniq: HashSet<&str> = expected.iter().map(String::as_str).collect();
    if uniq.is_empty() || uniq.len() != expected.len() || manifest.files.len() != uniq.len() {
        return None;
    }
    expected
        .iter()
        .all(|n| is_safe_shard_name(n) && manifest.files.contains_key(n))
        .then_some(manifest)
}
/// Stream-hash merged `model.gguf` and record its size, BLAKE3, and shard list in `.apr-merged.json`.
pub(crate) fn record_merged_gguf_checksum(
    dir: &Path,
    merged: &Path,
    shards: &[String],
) -> Result<()> {
    let (size, hash) = blake3_stream_hash(std::fs::File::open(merged)?)?;
    let meta = MergedCacheMeta {
        size,
        blake3: hash.to_hex().to_string(),
        shards: shards.to_vec(),
    };
    let json = serde_json::to_string(&meta)
        .map_err(|e| CliError::ValidationFailed(format!("serialize merged checksum: {e}")))?;
    std::fs::write(dir.join(".apr-merged.json"), json)?;
    Ok(())
}
/// Return cached merged `model.gguf` if manifest + `.apr-merged.json` match `expected` and BLAKE3 matches.
pub(crate) fn find_merged_gguf_cache(dir: &Path, expected: &[String]) -> Option<PathBuf> {
    load_matching_manifest(dir, expected)?;
    let exp: MergedCacheMeta =
        serde_json::from_str(&std::fs::read_to_string(dir.join(".apr-merged.json")).ok()?).ok()?;
    if exp.shards != expected {
        return None;
    }
    let merged = dir.join("model.gguf");
    let (total, hash) = blake3_stream_hash(std::fs::File::open(&merged).ok()?).ok()?;
    (total > 0 && total == exp.size && hash.to_hex().as_str() == exp.blake3).then_some(merged)
}
/// Verify manifest matches the exact `expected` shard set and each shard's streaming BLAKE3 digest.
pub(crate) fn find_cached_gguf_shards(dir: &Path, expected: &[String]) -> Option<PathBuf> {
    let manifest = load_matching_manifest(dir, expected)?;
    for name in expected {
        let exp = manifest.files.get(name)?;
        let (total, hash) = blake3_stream_hash(std::fs::File::open(dir.join(name)).ok()?).ok()?;
        if total == 0 || total != exp.size || hash.to_hex().as_str() != exp.blake3 {
            return None;
        }
    }
    Some(dir.join(&expected[0]))
}
#[cfg(test)]
#[path = "gguf_shard_cache_tests.rs"]
mod tests;
