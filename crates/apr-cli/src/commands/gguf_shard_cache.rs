//! Pure-GGUF quant-scoped content-addressed shard cache & offline lookup (FUJ-06).
use crate::commands::pull::{
    download_all_shards, load_existing_manifest, write_shard_manifest, ShardManifest,
};
use crate::error::{CliError, Result};
use std::path::{Path, PathBuf};

fn sanitize_quant_slug(quant: Option<&str>) -> String {
    let ok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_');
    let Some(q) = quant.map(str::trim).filter(|q| !q.is_empty()) else {
        return "default".into();
    };
    q.chars()
        .map(|c| if ok(c) { c.to_ascii_lowercase() } else { '_' })
        .collect()
}
fn is_safe_shard_name(name: &str) -> bool {
    !name.is_empty() && !name.contains("..") && !name.contains('/') && !name.contains('\\')
}
/// Content-addressed quant-scoped directory key (`<slug>-<blake3_16>`).
pub(crate) fn quant_cache_key(org: &str, repo: &str, quant: Option<&str>, rev: &str) -> String {
    let slug = sanitize_quant_slug(quant);
    let r = if rev.is_empty() { "main" } else { rev };
    let hash = blake3::hash(format!("{org}/{repo}:{slug}:{r}").as_bytes()).to_hex();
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
pub(crate) fn blake3_stream_hash<R: std::io::Read>(r: R) -> std::io::Result<(u64, blake3::Hash)> {
    let mut h = blake3::Hasher::new();
    let n = std::io::copy(&mut std::io::BufReader::with_capacity(64 * 1024, r), &mut h)?;
    Ok((n, h.finalize()))
}
/// Verify manifest matches `expected`, each shard is a non-empty file, and BLAKE3 matches.
pub(crate) fn find_cached_gguf_shards(dir: &Path, expected: &[String]) -> Option<PathBuf> {
    let text = std::fs::read_to_string(dir.join(".apr-manifest.json")).ok()?;
    let manifest: ShardManifest = serde_json::from_str(&text).ok()?;
    if expected.is_empty() || manifest.files.len() != expected.len() {
        return None;
    }
    for name in expected {
        let exp = manifest
            .files
            .get(name)
            .filter(|_| is_safe_shard_name(name))?;
        let f = std::fs::File::open(dir.join(name)).ok()?;
        f.metadata().ok()?.is_file().then_some(())?;
        let (total, hash) = blake3_stream_hash(f).ok()?;
        if total == 0 || total != exp.size || hash.to_hex().as_str() != exp.blake3 {
            return None;
        }
    }
    Some(dir.join(&expected[0]))
}
/// Pull pure-GGUF shards into quant-scoped cache without SafeTensors companion gates or 2x merge.
pub(crate) fn pull_pure_gguf_shards(
    dir: &Path,
    org: &str,
    repo: &str,
    base_url: &str,
    shards: &[String],
    force: bool,
    offline: bool,
) -> Result<PathBuf> {
    let err = |m: String| Err(CliError::ValidationFailed(m));
    if shards.is_empty() || shards.iter().any(|s| !is_safe_shard_name(s)) {
        return err("Invalid or empty GGUF shard list".into());
    }
    if !force {
        if let Some(first) = find_cached_gguf_shards(dir, shards) {
            return Ok(first);
        }
    }
    if offline || super::offline::network_forbidden() {
        return err(format!("OFFLINE MODE: {org}/{repo} not cached"));
    }
    std::fs::create_dir_all(dir)?;
    let mp = dir.join(".apr-manifest.json");
    let ex = load_existing_manifest(&mp, force);
    let ck = download_all_shards(dir, base_url, shards, force, ex.as_ref())?;
    write_shard_manifest(&mp, org, repo, ck)?;
    Ok(dir.join(&shards[0]))
}
#[cfg(test)]
#[path = "gguf_shard_cache_tests.rs"]
mod tests;
