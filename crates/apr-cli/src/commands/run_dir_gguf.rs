//! Directory-to-GGUF path resolution for `apr run <dir>` (#8079).

use crate::error::{CliError, Result};
use std::path::{Path, PathBuf};

fn is_hf_safetensors_dir(dir: &Path) -> bool {
    dir.join("model.safetensors").exists()
        || dir.join("model.safetensors.index.json").exists()
        || dir.join("config.json").exists()
}

fn is_gguf_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

struct SplitShard {
    prefix: String,
    index: u32,
    total: u32,
    path: PathBuf,
}

fn parse_split_shard(path: &Path) -> Option<std::result::Result<SplitShard, String>> {
    let stem = path.file_stem()?.to_str()?;
    let lower = stem.to_ascii_lowercase();
    let (before_of, total_str) = lower.rsplit_once("-of-")?;
    let (prefix, idx_str) = before_of.rsplit_once('-')?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if prefix.is_empty() || !digits(idx_str) || !digits(total_str) {
        return None;
    }
    let (Ok(index), Ok(total)) = (idx_str.parse::<u32>(), total_str.parse::<u32>()) else {
        return Some(Err(format!(
            "invalid split GGUF shard name: {}",
            path.display()
        )));
    };
    if index == 0 || total == 0 || index > total {
        return Some(Err(format!(
            "invalid split GGUF shard range: {}",
            path.display()
        )));
    }
    Some(Ok(SplitShard {
        prefix: prefix.to_string(),
        index,
        total,
        path: path.to_path_buf(),
    }))
}

fn ambiguous_err(dir: &Path, candidates: &[PathBuf]) -> String {
    let names: Vec<String> = candidates
        .iter()
        .map(|p| {
            p.file_name().map_or_else(
                || p.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            )
        })
        .collect();
    format!(
        "ambiguous GGUF directory {}: found {} candidates ({}); pass an explicit .gguf file",
        dir.display(),
        candidates.len(),
        names.join(", ")
    )
}

fn collect_gguf_files(dir: &Path) -> std::result::Result<Vec<PathBuf>, String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("cannot read model directory {}: {e}", dir.display()))?;
    let mut gguf_files = Vec::new();
    for entry_res in entries {
        let entry =
            entry_res.map_err(|e| format!("cannot read entry in {}: {e}", dir.display()))?;
        let path = entry.path();
        if !is_gguf_ext(&path) {
            continue;
        }
        let ft = entry
            .file_type()
            .map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
        if ft.is_symlink() {
            return Err(format!("refusing symlink GGUF entry: {}", path.display()));
        }
        if ft.is_file() {
            gguf_files.push(path);
        }
    }
    gguf_files.sort();
    Ok(gguf_files)
}

fn resolve_split_set(
    dir: &Path,
    shards: &[SplitShard],
    all_ggufs: &[PathBuf],
) -> std::result::Result<PathBuf, String> {
    let ones: Vec<&SplitShard> = shards.iter().filter(|s| s.index == 1).collect();
    if ones.len() > 1 {
        let paths: Vec<PathBuf> = ones.iter().map(|s| s.path.clone()).collect();
        return Err(ambiguous_err(dir, &paths));
    }
    let Some(first) = ones.first() else {
        return Err(format!(
            "incomplete split GGUF set in {}: missing shard 1",
            dir.display()
        ));
    };
    for expected in 1..=first.total {
        let found = shards
            .iter()
            .any(|s| s.prefix == first.prefix && s.total == first.total && s.index == expected);
        if !found {
            return Err(format!(
                "incomplete split GGUF set in {}: missing shard {expected} of {}",
                dir.display(),
                first.total
            ));
        }
    }
    if all_ggufs.len() != first.total as usize {
        return Err(ambiguous_err(dir, all_ggufs));
    }
    Ok(first.path.clone())
}

/// Resolve a directory containing a single `.gguf` or complete split GGUF set (`*-00001-of-*.gguf`).
pub(crate) fn resolve_model_dir_gguf(dir: &Path) -> std::result::Result<PathBuf, String> {
    let meta = std::fs::symlink_metadata(dir)
        .map_err(|e| format!("cannot inspect model directory {}: {e}", dir.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "refusing symlink model directory: {}",
            dir.display()
        ));
    }
    if !meta.is_dir() {
        return Err(format!("not a directory: {}", dir.display()));
    }
    if is_hf_safetensors_dir(dir) {
        return Err(format!("HF safetensors/config dir: {}", dir.display()));
    }
    let gguf_files = collect_gguf_files(dir)?;
    let mut shards = Vec::new();
    for path in &gguf_files {
        if let Some(parsed) = parse_split_shard(path) {
            shards.push(parsed?);
        }
    }
    if !shards.is_empty() {
        return resolve_split_set(dir, &shards, &gguf_files);
    }
    match gguf_files.as_slice() {
        [one] => Ok(one.clone()),
        [_, ..] => Err(ambiguous_err(dir, &gguf_files)),
        [] => Err(format!(
            "no .gguf files found in directory: {}",
            dir.display()
        )),
    }
}

/// Resolve a local model path for `apr run`, preserving files (including HF cache symlinks)
/// and HF safetensors dirs untouched while refusing symlinked model directories.
pub(crate) fn resolve_local_path(path: &Path) -> Result<PathBuf> {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return Ok(path.to_path_buf());
    };
    if meta.file_type().is_symlink() {
        if path.is_dir() {
            return Err(CliError::ValidationFailed(format!(
                "refusing symlink model directory: {}",
                path.display()
            )));
        }
        return Ok(path.to_path_buf());
    }
    if !meta.is_dir() || is_hf_safetensors_dir(path) {
        return Ok(path.to_path_buf());
    }
    match resolve_model_dir_gguf(path) {
        Ok(gguf) => Ok(gguf),
        Err(msg) if msg.starts_with("no .gguf files found") => Ok(path.to_path_buf()),
        Err(msg) => Err(CliError::ValidationFailed(msg)),
    }
}

#[cfg(test)]
#[path = "run_dir_gguf_tests.rs"]
mod tests;
