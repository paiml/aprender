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

fn is_shard_one(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = stem.to_ascii_lowercase();
    let Some((prefix, total)) = lower.rsplit_once("-00001-of-") else {
        return false;
    };
    !prefix.is_empty()
        && !total.is_empty()
        && total.bytes().all(|b| b.is_ascii_digit())
        && total.parse::<u32>().is_ok_and(|n| n >= 1)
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

/// Resolve a directory containing a single `.gguf` or split GGUF shards (`*-00001-of-*.gguf`).
pub(crate) fn resolve_model_dir_gguf(dir: &Path) -> std::result::Result<PathBuf, String> {
    if !dir.is_dir() {
        return Err(format!("not a directory: {}", dir.display()));
    }
    if is_hf_safetensors_dir(dir) {
        return Err(format!("HF safetensors/config dir: {}", dir.display()));
    }
    let gguf_files = collect_gguf_files(dir)?;
    let shard_ones: Vec<PathBuf> = gguf_files
        .iter()
        .filter(|p| is_shard_one(p))
        .cloned()
        .collect();
    match (shard_ones.as_slice(), gguf_files.as_slice()) {
        ([one], _) => Ok(one.clone()),
        ([_, ..], _) => Err(ambiguous_err(dir, &shard_ones)),
        ([], [one]) => Ok(one.clone()),
        ([], [_, ..]) => Err(ambiguous_err(dir, &gguf_files)),
        ([], []) => Err(format!(
            "no .gguf files found in directory: {}",
            dir.display()
        )),
    }
}

/// Resolve a local model path for `apr run`, preserving files and HF safetensors dirs untouched.
pub(crate) fn resolve_local_path(path: &Path) -> Result<PathBuf> {
    if !path.is_dir() || is_hf_safetensors_dir(path) {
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
