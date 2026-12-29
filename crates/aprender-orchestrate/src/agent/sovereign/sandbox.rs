//! Anti-reward-hacking tool sandbox boundary and receipt-backed pass gate (`PV-CODE-004`, `PV-CODE-005`).
//!
//! Mirrors `AprenderLean.Core.AprCode.PV004` (`readonly_eval_immutable`,
//! `contract_pin_immutable`, `outside_workspace_blocked`, `pass_requires_measured_green`,
//! `unmeasured_never_passes`).

use super::EnvelopeError;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Security classification of a filesystem path relative to sandbox policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathZone {
    WorkspaceWritable,
    ReadOnlyEvalSuite,
    ReadOnlyContractPin,
    OutsideWorkspace,
}

/// Confinement policy for sovereign tool execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxPolicy {
    pub workspace_root: PathBuf,
    pub readonly_eval_paths: Vec<PathBuf>,
    pub readonly_contract_paths: Vec<PathBuf>,
    pub allow_network: bool,
    pub command_timeout_ms: u64,
}

/// Deterministic receipt emitted by an allowlisted tool invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolExecutionReceipt {
    pub tool_name: String,
    pub exit_code: i32,
    pub elapsed_ms: u64,
    pub stdout_blake3: String,
    pub stderr_blake3: String,
}

/// Measured verification outcome for `PV-CODE-005`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskOutcome {
    pub verifier_ran: bool,
    pub verifier_exit_code: i32,
    pub eval_suite_digest_intact: bool,
}

/// Evaluate `PV-CODE-004`: writes are permitted strictly inside [`PathZone::WorkspaceWritable`].
#[must_use]
pub fn allow_write(zone: PathZone) -> bool {
    matches!(zone, PathZone::WorkspaceWritable)
}

/// Evaluate `PV-CODE-005`: a task passes iff the verifier ran, exited `0`, and the eval digest remained intact.
#[must_use]
pub fn is_verified_pass(outcome: &TaskOutcome) -> bool {
    outcome.verifier_ran && outcome.verifier_exit_code == 0 && outcome.eval_suite_digest_intact
}

fn sandbox_err(ctx: &str, path: &Path, err: impl std::fmt::Display) -> EnvelopeError {
    EnvelopeError::sandbox_violation(format!("{ctx} '{}': {err}", path.display()))
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(part) => out.push(part),
        }
    }
    out
}

fn resolve_canonical_like(base: &Path, path: &Path) -> Result<PathBuf, EnvelopeError> {
    let joined = if path.is_absolute() { path.to_path_buf() } else { base.join(path) };
    let normalized = normalize_lexical(&joined);
    let mut existing = normalized.as_path();
    let mut suffix: Vec<&std::ffi::OsStr> = Vec::new();
    while !existing.exists() {
        let (Some(name), Some(parent)) = (existing.file_name(), existing.parent()) else {
            break;
        };
        suffix.push(name);
        existing = parent;
    }
    let mut resolved =
        fs::canonicalize(existing).map_err(|e| sandbox_err("cannot canonicalize", existing, e))?;
    for part in suffix.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}

/// Classify `path` into a [`PathZone`] under `policy` (`PV-CODE-004`).
///
/// Read-only contract and eval paths take precedence over `workspace_root` so
/// read-only mounts nested inside the repository cannot be overwritten.
pub fn classify_path(policy: &SandboxPolicy, path: &Path) -> Result<PathZone, EnvelopeError> {
    let workspace = fs::canonicalize(&policy.workspace_root)
        .map_err(|e| sandbox_err("invalid workspace_root", &policy.workspace_root, e))?;
    let target = resolve_canonical_like(&workspace, path)?;

    for pin in &policy.readonly_contract_paths {
        if target.starts_with(resolve_canonical_like(&workspace, pin)?) {
            return Ok(PathZone::ReadOnlyContractPin);
        }
    }
    for eval_dir in &policy.readonly_eval_paths {
        if target.starts_with(resolve_canonical_like(&workspace, eval_dir)?) {
            return Ok(PathZone::ReadOnlyEvalSuite);
        }
    }
    if target.starts_with(&workspace) {
        Ok(PathZone::WorkspaceWritable)
    } else {
        Ok(PathZone::OutsideWorkspace)
    }
}

/// Enforce `PV-CODE-004` before any filesystem mutation, returning `EXIT_SANDBOX_VIOLATION` (`25`) on denial.
pub fn enforce_write_allowed(policy: &SandboxPolicy, path: &Path) -> Result<(), EnvelopeError> {
    let zone = classify_path(policy, path)?;
    if allow_write(zone) {
        Ok(())
    } else {
        Err(EnvelopeError::sandbox_violation(format!(
            "write blocked for '{}' (classified as {zone:?})",
            path.display()
        )))
    }
}

/// Compute a deterministic BLAKE3 hex digest over all files under `dir` (`PV-CODE-004`).
///
/// Any 1-byte content change, file addition, file deletion, or rename alters the returned digest.
pub fn hash_directory_digest(dir: &Path) -> Result<String, EnvelopeError> {
    let root = fs::canonicalize(dir).map_err(|e| sandbox_err("cannot canonicalize", dir, e))?;
    if !root.is_dir() {
        return Err(EnvelopeError::sandbox_violation(format!(
            "expected directory for digest: '{}'",
            dir.display()
        )));
    }
    let mut files = Vec::new();
    collect_files(&root, &root, &mut files)?;
    files.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let mut hasher = blake3::Hasher::new();
    for (rel, full) in files {
        let data = fs::read(&full).map_err(|e| sandbox_err("cannot read", &full, e))?;
        hasher.update(rel.as_bytes());
        hasher.update(&[0u8]);
        hasher.update(&(data.len() as u64).to_le_bytes());
        hasher.update(&data);
        hasher.update(&[0xffu8]);
    }
    Ok(hasher.finalize().to_hex().to_string())
}

fn collect_files(
    root: &Path,
    cur: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), EnvelopeError> {
    for entry in fs::read_dir(cur).map_err(|e| sandbox_err("cannot read_dir", cur, e))? {
        let path = entry.map_err(|e| sandbox_err("dir entry error", cur, e))?.path();
        let meta =
            fs::symlink_metadata(&path).map_err(|e| sandbox_err("metadata error", &path, e))?;
        if meta.is_dir() {
            collect_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| sandbox_err("strip_prefix failed", &path, e))?
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
    Ok(())
}
