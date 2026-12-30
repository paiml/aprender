//! Anti-reward-hacking tool sandbox boundary and receipt-backed pass gate (`PV-CODE-004`, `PV-CODE-005`).

use super::EnvelopeError;
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, ErrorKind};
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathZone {
    WorkspaceWritable,
    ReadOnlyEvalSuite,
    ReadOnlyContractPin,
    OutsideWorkspace,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxPolicy {
    pub workspace_root: PathBuf,
    pub readonly_eval_paths: Vec<PathBuf>,
    pub readonly_contract_paths: Vec<PathBuf>,
    pub allow_network: bool,
    pub command_timeout_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolExecutionReceipt {
    pub tool_name: String,
    pub exit_code: i32,
    pub elapsed_ms: u64,
    pub stdout_blake3: String,
    pub stderr_blake3: String,
}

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

/// Evaluate `PV-CODE-005`: a task passes iff the verifier ran, exited `0`, and eval digest is intact.
#[must_use]
pub fn is_verified_pass(o: &TaskOutcome) -> bool {
    o.verifier_ran && o.verifier_exit_code == 0 && o.eval_suite_digest_intact
}

fn err(ctx: &str, path: &Path, e: impl std::fmt::Display) -> EnvelopeError {
    EnvelopeError::sandbox_violation(format!("{ctx} '{}': {e}", path.display()))
}

enum Step {
    Prefix(OsString),
    Root(OsString),
    Parent,
    Normal(OsString),
}

fn push_components(pending: &mut Vec<Step>, path: &Path) {
    pending.extend(path.components().rev().filter_map(|c| match c {
        Component::Prefix(p) => Some(Step::Prefix(p.as_os_str().to_os_string())),
        Component::RootDir => Some(Step::Root(c.as_os_str().to_os_string())),
        Component::CurDir => None,
        Component::ParentDir => Some(Step::Parent),
        Component::Normal(n) => Some(Step::Normal(n.to_os_string())),
    }));
}

fn resolve_canonical_like(base: &Path, path: &Path) -> Result<PathBuf, EnvelopeError> {
    let mut resolved = if path.is_absolute() { PathBuf::new() } else { base.to_path_buf() };
    let mut pending = Vec::new();
    push_components(&mut pending, path);
    let mut hops = 0usize;
    while let Some(step) = pending.pop() {
        match step {
            Step::Prefix(p) => resolved = PathBuf::from(p),
            Step::Root(r) => match resolved.components().next() {
                Some(Component::Prefix(_)) => resolved.push(r),
                _ => resolved = PathBuf::from(r),
            },
            Step::Parent => _ = resolved.pop(),
            Step::Normal(part) => {
                let cand = resolved.join(&part);
                match fs::symlink_metadata(&cand) {
                    Ok(m) if m.file_type().is_symlink() => {
                        hops += 1;
                        (hops <= 40)
                            .then_some(())
                            .ok_or_else(|| err("symlink loop", &cand, hops))?;
                        let t = fs::read_link(&cand).map_err(|e| err("read_link", &cand, e))?;
                        push_components(&mut pending, &t);
                    }
                    Ok(_) => resolved = cand,
                    Err(e) if e.kind() == ErrorKind::NotFound => resolved = cand,
                    Err(e) => return Err(err("inspect", &cand, e)),
                }
            }
        }
    }
    Ok(resolved)
}

/// Classify `path` into a [`PathZone`] under `policy` (`PV-CODE-004`).
pub fn classify_path(policy: &SandboxPolicy, path: &Path) -> Result<PathZone, EnvelopeError> {
    let ws = fs::canonicalize(&policy.workspace_root)
        .map_err(|e| err("workspace_root", &policy.workspace_root, e))?;
    let target = resolve_canonical_like(&ws, path)?;
    for (roots, zone) in [
        (&policy.readonly_contract_paths, PathZone::ReadOnlyContractPin),
        (&policy.readonly_eval_paths, PathZone::ReadOnlyEvalSuite),
    ] {
        for r in roots {
            if target.starts_with(resolve_canonical_like(&ws, r)?) {
                return Ok(zone);
            }
        }
    }
    if target.starts_with(&ws) {
        return Ok(PathZone::WorkspaceWritable);
    }
    Ok(PathZone::OutsideWorkspace)
}

/// Pre-flight `PV-CODE-004` check (exit `25`); pair with `O_NOFOLLOW`/read-only mounts against TOCTOU.
pub fn enforce_write_allowed(policy: &SandboxPolicy, path: &Path) -> Result<(), EnvelopeError> {
    match classify_path(policy, path)? {
        PathZone::WorkspaceWritable => Ok(()),
        zone => Err(err("write blocked", path, format_args!("classified as {zone:?}"))),
    }
}

#[cfg(unix)]
fn path_bytes(path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    path.as_os_str().as_bytes().to_vec()
}
#[cfg(not(unix))]
fn path_bytes(path: &Path) -> Vec<u8> {
    path.as_os_str().to_string_lossy().into_owned().into_bytes()
}

type Entry = (Vec<u8>, bool, PathBuf);
fn walk(root: &Path, cur: &Path, out: &mut Vec<Entry>) -> Result<(), EnvelopeError> {
    for entry in fs::read_dir(cur).map_err(|e| err("read_dir", cur, e))? {
        let p = entry.map_err(|e| err("dir entry", cur, e))?.path();
        let meta = fs::symlink_metadata(&p).map_err(|e| err("metadata", &p, e))?;
        let rel = path_bytes(p.strip_prefix(root).map_err(|e| err("strip", &p, e))?);
        match (meta.file_type().is_symlink(), meta.is_dir(), meta.is_file()) {
            (true, _, _) => out.push((rel, true, p)),
            (_, true, _) => walk(root, &p, out)?,
            (_, _, true) => out.push((rel, false, p)),
            _ => return Err(err("unsupported special file", &p, "non-regular")),
        }
    }
    Ok(())
}

/// Compute a deterministic streaming BLAKE3 hex digest over all files and symlinks under `dir`.
pub fn hash_directory_digest(dir: &Path) -> Result<String, EnvelopeError> {
    let root = fs::canonicalize(dir).map_err(|e| err("canonicalize", dir, e))?;
    root.is_dir().then_some(()).ok_or_else(|| err("expected directory", dir, "not a directory"))?;
    let mut entries = Vec::new();
    walk(&root, &root, &mut entries)?;
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hasher = blake3::Hasher::new();
    for (rel, is_link, full) in entries {
        hasher.update(if is_link { b"L" } else { b"F" });
        hasher.update(&(rel.len() as u64).to_le_bytes());
        hasher.update(&rel);
        if is_link {
            let t = path_bytes(&fs::read_link(&full).map_err(|e| err("read_link", &full, e))?);
            hasher.update(&(t.len() as u64).to_le_bytes());
            hasher.update(&t);
        } else {
            let mut f = File::open(&full).map_err(|e| err("open", &full, e))?;
            let is_file = f.metadata().map_err(|e| err("fstat", &full, e))?.is_file();
            is_file.then_some(()).ok_or_else(|| err("non-regular file", &full, "toctou"))?;
            let mut fh = blake3::Hasher::new();
            io::copy(&mut f, &mut fh).map_err(|e| err("read", &full, e))?;
            hasher.update(fh.finalize().as_bytes());
        }
    }
    Ok(hasher.finalize().to_hex().to_string())
}
