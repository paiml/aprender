//! Exclusive `run.lock` guard and lock-first stale-run reaper.

use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write as _};
use std::path::Path;

pub use aprender_train_protocol::JobStatus;
use fs4::fs_std::FileExt;
use serde::{Deserialize, Serialize};

/// Default heartbeat staleness lease when flock is unavailable (`nolock` NFS).
pub const DEFAULT_HEARTBEAT_LEASE_MS: u64 = 30_000;

/// Canonical schema identifier for finalized run receipts.
pub const RECEIPT_SCHEMA: &str = "apr.receipt/v1";

/// Parameter override recorded in a training snapshot or receipt.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverrideRecord { pub key: String, pub value: String }

/// Input artifact digest recorded in a training snapshot or receipt.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputRecord { pub path: String, #[serde(default)] pub sha256: Option<String> }

/// Output artifact metadata recorded in a training snapshot or receipt.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactRecord { pub path: String, #[serde(default)] pub sha256: Option<String>, pub bytes: u64 }

/// Git repository metadata captured for a training run.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitMeta { #[serde(default)] pub commit: Option<String>, #[serde(default)] pub dirty: Option<bool> }

/// Persisted snapshot (`snapshot.json`) of an active or recently ended run.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingSnapshot {
    #[serde(default)] pub schema: String, #[serde(default)] pub job_id: String,
    pub status: JobStatus, pub heartbeat_unix_ms: u64,
    #[serde(default)] pub started_unix_ms: u64, #[serde(default)] pub step: u64,
    #[serde(default)] pub git: Option<GitMeta>, #[serde(default)] pub inputs: Vec<InputRecord>,
    #[serde(default)] pub overrides: Vec<OverrideRecord>, #[serde(default)] pub artifacts: Vec<ArtifactRecord>,
}

/// Finalized terminal run receipt (`.receipt.json`).
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptV1 {
    pub schema: String, pub job_id: String, pub status: JobStatus,
    #[serde(default)] pub reason: Option<String>,
    pub started_unix_ms: u64, pub ended_unix_ms: u64, pub final_step: u64,
    #[serde(default)] pub git: Option<GitMeta>, #[serde(default)] pub inputs: Vec<InputRecord>,
    #[serde(default)] pub overrides: Vec<OverrideRecord>, #[serde(default)] pub artifacts: Vec<ArtifactRecord>,
}

/// Outcome returned by [`reap_stale_run`].
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReapOutcome { NotRunning, StillLocked, LeaseActive, AlreadyFinalized, Reaped }

/// Errors produced by run lock acquisition or stale-run reaping.
#[rustfmt::skip]
#[derive(Debug, thiserror::Error)]
pub enum RunLockError {
    #[error("run directory lock is already held")] AlreadyLocked,
    #[error("I/O error: {0}")] Io(#[from] std::io::Error),
    #[error("JSON error: {0}")] Json(#[from] serde_json::Error),
}

/// Exclusive advisory flock on `<run_dir>/run.lock` released automatically on drop or process death.
#[rustfmt::skip]
#[derive(Debug)]
pub struct RunLockGuard { _file: File }

impl RunLockGuard {
    /// Acquires an exclusive non-blocking lock on `<run_dir>/run.lock`.
    pub fn acquire(run_dir: &Path) -> Result<Self, RunLockError> {
        let file = open_lock_file(run_dir)?;
        if file.try_lock_exclusive()? {
            Ok(Self { _file: file })
        } else {
            Err(RunLockError::AlreadyLocked)
        }
    }
}

/// Inspects `run_dir` using lock-first semantics (with heartbeat lease fallback) and writes a
/// terminal `.receipt.json` via atomic tmp-rename if the worker died abnormally.
#[rustfmt::skip]
pub fn reap_stale_run(run_dir: &Path, now_unix_ms: u64, lease_ms: u64) -> Result<ReapOutcome, RunLockError> {
    reap_stale_run_with_probe(run_dir, now_unix_ms, lease_ms, |f| f.try_lock_exclusive())
}

/// Lock-probe variant of [`reap_stale_run`] enabling deterministic testing of lock-error fallbacks.
pub fn reap_stale_run_with_probe<F>(
    run_dir: &Path,
    now_unix_ms: u64,
    lease_ms: u64,
    mut try_lock: F,
) -> Result<ReapOutcome, RunLockError>
where
    F: FnMut(&File) -> std::io::Result<bool>,
{
    let receipt_path = run_dir.join(".receipt.json");
    let snap_path = run_dir.join("snapshot.json");
    let Some(initial) = load_running_snapshot(&receipt_path, &snap_path)? else {
        return Ok(ReapOutcome::NotRunning);
    };
    let lock_file = open_lock_file(run_dir)?;
    match try_lock(&lock_file) {
        Ok(true) => {}
        Ok(false) => return Ok(ReapOutcome::StillLocked),
        Err(_) => {
            if now_unix_ms.saturating_sub(initial.heartbeat_unix_ms) <= lease_ms {
                return Ok(ReapOutcome::LeaseActive);
            }
        }
    }
    let Some(current) = load_running_snapshot(&receipt_path, &snap_path)? else {
        return Ok(ReapOutcome::AlreadyFinalized);
    };
    write_abnormal_receipt(run_dir, &receipt_path, current, now_unix_ms)?;
    drop(lock_file);
    Ok(ReapOutcome::Reaped)
}

fn open_lock_file(run_dir: &Path) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(run_dir.join("run.lock"))
}

fn load_running_snapshot(
    receipt_path: &Path,
    snap_path: &Path,
) -> Result<Option<TrainingSnapshot>, RunLockError> {
    if receipt_path.exists() {
        return Ok(None);
    }
    let bytes = match fs::read(snap_path) {
        Ok(b) => b,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(RunLockError::Io(e)),
    };
    let snap: TrainingSnapshot = serde_json::from_slice(&bytes)?;
    Ok((snap.status == JobStatus::Running).then_some(snap))
}

fn write_abnormal_receipt(
    run_dir: &Path,
    receipt_path: &Path,
    snap: TrainingSnapshot,
    ended_unix_ms: u64,
) -> Result<(), RunLockError> {
    #[rustfmt::skip]
    let receipt = ReceiptV1 {
        schema: RECEIPT_SCHEMA.to_string(), job_id: snap.job_id, status: JobStatus::Failed,
        reason: Some("abnormal_termination".to_string()), started_unix_ms: snap.started_unix_ms,
        ended_unix_ms, final_step: snap.step, git: snap.git, inputs: snap.inputs,
        overrides: snap.overrides, artifacts: snap.artifacts,
    };
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_path = run_dir.join(format!(".receipt.json.tmp.{}.{seq}", std::process::id()));
    let bytes = serde_json::to_vec_pretty(&receipt)?;
    let write_res = (|| -> std::io::Result<()> {
        let mut file =
            OpenOptions::new().write(true).create(true).truncate(true).open(&tmp_path)?;
        file.write_all(&bytes)?;
        file.flush()?;
        file.sync_all()?;
        fs::rename(&tmp_path, receipt_path)
    })();
    write_res.map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        RunLockError::Io(e)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guard_acquires_blocks_and_releases_on_drop() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let guard = RunLockGuard::acquire(dir.path()).expect("acquire lock");
        assert!(matches!(RunLockGuard::acquire(dir.path()), Err(RunLockError::AlreadyLocked)));
        drop(guard);
        assert!(RunLockGuard::acquire(dir.path()).is_ok());
    }
}
