//! Atomic BLAKE3-verified checkpoint store (`PV-PRETRAIN-007`).
//!
//! Mirrors `AprenderLean.Core.Pretrain.PV007` (`writeTemp`, `fsyncTemp`,
//! `atomicRename`, `crashRecover`, `atomicRename_preserves`).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::cursor::PretrainCursor;
use super::{Blake3Digest, PretrainError, Result, StepIndex};

const MANIFEST_FILENAME: &str = "manifest.json";
const PAYLOAD_FILENAME: &str = "weights.apr";
const TEMP_PREFIX: &str = ".tmp_step_";
const STEP_PREFIX: &str = "step_";

/// Provenance manifest committed atomically with every pre-training checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub schema: String,
    pub run_id: String,
    pub step: StepIndex,
    pub tokens_seen: u64,
    pub cursor: PretrainCursor,
    pub weights_digest: Blake3Digest,
    pub optim_digest: Blake3Digest,
    pub config_digest: Blake3Digest,
}

/// Atomic checkpoint persistence contract (`PV-PRETRAIN-007`).
pub trait CheckpointStore: Send {
    /// Writes payload to temp dir, fsyncs, verifies BLAKE3 digest, and renames atomically.
    fn save_atomic(
        &self,
        manifest: &CheckpointManifest,
        write_payload: impl FnOnce(&Path) -> Result<()>,
    ) -> Result<()>;

    /// Returns the highest-step verified checkpoint, ignoring orphaned temp entries
    /// and failing closed on corrupted committed `step_*` directories.
    fn latest_verified(&self) -> Result<Option<CheckpointManifest>>;
}

/// Verifies a committed checkpoint step directory (`manifest.json` + streaming BLAKE3).
pub fn verify_step_dir(dir: &Path) -> Result<CheckpointManifest> {
    let manifest_path = dir.join(MANIFEST_FILENAME);
    let payload_path = dir.join(PAYLOAD_FILENAME);
    let raw = fs::read_to_string(&manifest_path)?;
    let manifest: CheckpointManifest = serde_json::from_str(&raw)
        .map_err(|e| PretrainError::InvalidConfig(format!("corrupt checkpoint manifest: {e}")))?;
    let actual = hash_file(&payload_path)?;
    if actual != manifest.weights_digest {
        return Err(PretrainError::DigestMismatch {
            path: payload_path.display().to_string(),
            expected: hex::encode(manifest.weights_digest),
            actual: hex::encode(actual),
        });
    }
    Ok(manifest)
}

/// Filesystem implementation of `CheckpointStore` enforcing `PV-PRETRAIN-007`.
#[derive(Debug, Clone)]
pub struct AtomicCheckpointStore {
    root_dir: PathBuf,
}

impl AtomicCheckpointStore {
    /// Creates or opens an atomic checkpoint store rooted at `root_dir`.
    pub fn new(root_dir: impl Into<PathBuf>) -> Result<Self> {
        let root_dir = root_dir.into();
        fs::create_dir_all(&root_dir)?;
        Ok(Self { root_dir })
    }

    /// Returns the root directory of this store.
    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Returns the committed directory path for `step`.
    #[must_use]
    pub fn step_dir(&self, step: StepIndex) -> PathBuf {
        self.root_dir.join(format!("{STEP_PREFIX}{step:08}"))
    }
}

impl CheckpointStore for AtomicCheckpointStore {
    fn save_atomic(
        &self,
        manifest: &CheckpointManifest,
        write_payload: impl FnOnce(&Path) -> Result<()>,
    ) -> Result<()> {
        let temp_dir =
            self.root_dir.join(format!("{TEMP_PREFIX}{:08}_{}", manifest.step, std::process::id()));
        if temp_dir.exists() {
            fs::remove_dir_all(&temp_dir)?;
        }
        fs::create_dir_all(&temp_dir)?;
        let res = write_temp_dir(&temp_dir, manifest, write_payload);
        if res.is_err() {
            let _ = fs::remove_dir_all(&temp_dir);
            return res;
        }
        let final_dir = self.step_dir(manifest.step);
        if final_dir.exists() {
            let _ = fs::remove_dir_all(&temp_dir);
            return Err(PretrainError::InvalidConfig(format!(
                "checkpoint step {} already committed",
                manifest.step
            )));
        }
        fs::rename(&temp_dir, &final_dir)?;
        sync_dir(&self.root_dir)
    }

    fn latest_verified(&self) -> Result<Option<CheckpointManifest>> {
        let mut best: Option<CheckpointManifest> = None;
        for entry in fs::read_dir(&self.root_dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if name_str.starts_with(TEMP_PREFIX)
                || !name_str.starts_with(STEP_PREFIX)
                || !entry.file_type()?.is_dir()
            {
                continue;
            }
            let manifest = verify_step_dir(&entry.path())?;
            if best.as_ref().is_none_or(|cur| manifest.step > cur.step) {
                best = Some(manifest);
            }
        }
        Ok(best)
    }
}

fn write_temp_dir(
    temp_dir: &Path,
    manifest: &CheckpointManifest,
    write_payload: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let payload_path = temp_dir.join(PAYLOAD_FILENAME);
    write_payload(&payload_path)?;
    let actual = hash_file(&payload_path)?;
    if actual != manifest.weights_digest {
        return Err(PretrainError::DigestMismatch {
            path: payload_path.display().to_string(),
            expected: hex::encode(manifest.weights_digest),
            actual: hex::encode(actual),
        });
    }
    File::open(&payload_path)?.sync_all()?;

    let manifest_path = temp_dir.join(MANIFEST_FILENAME);
    let json = serde_json::to_vec_pretty(manifest)
        .map_err(|e| PretrainError::InvalidConfig(format!("manifest serialization error: {e}")))?;
    let mut mf = File::create(&manifest_path)?;
    mf.write_all(&json)?;
    mf.sync_all()?;
    sync_dir(temp_dir)
}

fn hash_file(path: &Path) -> Result<Blake3Digest> {
    let mut file = File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    std::io::copy(&mut file, &mut hasher)?;
    Ok(*hasher.finalize().as_bytes())
}

fn sync_dir(dir: &Path) -> Result<()> {
    let handle = File::open(dir)?;
    if let Err(err) = handle.sync_all() {
        if !matches!(err.kind(), std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported)
        {
            return Err(err.into());
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "ckpt_tests.rs"]
mod tests;
