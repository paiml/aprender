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
    /// Schema version (`apr-pretrain/v1`).
    pub schema: String,
    /// Run identifier.
    pub run_id: String,
    /// Step index at which this snapshot was taken.
    pub step: StepIndex,
    /// Cumulative tokens processed.
    pub tokens_seen: u64,
    /// Exact deterministic data cursor (`PV-PRETRAIN-001`).
    pub cursor: PretrainCursor,
    /// BLAKE3 digest of `weights.apr` payload.
    pub weights_digest: Blake3Digest,
    /// BLAKE3 digest of optimizer state.
    pub optim_digest: Blake3Digest,
    /// BLAKE3 digest of YAML config manifest.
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

    /// Returns the highest-step verified checkpoint, ignoring orphaned or torn temp entries.
    fn latest_verified(&self) -> Result<Option<CheckpointManifest>>;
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

    fn verify_dir(&self, dir: &Path) -> Result<CheckpointManifest> {
        let manifest_path = dir.join(MANIFEST_FILENAME);
        let payload_path = dir.join(PAYLOAD_FILENAME);
        let raw = fs::read_to_string(&manifest_path)?;
        let manifest: CheckpointManifest = serde_json::from_str(&raw).map_err(|e| {
            PretrainError::InvalidConfig(format!("corrupt checkpoint manifest: {e}"))
        })?;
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

        let payload_path = temp_dir.join(PAYLOAD_FILENAME);
        if let Err(err) = write_payload(&payload_path) {
            let _ = fs::remove_dir_all(&temp_dir);
            return Err(err);
        }
        let actual = hash_file(&payload_path)?;
        if actual != manifest.weights_digest {
            let _ = fs::remove_dir_all(&temp_dir);
            return Err(PretrainError::DigestMismatch {
                path: payload_path.display().to_string(),
                expected: hex::encode(manifest.weights_digest),
                actual: hex::encode(actual),
            });
        }
        File::open(&payload_path)?.sync_all()?;

        let manifest_path = temp_dir.join(MANIFEST_FILENAME);
        let json = serde_json::to_vec_pretty(manifest).map_err(|e| {
            PretrainError::InvalidConfig(format!("manifest serialization error: {e}"))
        })?;
        let mut mf = File::create(&manifest_path)?;
        mf.write_all(&json)?;
        mf.sync_all()?;
        sync_dir(&temp_dir)?;

        let final_dir = self.step_dir(manifest.step);
        if final_dir.exists() {
            fs::remove_dir_all(&final_dir)?;
        }
        fs::rename(&temp_dir, &final_dir)?;
        sync_dir(&self.root_dir)?;
        Ok(())
    }

    fn latest_verified(&self) -> Result<Option<CheckpointManifest>> {
        let mut best: Option<CheckpointManifest> = None;
        for entry in fs::read_dir(&self.root_dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if name_str.starts_with(TEMP_PREFIX) || !name_str.starts_with(STEP_PREFIX) {
                continue;
            }
            if !entry.file_type()?.is_dir() {
                continue;
            }
            if let Ok(manifest) = self.verify_dir(&entry.path()) {
                let replace = best.as_ref().is_none_or(|cur| manifest.step > cur.step);
                if replace {
                    best = Some(manifest);
                }
            }
        }
        Ok(best)
    }
}

fn hash_file(path: &Path) -> Result<Blake3Digest> {
    let bytes = fs::read(path)?;
    Ok(*blake3::hash(&bytes).as_bytes())
}

fn sync_dir(dir: &Path) -> Result<()> {
    if let Ok(handle) = File::open(dir) {
        let _ = handle.sync_all();
    }
    Ok(())
}
