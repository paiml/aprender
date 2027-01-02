//! Cooperative SIGTERM/SIGINT signal handling and atomic checkpoint contract.
//!
//! Implements Pillar 1 & Pillar 4 of `APRENDER-VELOCITY-TRAINING-SPEC.md`:
//! - Cooperative process signal handler setting an `Arc<AtomicBool>` ONLY (zero
//!   async-signal-unsafe work inside the handler).
//! - Crash-safe atomic generation commits (`<ckpt_root>/.ckpt-gen-<N>.tmp.<pid>.<nonce>`
//!   -> `fsync` all files + `manifest.json` -> `rename` -> `gen-<N>` -> `fsync` parent dir).
//! - Startup orphan `.ckpt-gen-<N>.tmp.<pid>.<nonce>` directory cleanup (dead PIDs only,
//!   no-follow symlinks) without touching committed generations or unrelated directories.
//! - Streaming SHA-256 manifest verification (`verify_checkpoint_manifest`) and
//!   latest-valid generation discovery (`latest_valid_generation`).
//! - Retention of `>= 2` valid committed generations, pruning older generations
//!   only after the new generation is committed.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Current schema version for `manifest.json`.
pub const CHECKPOINT_MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Minimum number of valid committed generations retained on disk.
pub const DEFAULT_RETAIN_GENERATIONS: usize = 2;

/// Explicit optimizer checkpoint format identifier for `trainer_state.json`.
pub const OPTIMIZER_STATE_FORMAT_ADAMW_STEP_ONLY: &str = "adamw-step-only";

/// Required payload files in every committed atomic checkpoint generation.
const REQUIRED_MANIFEST_FILES: [&str; 3] =
    ["metadata.json", "model.safetensors", "trainer_state.json"];

/// Streaming chunk size for SHA-256 manifest verification (64 KiB).
const VERIFY_CHUNK_BYTES: usize = 64 * 1024;

/// Monotonic nonce ensuring unique temp directory names within a process.
static CKPT_NONCE: AtomicU64 = AtomicU64::new(0);

/// Process-wide cooperative stop flag shared with the installed signal handler.
static PROCESS_STOP_FLAG: OnceLock<Arc<AtomicBool>> = OnceLock::new();

/// Tracks whether *this* module successfully registered the process signal handler.
///
/// Prevents a foreign `ctrlc::Error::MultipleHandlers` from silently returning an
/// unwired stop flag.
static HANDLER_INSTALL_STATE: OnceLock<Result<(), String>> = OnceLock::new();

/// Per-file integrity entry recorded inside `manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointFileEntry {
    /// Lowercase hexadecimal SHA-256 digest of the file bytes.
    pub sha256: String,
    /// Exact byte length of the file.
    pub bytes: u64,
}

/// Integrity manifest written LAST inside each atomic checkpoint generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointManifest {
    /// Manifest schema version (currently [`CHECKPOINT_MANIFEST_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Monotonic committed generation number (`gen-<generation>`).
    pub generation: u64,
    /// Per-file SHA-256 digests and sizes, sorted deterministically by filename.
    pub files: BTreeMap<String, CheckpointFileEntry>,
}

/// Explicit training phase at checkpoint time so pre-validation interrupts and
/// post-validation epoch-complete checkpoints are never ambiguous on resume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointPhase {
    /// Checkpoint taken during or at the end of training steps, before epoch validation.
    Training,
    /// Checkpoint taken after epoch validation and best-checkpoint evaluation completed.
    EpochComplete,
}

/// Resumable trainer position and scalar state persisted in `trainer_state.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainerCheckpointState {
    /// Explicit training phase when this checkpoint was captured.
    pub phase: CheckpointPhase,
    /// Zero-based epoch index at checkpoint time.
    pub epoch: usize,
    /// Number of training steps completed within the current epoch (`0..=steps_per_epoch`).
    pub completed_steps_in_epoch: usize,
    /// Next step index to execute when resuming the dataloader for this epoch.
    pub dataloader_offset: usize,
    /// Total training steps executed across all epochs up to this checkpoint.
    pub global_step: usize,
    /// Total number of steps in the current epoch.
    pub steps_per_epoch: usize,
    /// Base random seed used for deterministic dataset shuffling.
    pub rng_seed: u64,
    /// Scheduler learning rate at checkpoint time (LR for the next step to execute on resume).
    pub learning_rate: f32,
    /// Epoch index with lowest validation loss (`None` before first validation).
    pub best_epoch: Option<usize>,
    /// Best finite validation loss observed so far (`None` before first validation).
    pub best_val_loss: Option<f32>,
    /// Early stopping patience counter at checkpoint time.
    pub patience_counter: usize,
    /// Accumulated token-weighted loss sum in the current epoch.
    pub epoch_loss: f32,
    /// Accumulated scored response token count in the current epoch.
    pub epoch_tokens: usize,
    /// Mean training loss for the current epoch (`None` when `epoch_tokens == 0`).
    pub train_loss: Option<f32>,
    /// Latest finite validation loss (`None` before first validation).
    pub val_loss: Option<f32>,
    /// Explicit optimizer state format (e.g. `"adamw-step-only"`).
    pub optimizer_state_format: String,
    /// Actual optimizer step counter at checkpoint time.
    pub optimizer_step: usize,
    /// Whether this checkpoint was triggered by a cooperative stop signal.
    pub interrupted: bool,
}

/// Install a cooperative `SIGTERM`/`SIGINT` handler that sets an atomic stop flag.
///
/// The signal handler performs ZERO async-signal-unsafe work: it only executes
/// `AtomicBool::store(true, Ordering::Release)`. Safe to call multiple times in
/// the same process if *this* function installed the handler (resets the flag to
/// `false` and returns the wired flag). Returns an error if a foreign signal
/// handler was already registered so callers never receive an unwired flag.
///
/// # Errors
/// Returns an error if the OS signal handler cannot be registered or if another
/// handler was already installed outside this function.
pub fn install_cooperative_stop_handler() -> crate::Result<Arc<AtomicBool>> {
    let flag = PROCESS_STOP_FLAG.get_or_init(|| Arc::new(AtomicBool::new(false)));
    let mut installed_now = false;
    let install_result = HANDLER_INSTALL_STATE.get_or_init(|| {
        installed_now = true;
        let handler_flag = Arc::clone(flag);
        ctrlc::set_handler(move || {
            handler_flag.store(true, Ordering::Release);
        })
        .map_err(|e| format!("Failed to install cooperative SIGTERM/SIGINT handler: {e}"))
    });

    match install_result {
        Ok(()) => {
            // Only reset on re-entry; on first installation `flag` was already
            // initialized to `false` before `ctrlc::set_handler`, so resetting
            // after registration could drop a signal delivered in that window.
            if !installed_now {
                flag.store(false, Ordering::Release);
            }
            Ok(Arc::clone(flag))
        }
        Err(msg) => Err(crate::Error::ConfigError(msg.clone())),
    }
}

/// Parse `.ckpt-gen-<N>.tmp.<pid>.<nonce>` strictly, returning `(gen, pid, nonce)`.
fn parse_orphan_tmp_name(name: &str) -> Option<(u64, u32, u64)> {
    let rest = name.strip_prefix(".ckpt-gen-")?;
    let (gen_str, tail) = rest.split_once(".tmp.")?;
    let (pid_str, nonce_str) = tail.split_once('.')?;
    let valid_digits = !gen_str.is_empty()
        && !pid_str.is_empty()
        && !nonce_str.is_empty()
        && gen_str.bytes().all(|b| b.is_ascii_digit())
        && pid_str.bytes().all(|b| b.is_ascii_digit())
        && nonce_str.bytes().all(|b| b.is_ascii_digit());
    if !valid_digits {
        return None;
    }
    Some((gen_str.parse().ok()?, pid_str.parse().ok()?, nonce_str.parse().ok()?))
}

/// Check whether a *different* process with `pid` appears alive on this host.
///
/// On non-Linux targets where `/proc/<pid>` is unavailable without `unsafe` FFI,
/// this fails closed (`true`) so startup cleanup never deletes an in-flight
/// temporary checkpoint directory belonging to a live sibling process.
fn is_other_process_alive(pid: u32) -> bool {
    if pid == std::process::id() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        if !Path::new("/proc/self").exists() {
            return true;
        }
        Path::new("/proc").join(pid.to_string()).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        true
    }
}

/// Scan `ckpt_root` on startup and remove any orphan `.ckpt-gen-<N>.tmp.<pid>.<nonce>`
/// directories left behind by a dead process, without following symlinks or touching
/// committed generations or unrelated directories.
///
/// Returns the number of orphan directories removed.
///
/// # Errors
/// Returns an error if `ckpt_root` exists but cannot be read or an orphan
/// directory cannot be removed.
pub fn cleanup_orphan_checkpoints(ckpt_root: &Path) -> crate::Result<usize> {
    if !ckpt_root.exists() {
        return Ok(0);
    }

    let entries = std::fs::read_dir(ckpt_root).map_err(|e| {
        crate::Error::Io(format!("Failed to scan checkpoint dir {}: {e}", ckpt_root.display()))
    })?;

    let mut removed = 0usize;
    for entry in entries {
        let entry = entry.map_err(|e| {
            crate::Error::Io(format!("Failed to read entry in {}: {e}", ckpt_root.display()))
        })?;
        let file_type = entry.file_type().map_err(|e| {
            crate::Error::Io(format!("Failed to stat entry in {}: {e}", ckpt_root.display()))
        })?;
        if !file_type.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Some((_, pid, _)) = parse_orphan_tmp_name(&name) else {
            continue;
        };
        if is_other_process_alive(pid) {
            continue;
        }
        let path = entry.path();
        std::fs::remove_dir_all(&path).map_err(|e| {
            crate::Error::Io(format!(
                "Failed to remove orphan checkpoint dir {}: {e}",
                path.display()
            ))
        })?;
        removed += 1;
    }

    if removed > 0 {
        fsync_dir(ckpt_root)?;
    }

    Ok(removed)
}

/// Parse a canonical `gen-<N>` directory name (`N >= 1`, no leading zeros) into `N`.
fn parse_generation_name(name: &str) -> Option<u64> {
    let suffix = name.strip_prefix("gen-")?;
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let gen_num = suffix.parse::<u64>().ok()?;
    if gen_num >= 1 && suffix == gen_num.to_string() {
        Some(gen_num)
    } else {
        None
    }
}

/// List all `gen-<N>` subdirectories in `ckpt_root` (no-follow symlinks), sorted descending by `N`.
fn list_generation_dirs(ckpt_root: &Path) -> crate::Result<Vec<(u64, PathBuf)>> {
    if !ckpt_root.exists() {
        return Ok(Vec::new());
    }

    let entries = std::fs::read_dir(ckpt_root).map_err(|e| {
        crate::Error::Io(format!("Failed to scan checkpoint dir {}: {e}", ckpt_root.display()))
    })?;

    let mut gens = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| {
            crate::Error::Io(format!("Failed to read entry in {}: {e}", ckpt_root.display()))
        })?;
        let file_type = entry.file_type().map_err(|e| {
            crate::Error::Io(format!("Failed to stat entry in {}: {e}", ckpt_root.display()))
        })?;
        if !file_type.is_dir() {
            continue;
        }
        if let Some(name) = entry.file_name().to_str() {
            if let Some(gen_num) = parse_generation_name(name) {
                gens.push((gen_num, entry.path()));
            }
        }
    }

    gens.sort_by(|a, b| b.0.cmp(&a.0));
    Ok(gens)
}

/// Write `bytes` to `path`, call `File::sync_all()`, and return its integrity entry.
fn write_and_sync_file(path: &Path, bytes: &[u8]) -> crate::Result<CheckpointFileEntry> {
    let mut file = std::fs::File::create(path).map_err(|e| {
        crate::Error::Io(format!("Failed to create checkpoint file {}: {e}", path.display()))
    })?;
    file.write_all(bytes).map_err(|e| {
        crate::Error::Io(format!("Failed to write checkpoint file {}: {e}", path.display()))
    })?;
    file.sync_all().map_err(|e| {
        crate::Error::Io(format!("Failed to fsync checkpoint file {}: {e}", path.display()))
    })?;
    Ok(CheckpointFileEntry {
        sha256: format!("{:x}", Sha256::digest(bytes)),
        bytes: bytes.len() as u64,
    })
}

/// Synchronize a directory's metadata entries to durable storage.
fn fsync_dir(dir: &Path) -> crate::Result<()> {
    #[cfg(unix)]
    {
        let handle = std::fs::File::open(dir).map_err(|e| {
            crate::Error::Io(format!("Failed to open dir {} for fsync: {e}", dir.display()))
        })?;
        handle
            .sync_all()
            .map_err(|e| crate::Error::Io(format!("Failed to fsync dir {}: {e}", dir.display())))?;
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

/// Atomically commit a new checkpoint generation `<ckpt_root>/gen-<N>`.
///
/// Protocol:
/// 1. Write `metadata.json`, `model.safetensors`, `trainer_state.json` into a freshly
///    created `<ckpt_root>/.ckpt-gen-<N>.tmp.<pid>.<nonce>` with `File::sync_all()` on each.
/// 2. Compute SHA-256 of every written file and write `manifest.json` LAST with `File::sync_all()`.
/// 3. Atomically `rename` the temp directory to `<ckpt_root>/gen-<N>` and `fsync` `<ckpt_root>`.
/// 4. Prune older generations ONLY AFTER the new generation is committed, retaining
///    at least `retain_generations.max(2)` valid committed generations.
///
/// # Errors
/// Returns an error if generation numbering overflows, temp dir creation collides,
/// or any file write, `fsync`, or atomic rename fails.
pub fn commit_atomic_checkpoint(
    ckpt_root: &Path,
    metadata_json: &[u8],
    safetensors_bytes: &[u8],
    trainer_state: &TrainerCheckpointState,
    retain_generations: usize,
) -> crate::Result<PathBuf> {
    std::fs::create_dir_all(ckpt_root).map_err(|e| {
        crate::Error::Io(format!("Failed to create checkpoint root {}: {e}", ckpt_root.display()))
    })?;

    let existing = list_generation_dirs(ckpt_root)?;
    let next_gen = match existing.first() {
        Some((max_gen, _)) => max_gen.checked_add(1).ok_or_else(|| {
            crate::Error::Validation("Checkpoint generation counter overflow".to_string())
        })?,
        None => 1,
    };
    let pid = std::process::id();
    let nonce = CKPT_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = ckpt_root.join(format!(".ckpt-gen-{next_gen}.tmp.{pid}.{nonce}"));
    let final_dir = ckpt_root.join(format!("gen-{next_gen}"));

    std::fs::create_dir(&tmp_dir).map_err(|e| {
        crate::Error::Io(format!("Failed to create temp checkpoint dir {}: {e}", tmp_dir.display()))
    })?;

    let commit_result = (|| -> crate::Result<PathBuf> {
        let state_json = serde_json::to_vec_pretty(trainer_state).map_err(|e| {
            crate::Error::Serialization(format!("Failed to serialize trainer_state.json: {e}"))
        })?;

        let mut files = BTreeMap::new();
        files.insert(
            "metadata.json".to_string(),
            write_and_sync_file(&tmp_dir.join("metadata.json"), metadata_json)?,
        );
        files.insert(
            "model.safetensors".to_string(),
            write_and_sync_file(&tmp_dir.join("model.safetensors"), safetensors_bytes)?,
        );
        files.insert(
            "trainer_state.json".to_string(),
            write_and_sync_file(&tmp_dir.join("trainer_state.json"), &state_json)?,
        );

        let manifest = CheckpointManifest {
            schema_version: CHECKPOINT_MANIFEST_SCHEMA_VERSION,
            generation: next_gen,
            files,
        };
        let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| {
            crate::Error::Serialization(format!("Failed to serialize manifest.json: {e}"))
        })?;
        let _ = write_and_sync_file(&tmp_dir.join("manifest.json"), &manifest_bytes)?;
        fsync_dir(&tmp_dir)?;

        std::fs::rename(&tmp_dir, &final_dir).map_err(|e| {
            crate::Error::Io(format!(
                "Failed to atomically rename {} -> {}: {e}",
                tmp_dir.display(),
                final_dir.display()
            ))
        })?;
        fsync_dir(ckpt_root)?;

        Ok(final_dir)
    })();

    let committed = match commit_result {
        Ok(path) => path,
        Err(err) => {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(err);
        }
    };

    prune_old_generations(ckpt_root, retain_generations)?;
    Ok(committed)
}

/// Stream a regular file in chunks to compute its exact byte length and SHA-256 hex digest.
fn stream_file_sha256(file_path: &Path) -> crate::Result<(u64, String)> {
    let meta = std::fs::symlink_metadata(file_path).map_err(|e| {
        crate::Error::Io(format!("Failed to stat checkpoint payload {}: {e}", file_path.display()))
    })?;
    if !meta.file_type().is_file() {
        return Err(crate::Error::Validation(format!(
            "Checkpoint payload {} must be a regular file",
            file_path.display()
        )));
    }

    let mut file = std::fs::File::open(file_path).map_err(|e| {
        crate::Error::Io(format!("Failed to open checkpoint payload {}: {e}", file_path.display()))
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; VERIFY_CHUNK_BYTES];
    let mut total_bytes = 0u64;
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            crate::Error::Io(format!(
                "Failed to read checkpoint payload {}: {e}",
                file_path.display()
            ))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total_bytes += n as u64;
    }
    Ok((total_bytes, format!("{:x}", hasher.finalize())))
}

/// Verify a single file entry listed in `manifest.json` against disk bytes and SHA-256.
fn verify_manifest_file(
    dir: &Path,
    manifest_path: &Path,
    filename: &str,
    expected: &CheckpointFileEntry,
) -> crate::Result<()> {
    let mut comps = Path::new(filename).components();
    let is_single_normal =
        matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none();
    if !is_single_normal {
        return Err(crate::Error::Validation(format!(
            "Unsafe filename '{filename}' in checkpoint manifest {}",
            manifest_path.display()
        )));
    }

    let file_path = dir.join(filename);
    let (actual_len, actual_sha) = stream_file_sha256(&file_path)?;
    if actual_len != expected.bytes {
        return Err(crate::Error::Validation(format!(
            "Checkpoint file {} size mismatch: expected {} bytes, got {} bytes",
            file_path.display(),
            expected.bytes,
            actual_len
        )));
    }
    if actual_sha != expected.sha256 {
        return Err(crate::Error::Validation(format!(
            "Checkpoint file {} SHA-256 mismatch: expected {}, got {}",
            file_path.display(),
            expected.sha256,
            actual_sha
        )));
    }
    Ok(())
}

/// Verify `dir` is a real directory (not a symlink) and `manifest.json` is a regular file.
fn verify_checkpoint_dir_and_manifest_path(dir: &Path) -> crate::Result<PathBuf> {
    let dir_meta = std::fs::symlink_metadata(dir).map_err(|e| {
        crate::Error::Io(format!("Failed to stat checkpoint dir {}: {e}", dir.display()))
    })?;
    if !dir_meta.file_type().is_dir() {
        return Err(crate::Error::Validation(format!(
            "Checkpoint directory {} must be a real directory (not a symlink)",
            dir.display()
        )));
    }

    let manifest_path = dir.join("manifest.json");
    let manifest_meta = std::fs::symlink_metadata(&manifest_path).map_err(|e| {
        crate::Error::Io(format!(
            "Failed to stat checkpoint manifest {}: {e}",
            manifest_path.display()
        ))
    })?;
    if !manifest_meta.file_type().is_file() {
        return Err(crate::Error::Validation(format!(
            "Checkpoint manifest {} must be a regular file (not a symlink)",
            manifest_path.display()
        )));
    }
    Ok(manifest_path)
}

/// Verify that a `gen-*` directory name is canonical (`N >= 1`, no leading zeros)
/// and agrees with `manifest_gen`.
fn verify_manifest_generation(
    dir: &Path,
    manifest_path: &Path,
    manifest_gen: u64,
) -> crate::Result<()> {
    if manifest_gen == 0 {
        return Err(crate::Error::Validation(format!(
            "Checkpoint manifest {} has invalid generation 0 (must be >= 1)",
            manifest_path.display()
        )));
    }
    let Some(dir_name) = dir.file_name().and_then(|n| n.to_str()) else {
        return Ok(());
    };
    if !dir_name.starts_with("gen-") {
        return Ok(());
    }
    let Some(dir_gen) = parse_generation_name(dir_name) else {
        return Err(crate::Error::Validation(format!(
            "Non-canonical checkpoint generation directory name '{dir_name}' \
             (expected gen-<N> with N >= 1 and no leading zeros)"
        )));
    };
    if manifest_gen != dir_gen {
        return Err(crate::Error::Validation(format!(
            "Checkpoint manifest {} generation {} does not match directory gen-{dir_gen}",
            manifest_path.display(),
            manifest_gen
        )));
    }
    Ok(())
}

/// Verify `manifest.json` and every file's byte length and SHA-256 digest in `dir`.
///
/// # Errors
/// Returns an error if `manifest.json` is missing/malformed, has an unsupported
/// schema version, disagrees with its `gen-<N>` directory name, omits required
/// checkpoint files, references non-regular/unsafe paths, or fails size/SHA-256 checks.
pub fn verify_checkpoint_manifest(dir: &Path) -> crate::Result<CheckpointManifest> {
    let manifest_path = verify_checkpoint_dir_and_manifest_path(dir)?;
    let raw = std::fs::read(&manifest_path).map_err(|e| {
        crate::Error::Io(format!(
            "Failed to read checkpoint manifest {}: {e}",
            manifest_path.display()
        ))
    })?;
    let manifest: CheckpointManifest = serde_json::from_slice(&raw).map_err(|e| {
        crate::Error::Serialization(format!(
            "Invalid checkpoint manifest {}: {e}",
            manifest_path.display()
        ))
    })?;

    if manifest.schema_version != CHECKPOINT_MANIFEST_SCHEMA_VERSION {
        return Err(crate::Error::Validation(format!(
            "Unsupported checkpoint manifest schema_version {} in {} (expected {})",
            manifest.schema_version,
            manifest_path.display(),
            CHECKPOINT_MANIFEST_SCHEMA_VERSION
        )));
    }

    verify_manifest_generation(dir, &manifest_path, manifest.generation)?;

    for required in REQUIRED_MANIFEST_FILES {
        if !manifest.files.contains_key(required) {
            return Err(crate::Error::Validation(format!(
                "Checkpoint manifest {} missing required file entry '{required}'",
                manifest_path.display()
            )));
        }
    }

    for (filename, expected) in &manifest.files {
        verify_manifest_file(dir, &manifest_path, filename, expected)?;
    }

    Ok(manifest)
}

/// Return the highest-generation `gen-<N>` directory in `ckpt_root` that passes
/// [`verify_checkpoint_manifest`], or `Ok(None)` if no valid generation exists.
///
/// # Errors
/// Returns an error if `ckpt_root` exists but cannot be scanned.
pub fn latest_valid_generation(ckpt_root: &Path) -> crate::Result<Option<PathBuf>> {
    for (_, path) in list_generation_dirs(ckpt_root)? {
        if verify_checkpoint_manifest(&path).is_ok() {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

/// Prune committed generations older than the newest `retain_generations.max(2)`
/// valid generations. Never prunes until at least `retain_generations.max(2)`
/// valid generations are confirmed.
///
/// Returns the number of pruned directories.
///
/// # Errors
/// Returns an error if scanning `ckpt_root` or removing an old generation fails.
pub fn prune_old_generations(ckpt_root: &Path, retain_generations: usize) -> crate::Result<usize> {
    let keep = retain_generations.max(DEFAULT_RETAIN_GENERATIONS);
    let gens = list_generation_dirs(ckpt_root)?;

    let mut valid_kept = 0usize;
    let mut pruned = 0usize;
    for (_, path) in gens {
        if valid_kept < keep {
            if verify_checkpoint_manifest(&path).is_ok() {
                valid_kept += 1;
            }
            continue;
        }
        std::fs::remove_dir_all(&path).map_err(|e| {
            crate::Error::Io(format!("Failed to prune old checkpoint {}: {e}", path.display()))
        })?;
        pruned += 1;
    }

    if pruned > 0 {
        fsync_dir(ckpt_root)?;
    }

    Ok(pruned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state(epoch: usize, phase: CheckpointPhase) -> TrainerCheckpointState {
        TrainerCheckpointState {
            phase,
            epoch,
            completed_steps_in_epoch: 1,
            dataloader_offset: 1,
            global_step: epoch + 1,
            steps_per_epoch: 4,
            rng_seed: 42,
            learning_rate: 1e-4,
            best_epoch: Some(epoch),
            best_val_loss: Some(1.5),
            patience_counter: 0,
            epoch_loss: 1.2,
            epoch_tokens: 10,
            train_loss: Some(0.12),
            val_loss: Some(1.5),
            optimizer_state_format: OPTIMIZER_STATE_FORMAT_ADAMW_STEP_ONLY.to_string(),
            optimizer_step: epoch + 1,
            interrupted: phase == CheckpointPhase::Training,
        }
    }

    fn commit_sample_gen(root: &Path) -> PathBuf {
        commit_atomic_checkpoint(
            root,
            br#"{"task":"instruct"}"#,
            b"fake-safetensors-payload-bytes",
            &test_state(0, CheckpointPhase::Training),
            DEFAULT_RETAIN_GENERATIONS,
        )
        .expect("commit sample generation")
    }

    #[test]
    fn parse_generation_name_enforces_canonical_positive_integers() {
        assert_eq!(parse_generation_name("gen-1"), Some(1));
        assert_eq!(parse_generation_name("gen-10"), Some(10));
        assert_eq!(parse_generation_name("gen-42"), Some(42));
        assert_eq!(parse_generation_name("gen-0"), None);
        assert_eq!(parse_generation_name("gen-01"), None);
        assert_eq!(parse_generation_name("gen-001"), None);
        assert_eq!(parse_generation_name("gen-"), None);
        assert_eq!(parse_generation_name("gen--1"), None);
        assert_eq!(parse_generation_name("gen-1a"), None);
    }

    #[test]
    fn verify_checkpoint_manifest_rejects_non_canonical_gen_dirs() {
        for bad_name in ["gen-0", "gen-01"] {
            let tmp = tempfile::tempdir().expect("tempdir");
            let gen1 = commit_sample_gen(tmp.path());
            let renamed = tmp.path().join(bad_name);
            std::fs::rename(&gen1, &renamed).expect("rename to non-canonical name");

            // list_generation_dirs / latest_valid_generation must ignore non-canonical dirs.
            assert!(
                latest_valid_generation(tmp.path()).expect("scan").is_none(),
                "{bad_name} must not be accepted as a valid generation"
            );

            // Direct verification must also fail loudly.
            let err = verify_checkpoint_manifest(&renamed)
                .expect_err("non-canonical dir name must fail verification")
                .to_string();
            assert!(
                err.contains("Non-canonical checkpoint generation directory name"),
                "unexpected error for {bad_name}: {err}"
            );
        }
    }

    #[test]
    fn verify_checkpoint_manifest_rejects_generation_mismatch() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let gen1 = commit_sample_gen(tmp.path());
        let gen2 = tmp.path().join("gen-2");
        std::fs::rename(&gen1, &gen2).expect("rename gen-1 -> gen-2");

        let err = verify_checkpoint_manifest(&gen2)
            .expect_err("generation mismatch must fail")
            .to_string();
        assert!(err.contains("does not match directory gen-2"), "unexpected error: {err}");
    }

    #[test]
    fn verify_checkpoint_manifest_rejects_unsupported_schema_version() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let gen1 = commit_sample_gen(tmp.path());
        let manifest_path = gen1.join("manifest.json");
        let mut manifest: CheckpointManifest =
            serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
        manifest.schema_version = CHECKPOINT_MANIFEST_SCHEMA_VERSION + 99;
        std::fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();

        let err = verify_checkpoint_manifest(&gen1)
            .expect_err("unsupported schema_version must fail")
            .to_string();
        assert!(err.contains("Unsupported checkpoint manifest schema_version"), "{err}");
    }

    #[test]
    fn verify_checkpoint_manifest_rejects_size_mismatch() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let gen1 = commit_sample_gen(tmp.path());
        std::fs::write(gen1.join("model.safetensors"), b"short").expect("truncate payload");

        let err = verify_checkpoint_manifest(&gen1)
            .expect_err("truncated payload must fail size check")
            .to_string();
        assert!(err.contains("size mismatch"), "unexpected error: {err}");
    }

    #[test]
    fn verify_checkpoint_manifest_rejects_path_traversal_in_manifest() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let outside = tmp.path().join("outside.txt");
        std::fs::write(&outside, b"secret").expect("write outside file");

        let gen1 = commit_sample_gen(tmp.path());
        let manifest_path = gen1.join("manifest.json");
        let mut manifest: CheckpointManifest =
            serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
        manifest.files.insert(
            "../outside.txt".to_string(),
            CheckpointFileEntry { sha256: format!("{:x}", Sha256::digest(b"secret")), bytes: 6 },
        );
        std::fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();

        let err = verify_checkpoint_manifest(&gen1)
            .expect_err("path traversal filename must fail")
            .to_string();
        assert!(err.contains("Unsafe filename"), "unexpected error: {err}");
    }

    #[cfg(unix)]
    #[test]
    fn verify_checkpoint_manifest_rejects_symlinked_manifest_payload_and_dir() {
        use std::os::unix::fs::symlink;

        // 1. Symlinked manifest.json
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            let gen1 = commit_sample_gen(tmp.path());
            let real_manifest = tmp.path().join("real-manifest.json");
            std::fs::rename(gen1.join("manifest.json"), &real_manifest).unwrap();
            symlink(&real_manifest, gen1.join("manifest.json")).unwrap();

            let err = verify_checkpoint_manifest(&gen1)
                .expect_err("symlinked manifest.json must fail")
                .to_string();
            assert!(err.contains("must be a regular file"), "unexpected error: {err}");
        }

        // 2. Symlinked payload file (model.safetensors)
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            let gen1 = commit_sample_gen(tmp.path());
            let real_weights = tmp.path().join("real-weights.safetensors");
            std::fs::rename(gen1.join("model.safetensors"), &real_weights).unwrap();
            symlink(&real_weights, gen1.join("model.safetensors")).unwrap();

            let err = verify_checkpoint_manifest(&gen1)
                .expect_err("symlinked payload must fail")
                .to_string();
            assert!(err.contains("must be a regular file"), "unexpected error: {err}");
        }

        // 3. Symlinked checkpoint directory
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            let gen1 = commit_sample_gen(tmp.path());
            let link_dir = tmp.path().join("gen-1-link");
            symlink(&gen1, &link_dir).unwrap();

            let err = verify_checkpoint_manifest(&link_dir)
                .expect_err("symlinked checkpoint dir must fail")
                .to_string();
            assert!(err.contains("must be a real directory"), "unexpected error: {err}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn cleanup_orphan_checkpoints_preserves_live_pid_and_skips_symlinked_orphan() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().expect("tempdir");

        // Live sibling process PID: parent process is guaranteed alive and != std::process::id().
        let live_pid = std::os::unix::process::parent_id();
        assert_ne!(live_pid, std::process::id());
        let live_tmp = tmp.path().join(format!(".ckpt-gen-1.tmp.{live_pid}.0"));
        std::fs::create_dir_all(&live_tmp).expect("create live-PID tmp dir");
        std::fs::write(live_tmp.join("in_progress.bin"), b"live").unwrap();

        // Symlinked orphan dir pointing to a real directory outside checkpoint root.
        let target_dir = tmp.path().join("real-target");
        std::fs::create_dir_all(&target_dir).expect("create target dir");
        std::fs::write(target_dir.join("keep.txt"), b"keep").unwrap();
        let symlink_orphan = tmp.path().join(".ckpt-gen-2.tmp.99999999.0");
        symlink(&target_dir, &symlink_orphan).expect("create symlinked orphan");

        // On Linux, a dead foreign PID is removed; on non-Linux, foreign PIDs fail closed
        // (preserved) while same-process orphans are removed.
        #[cfg(target_os = "linux")]
        {
            let dead_orphan = tmp.path().join(".ckpt-gen-3.tmp.99999999.1");
            std::fs::create_dir_all(&dead_orphan).expect("create dead orphan");

            let removed = cleanup_orphan_checkpoints(tmp.path()).expect("cleanup");
            assert_eq!(removed, 1, "only the genuine dead-PID orphan dir may be removed");
            assert!(live_tmp.exists(), "live-PID temp dir must be preserved");
            assert!(symlink_orphan.symlink_metadata().is_ok(), "symlinked orphan must be skipped");
            assert!(target_dir.join("keep.txt").exists(), "symlink target must remain untouched");
            assert!(!dead_orphan.exists(), "dead-PID orphan must be removed");
        }
        #[cfg(not(target_os = "linux"))]
        {
            let foreign_orphan = tmp.path().join(".ckpt-gen-3.tmp.99999999.1");
            std::fs::create_dir_all(&foreign_orphan).expect("create foreign orphan");
            let own_orphan = tmp.path().join(format!(".ckpt-gen-4.tmp.{}.1", std::process::id()));
            std::fs::create_dir_all(&own_orphan).expect("create own-PID orphan");

            let removed = cleanup_orphan_checkpoints(tmp.path()).expect("cleanup");
            assert_eq!(removed, 1, "only the same-process orphan dir may be removed on non-Linux");
            assert!(live_tmp.exists(), "live-PID temp dir must be preserved");
            assert!(symlink_orphan.symlink_metadata().is_ok(), "symlinked orphan must be skipped");
            assert!(target_dir.join("keep.txt").exists(), "symlink target must remain untouched");
            assert!(
                foreign_orphan.exists(),
                "foreign-PID orphan must be preserved fail-closed on non-Linux"
            );
            assert!(!own_orphan.exists(), "own-PID orphan must be removed");
        }
    }
}
