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

/// Resumable trainer position and scalar state persisted in `trainer_state.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainerCheckpointState {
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
    /// Active learning rate at checkpoint time.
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
    let install_result = HANDLER_INSTALL_STATE.get_or_init(|| {
        let handler_flag = Arc::clone(flag);
        ctrlc::set_handler(move || {
            handler_flag.store(true, Ordering::Release);
        })
        .map_err(|e| format!("Failed to install cooperative SIGTERM/SIGINT handler: {e}"))
    });

    match install_result {
        Ok(()) => {
            flag.store(false, Ordering::Release);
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
fn is_other_process_alive(pid: u32) -> bool {
    if pid == std::process::id() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        Path::new("/proc").join(pid.to_string()).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        false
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

/// Parse a `gen-<N>` directory name into its generation number `N`.
fn parse_generation_name(name: &str) -> Option<u64> {
    let suffix = name.strip_prefix("gen-")?;
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    suffix.parse::<u64>().ok()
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

/// Verify `manifest.json` and every file's byte length and SHA-256 digest in `dir`.
///
/// # Errors
/// Returns an error if `manifest.json` is missing/malformed, has an unsupported
/// schema version, disagrees with its `gen-<N>` directory name, omits required
/// checkpoint files, references non-regular/unsafe paths, or fails size/SHA-256 checks.
pub fn verify_checkpoint_manifest(dir: &Path) -> crate::Result<CheckpointManifest> {
    let manifest_path = dir.join("manifest.json");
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

    if let Some(dir_gen) = dir.file_name().and_then(|n| n.to_str()).and_then(parse_generation_name)
    {
        if manifest.generation != dir_gen {
            return Err(crate::Error::Validation(format!(
                "Checkpoint manifest {} generation {} does not match directory gen-{dir_gen}",
                manifest_path.display(),
                manifest.generation
            )));
        }
    }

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
