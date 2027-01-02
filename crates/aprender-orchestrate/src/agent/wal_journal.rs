//! Crash-safe write-ahead session journal (`CanonicalWalFrameV1`) with
//! domain-separated BLAKE3 hash chaining, single-writer advisory locking,
//! private permissions, unrepresentable receipt invariants, and non-replaying
//! tool recovery.
//!
//! Threat model (narrowed explicitly):
//! - Detects mid-log tampering and crash corruption via `prev_hash`/`frame_hash`.
//! - Defending against suffix truncation by a local attacker with write access to
//!   the WAL directory requires an external authenticated head (out of scope here).
//! - Strictly separated from `ConversationIr`: wire compilers never see WAL frames.

use crate::agent::driver::tool_call_repair::reject_duplicate_json_keys;
use crate::agent::sovereign::receipt::{sha256_hex, PromptReceipt};
use crate::agent::sovereign::sandbox::ToolExecutionReceipt;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, DirBuilder, File, OpenOptions, TryLockError};
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum length of a validated session identifier.
pub const MAX_SESSION_ID_LEN: usize = 64;

/// Current canonical WAL frame schema version.
pub const WAL_SCHEMA_VERSION: u32 = 1;

/// Genesis `prev_hash` for `seq == 1`.
pub const GENESIS_PREV_HASH: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

/// Maximum byte length of a single serialized WAL frame line.
pub const MAX_WAL_FRAME_BYTES: usize = 1024 * 1024;

/// Maximum JSON nesting depth permitted during WAL canonicalization.
pub const MAX_CANONICAL_JSON_DEPTH: usize = 64;

const WAL_HASH_DOMAIN: &[u8] = b"aprender.wal.v1\0";

#[cfg(unix)]
mod unix_open_flags {
    // (O_NOFOLLOW, O_NONBLOCK, O_DIRECTORY)
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "riscv32",
            target_arch = "s390x",
            target_arch = "loongarch64",
        )
    ))]
    const FLAGS: (i32, i32, i32) = (0x20000, 0x0800, 0x10000);

    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    const FLAGS: (i32, i32, i32) = (0x8000, 0x0800, 0x4000);

    #[cfg(all(target_os = "linux", any(target_arch = "powerpc", target_arch = "powerpc64")))]
    const FLAGS: (i32, i32, i32) = (0x10000, 0x0800, 0x4000);

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const FLAGS: (i32, i32, i32) = (0x0100, 0x0004, 0x0010_0000);

    #[cfg(any(
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
    ))]
    const FLAGS: (i32, i32, i32) = (0x0100, 0x0004, 0x0002_0000);

    #[cfg(not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "riscv32",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
            )
        ),
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
    )))]
    compile_error!("unsupported unix target for O_NOFOLLOW/O_NONBLOCK/O_DIRECTORY");

    pub(super) const O_NOFOLLOW: i32 = FLAGS.0;
    pub(super) const O_NONBLOCK: i32 = FLAGS.1;
    pub(super) const O_DIRECTORY: i32 = FLAGS.2;
}

/// Verified external cryptographic receipt (e.g. `apr-browser-mcp` Ed25519 receipt).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifiedExternalReceipt {
    /// Logical MCP server identifier (e.g. `apr-browser`).
    pub server_id: String,
    /// Lowercase 64-hex SHA-256 digest of the canonical receipt payload.
    pub receipt_sha256: String,
    /// Lowercase hex Ed25519 signature verified prior to journaling.
    pub signature_hex: String,
    /// Lowercase hex pinned Ed25519 public key that verified the signature.
    pub public_key_hex: String,
}

fn is_lower_hex_len(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl VerifiedExternalReceipt {
    fn validate_invariants(&self) -> Result<(), JournalError> {
        if self.server_id.is_empty() {
            return Err(JournalError::InvalidRecord(
                "external_receipt.server_id must not be empty".to_string(),
            ));
        }
        if !is_lower_hex_len(&self.receipt_sha256, 64) {
            return Err(JournalError::InvalidRecord(
                "external_receipt.receipt_sha256 must be 64 lowercase hex chars".to_string(),
            ));
        }
        if !is_lower_hex_len(&self.signature_hex, 128) {
            return Err(JournalError::InvalidRecord(
                "external_receipt.signature_hex must be 128 lowercase hex chars".to_string(),
            ));
        }
        if !is_lower_hex_len(&self.public_key_hex, 64) {
            return Err(JournalError::InvalidRecord(
                "external_receipt.public_key_hex must be 64 lowercase hex chars".to_string(),
            ));
        }
        Ok(())
    }
}

/// Terminal outcome of a tool call; invalid receipt combinations are unrepresentable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome_kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ToolOutcomeKind {
    /// Tool executed; a [`ToolExecutionReceipt`] is mandatory.
    Executed {
        /// SHA-256 hex digest of tool output bytes.
        output_sha256: String,
        /// Tool output text.
        content: String,
        /// True iff the executed tool returned an error status.
        is_error: bool,
        /// Mandatory sovereign execution receipt.
        exec_receipt: Box<ToolExecutionReceipt>,
        /// Optional verified external receipt (e.g. browser MCP Ed25519).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        external_receipt: Option<Box<VerifiedExternalReceipt>>,
    },
    /// Tool was rejected before execution (schema or policy failure).
    Rejected {
        /// Structured rejection reason.
        reason: String,
    },
    /// Crash occurred after `ToolIntent` before `ToolOutcome`; non-retryable.
    OutcomeUnknown {
        /// Reason execution outcome could not be confirmed.
        reason: String,
    },
}

/// Persisted write-ahead journal record (strictly separate from `ConversationIr`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "record_type", rename_all = "snake_case", deny_unknown_fields)]
pub enum SessionRecord {
    /// Turn boundary open frame with model provenance and mandatory provider receipt.
    TurnBegin {
        /// Monotonic turn identifier.
        turn_id: u64,
        /// Monotonic actor epoch.
        epoch: u64,
        /// Wire protocol name.
        provider: String,
        /// Resolved snapshot model ID.
        resolved_model_id: String,
        /// Validation budget remaining at turn start.
        validation_budget_remaining: u32,
        /// True iff this turn invokes a model provider (requires `prompt_receipt`).
        is_provider_turn: bool,
        /// Sovereign prompt receipt (mandatory when `is_provider_turn == true`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt_receipt: Option<PromptReceipt>,
    },
    /// Persisted conversation item for audit/replay.
    ConversationItem {
        /// Owning turn ID.
        turn_id: u64,
        /// Role (`user`, `assistant`, `system`, `tool`).
        role: String,
        /// Lowercase SHA-256 hex digest of `payload`.
        content_sha256: String,
        /// Canonical serialized item payload.
        payload: String,
    },
    /// Durable write-ahead intent logged + `fdatasync`ed BEFORE executing any tool.
    ToolIntent {
        /// Owning turn ID.
        turn_id: u64,
        /// Unique tool call ID.
        tool_call_id: String,
        /// Canonical tool name.
        tool_name: String,
        /// Lowercase SHA-256 hex digest of canonical repaired & validated arguments.
        args_sha256: String,
    },
    /// Durable outcome logged + `fdatasync`ed AFTER tool execution or rejection.
    ToolOutcome {
        /// Owning turn ID.
        turn_id: u64,
        /// Matching tool call ID.
        tool_call_id: String,
        /// Outcome variant with enforced receipt invariants.
        kind: ToolOutcomeKind,
    },
    /// Audit record for a late/stale-epoch completion (never silently lost).
    StaleToolOutcome {
        /// Original epoch that issued the tool call.
        original_epoch: u64,
        /// Tool call ID.
        tool_call_id: String,
        /// Concise audit summary.
        summary: String,
    },
    /// Turn boundary close frame (illegal while any `ToolIntent` is unresolved).
    TurnEnd {
        /// Matching turn ID.
        turn_id: u64,
        /// Unified stop reason.
        stop_reason: String,
        /// Total validation retries consumed in this turn.
        validation_retries_used: u32,
    },
    /// Recorded quiescent `/model` switch event with full provenance.
    ModelSwitch {
        /// Previous provider name.
        from_provider: String,
        /// Previous resolved model ID.
        from_model_id: String,
        /// Newly selected provider name.
        to_provider: String,
        /// Newly selected resolved model ID.
        to_model_id: String,
        /// Digest of active model/registry configuration.
        config_digest: String,
    },
}

impl SessionRecord {
    /// Static event kind label for [`EventEnvelopeV1`] projection.
    #[must_use]
    pub const fn event_kind(&self) -> &'static str {
        match self {
            Self::TurnBegin { .. } => "turn_begin",
            Self::ConversationItem { .. } => "conversation_item",
            Self::ToolIntent { .. } => "tool_intent",
            Self::ToolOutcome { .. } => "tool_outcome",
            Self::StaleToolOutcome { .. } => "stale_tool_outcome",
            Self::TurnEnd { .. } => "turn_end",
            Self::ModelSwitch { .. } => "model_switch",
        }
    }

    fn validate_turn_begin(
        epoch: u64,
        is_provider_turn: bool,
        prompt_receipt: Option<&PromptReceipt>,
        frame_turn_epoch: Option<u64>,
    ) -> Result<(), JournalError> {
        if is_provider_turn && prompt_receipt.is_none() {
            return Err(JournalError::InvalidRecord(
                "provider-backed TurnBegin requires prompt_receipt".to_string(),
            ));
        }
        if frame_turn_epoch.is_some_and(|fe| epoch != fe) {
            return Err(JournalError::InvalidRecord(format!(
                "TurnBegin epoch {epoch} does not match frame turn_epoch {}",
                frame_turn_epoch.unwrap_or(epoch)
            )));
        }
        Ok(())
    }

    fn validate_executed_outcome(
        output_sha256: &str,
        content: &str,
        external_receipt: Option<&VerifiedExternalReceipt>,
    ) -> Result<(), JournalError> {
        if output_sha256 != sha256_hex(content.as_bytes()) {
            return Err(JournalError::InvalidRecord(
                "ToolOutcome output_sha256 does not match content".to_string(),
            ));
        }
        if let Some(ext) = external_receipt {
            ext.validate_invariants()?;
        }
        Ok(())
    }

    fn validate_invariants(&self, frame_turn_epoch: Option<u64>) -> Result<(), JournalError> {
        match self {
            Self::TurnBegin { epoch, is_provider_turn, prompt_receipt, .. } => {
                Self::validate_turn_begin(
                    *epoch,
                    *is_provider_turn,
                    prompt_receipt.as_ref(),
                    frame_turn_epoch,
                )
            }
            Self::ConversationItem { content_sha256, payload, .. } => {
                if *content_sha256 != sha256_hex(payload.as_bytes()) {
                    return Err(JournalError::InvalidRecord(
                        "ConversationItem content_sha256 does not match payload".to_string(),
                    ));
                }
                Ok(())
            }
            Self::ToolOutcome {
                kind: ToolOutcomeKind::Executed { output_sha256, content, external_receipt, .. },
                ..
            } => {
                Self::validate_executed_outcome(output_sha256, content, external_receipt.as_deref())
            }
            _ => Ok(()),
        }
    }
}

/// Canonical BLAKE3-chained WAL frame (`CanonicalWalFrameV1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WalFrame {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Strictly contiguous 1-based sequence number.
    pub seq: u64,
    /// Monotonic non-decreasing turn epoch.
    pub turn_epoch: u64,
    /// Session identifier (`^[A-Za-z0-9_-]{1,64}$`).
    pub session_id: String,
    /// Unix timestamp in milliseconds.
    pub ts_unix_ms: u64,
    /// Previous frame's `frame_hash` (or [`GENESIS_PREV_HASH`] for `seq == 1`).
    pub prev_hash: String,
    /// Domain-separated BLAKE3 digest over all metadata fields + canonical `record`.
    pub frame_hash: String,
    /// Embedded session record.
    pub record: SessionRecord,
}

/// Projection compatible with `aprender-studio-protocol` `EventEnvelope` (`#10171`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EventEnvelopeV1 {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Strictly monotonic sequence number.
    pub seq: u64,
    /// Turn epoch.
    pub turn_epoch: u64,
    /// Session identifier.
    pub session_id: String,
    /// Unix timestamp in milliseconds.
    pub ts_unix_ms: u64,
    /// Chain link hash.
    pub prev_hash: String,
    /// Frame hash.
    pub frame_hash: String,
    /// Event kind discriminator.
    pub event_kind: String,
    /// Canonical JSON payload of the record.
    pub payload: Value,
}

impl WalFrame {
    /// Total fallible projection to [`EventEnvelopeV1`] for `apr studio` consumers.
    pub fn to_event_envelope_v1(&self) -> Result<EventEnvelopeV1, JournalError> {
        if self.schema_version != WAL_SCHEMA_VERSION {
            return Err(JournalError::ChainCorrupted {
                line: self.seq as usize,
                detail: format!("unsupported schema_version {}", self.schema_version),
            });
        }
        self.record.validate_invariants(Some(self.turn_epoch))?;
        let payload =
            serde_json::to_value(&self.record).map_err(|e| JournalError::Io(e.to_string()))?;
        Ok(EventEnvelopeV1 {
            schema_version: self.schema_version,
            seq: self.seq,
            turn_epoch: self.turn_epoch,
            session_id: self.session_id.clone(),
            ts_unix_ms: self.ts_unix_ms,
            prev_hash: self.prev_hash.clone(),
            frame_hash: self.frame_hash.clone(),
            event_kind: self.record.event_kind().to_string(),
            payload,
        })
    }
}

/// Interrupted tool detected during crash recovery (`ToolIntent` without `ToolOutcome`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterruptedTool {
    /// Owning turn ID.
    pub turn_id: u64,
    /// Tool call ID that never logged an outcome.
    pub tool_call_id: String,
    /// Canonical tool name.
    pub tool_name: String,
}

/// Result of reading and validating a write-ahead session journal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveredJournal {
    /// All valid committed WAL frames in append order.
    pub frames: Vec<WalFrame>,
    /// True iff unterminated trailing bytes were detected after the last `\n`.
    pub had_corrupt_tail: bool,
    /// Exact byte offset of the last verified `\n` commit boundary.
    pub valid_byte_len: u64,
    /// Last verified `frame_hash` (or [`GENESIS_PREV_HASH`] if empty).
    pub last_hash: String,
    /// Highest observed `turn_epoch` (0 if empty).
    pub last_epoch: u64,
    /// Tools whose `ToolIntent` had no matching `ToolOutcome` (non-retryable `OutcomeUnknown`).
    pub interrupted_tools: Vec<InterruptedTool>,
}

/// Errors produced by [`WalSessionJournal`] and [`recover_journal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JournalError {
    /// Session ID violated `^[A-Za-z0-9_-]{1,64}$`.
    InvalidSessionId(String),
    /// Symlink or path escape detected.
    UnsafePath(String),
    /// Another process already holds the exclusive writer lock for this session.
    AlreadyLocked(String),
    /// Record violated a structural or receipt invariant.
    InvalidRecord(String),
    /// Frame exceeded [`MAX_WAL_FRAME_BYTES`].
    FrameTooLarge(usize),
    /// Writer handle was poisoned after an unrecoverable write/sync failure.
    WriterPoisoned(String),
    /// Corrupt record or hash-chain violation in a committed frame.
    ChainCorrupted {
        /// 1-based line/frame number.
        line: usize,
        /// Verification failure detail.
        detail: String,
    },
    /// Filesystem I/O or serialization failure.
    Io(String),
}

impl fmt::Display for JournalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSessionId(id) => write!(f, "invalid session id '{id}'"),
            Self::UnsafePath(p) => write!(f, "unsafe session path: {p}"),
            Self::AlreadyLocked(id) => {
                write!(f, "session '{id}' is already locked by another writer")
            }
            Self::InvalidRecord(msg) => write!(f, "invalid WAL record: {msg}"),
            Self::FrameTooLarge(n) => {
                write!(f, "WAL frame size {n} exceeds limit {MAX_WAL_FRAME_BYTES}")
            }
            Self::WriterPoisoned(msg) => write!(f, "WAL writer poisoned: {msg}"),
            Self::ChainCorrupted { line, detail } => {
                write!(f, "WAL chain corrupted at frame {line}: {detail}")
            }
            Self::Io(msg) => write!(f, "journal I/O error: {msg}"),
        }
    }
}

impl std::error::Error for JournalError {}

/// Validate a session ID strictly against `^[A-Za-z0-9_-]{1,64}$`.
pub fn validate_session_id(id: &str) -> Result<(), JournalError> {
    let valid = !id.is_empty()
        && id.len() <= MAX_SESSION_ID_LEN
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if !valid {
        return Err(JournalError::InvalidSessionId(id.to_string()));
    }
    Ok(())
}

fn canonicalize_json_bounded(val: &Value, depth: usize) -> Result<Value, JournalError> {
    if depth > MAX_CANONICAL_JSON_DEPTH {
        return Err(JournalError::InvalidRecord(format!(
            "JSON nesting depth {depth} exceeds limit {MAX_CANONICAL_JSON_DEPTH}"
        )));
    }
    match val {
        Value::Object(map) => {
            let mut sorted: BTreeMap<&String, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k, canonicalize_json_bounded(v, depth + 1)?);
            }
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k.clone(), v);
            }
            Ok(Value::Object(out))
        }
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(canonicalize_json_bounded(item, depth + 1)?);
            }
            Ok(Value::Array(out))
        }
        other => Ok(other.clone()),
    }
}

/// Compute lowercase SHA-256 hex digest of a canonical JSON argument value.
#[must_use]
pub fn canonical_args_sha256(val: &Value) -> String {
    let encoded = match canonicalize_json_bounded(val, 0) {
        Ok(canon) => serde_json::to_string(&canon).unwrap_or_default(),
        Err(_) => serde_json::to_string(val).unwrap_or_default(),
    };
    sha256_hex(encoded.as_bytes())
}

fn feed_len_delimited(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// Domain-separated, length-delimited BLAKE3 hash over all [`WalFrame`] metadata
/// fields and canonical JSON of `record`.
pub fn compute_frame_hash(
    schema_version: u32,
    seq: u64,
    turn_epoch: u64,
    session_id: &str,
    ts_unix_ms: u64,
    prev_hash: &str,
    record: &SessionRecord,
) -> Result<String, JournalError> {
    let rec_val = serde_json::to_value(record).map_err(|e| JournalError::Io(e.to_string()))?;
    let canon = canonicalize_json_bounded(&rec_val, 0)?;
    let rec_bytes = serde_json::to_vec(&canon).map_err(|e| JournalError::Io(e.to_string()))?;
    let mut h = blake3::Hasher::new();
    h.update(WAL_HASH_DOMAIN);
    h.update(&schema_version.to_le_bytes());
    h.update(&seq.to_le_bytes());
    h.update(&turn_epoch.to_le_bytes());
    feed_len_delimited(&mut h, session_id.as_bytes());
    h.update(&ts_unix_ms.to_le_bytes());
    feed_len_delimited(&mut h, prev_hash.as_bytes());
    feed_len_delimited(&mut h, &rec_bytes);
    Ok(h.finalize().to_hex().to_string())
}

#[cfg(unix)]
fn set_fd_mode(file: &File, mode: u32) -> Result<(), JournalError> {
    use std::os::unix::fs::PermissionsExt;
    file.set_permissions(fs::Permissions::from_mode(mode))
        .map_err(|e| JournalError::Io(e.to_string()))
}

#[cfg(not(unix))]
fn set_fd_mode(_file: &File, _mode: u32) -> Result<(), JournalError> {
    Ok(())
}

fn is_symlink_loop_error(e: &std::io::Error) -> bool {
    #[cfg(target_os = "linux")]
    if e.raw_os_error() == Some(40) {
        return true;
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    ))]
    if e.raw_os_error() == Some(62) {
        return true;
    }
    #[cfg(target_os = "freebsd")]
    if e.raw_os_error() == Some(31) {
        return true;
    }
    #[cfg(target_os = "netbsd")]
    if e.raw_os_error() == Some(79) {
        return true;
    }
    let _ = e;
    false
}

fn map_open_err(path: &Path, e: std::io::Error) -> JournalError {
    if is_symlink_loop_error(&e) {
        return JournalError::UnsafePath(format!("symlink forbidden: {}", path.display()));
    }
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return JournalError::UnsafePath(format!("symlink forbidden: {}", path.display()));
        }
    }
    JournalError::Io(e.to_string())
}

fn reject_if_symlink(path: &Path) -> Result<(), JournalError> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(JournalError::UnsafePath(format!("symlink forbidden: {}", path.display())));
        }
    }
    Ok(())
}

fn verify_regular_handle(file: &File, path: &Path) -> Result<(), JournalError> {
    let meta = file.metadata().map_err(|e| JournalError::Io(e.to_string()))?;
    if !meta.is_file() {
        return Err(JournalError::UnsafePath(format!("not a regular file: {}", path.display())));
    }
    Ok(())
}

fn open_nofollow_dir(dir: &Path) -> Result<File, JournalError> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(
            unix_open_flags::O_NOFOLLOW
                | unix_open_flags::O_NONBLOCK
                | unix_open_flags::O_DIRECTORY,
        );
    }
    let file = opts.open(dir).map_err(|e| {
        if e.kind() == ErrorKind::NotADirectory {
            if let Ok(meta) = fs::symlink_metadata(dir) {
                if meta.file_type().is_symlink() {
                    return JournalError::UnsafePath(format!(
                        "symlink forbidden: {}",
                        dir.display()
                    ));
                }
            }
            return JournalError::UnsafePath(format!("not a directory: {}", dir.display()));
        }
        map_open_err(dir, e)
    })?;
    let meta = file.metadata().map_err(|e| JournalError::Io(e.to_string()))?;
    if !meta.is_dir() {
        return Err(JournalError::UnsafePath(format!("not a directory: {}", dir.display())));
    }
    Ok(file)
}

fn create_or_open_private_dir(path: &Path) -> Result<bool, JournalError> {
    reject_if_symlink(path)?;
    let mut builder = DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    let created = match builder.create(path) {
        Ok(()) => true,
        Err(e) if e.kind() == ErrorKind::AlreadyExists => false,
        Err(e) => return Err(map_open_err(path, e)),
    };
    let dir_fd = open_nofollow_dir(path)?;
    set_fd_mode(&dir_fd, 0o700)?;
    Ok(created)
}

fn open_regular_file_nofollow(path: &Path, opts: &mut OpenOptions) -> Result<File, JournalError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(unix_open_flags::O_NOFOLLOW | unix_open_flags::O_NONBLOCK);
    }
    let file = opts.open(path).map_err(|e| map_open_err(path, e))?;
    verify_regular_handle(&file, path)?;
    Ok(file)
}

fn open_private_regular_file(path: &Path, opts: &mut OpenOptions) -> Result<File, JournalError> {
    let file = open_regular_file_nofollow(path, opts)?;
    set_fd_mode(&file, 0o600)?;
    Ok(file)
}

fn now_unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

fn sync_parent_dir(dir: &Path) -> Result<(), JournalError> {
    let d = open_nofollow_dir(dir)?;
    d.sync_all().map_err(|e| JournalError::Io(format!("sync dir {}: {e}", dir.display())))
}

/// Exclusive-writer handle for one session's BLAKE3-chained write-ahead journal.
pub struct WalSessionJournal {
    session_id: String,
    session_dir: PathBuf,
    journal_path: PathBuf,
    _lock_file: File,
    writer: File,
    next_seq: u64,
    last_hash: String,
    last_epoch: u64,
    open_intents: BTreeMap<String, (u64, String)>,
    poisoned: bool,
}

type OpenJournalState = (u64, String, u64, BTreeMap<String, (u64, String)>);

fn check_journal_exists_no_symlink(journal_path: &Path) -> Result<bool, JournalError> {
    match fs::symlink_metadata(journal_path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(JournalError::UnsafePath(format!("symlink forbidden: {}", journal_path.display())))
        }
        Ok(_) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(JournalError::Io(e.to_string())),
    }
}

fn recover_existing_journal_state(
    canonical_dir: &Path,
    journal_path: &Path,
    session_id: &str,
) -> Result<OpenJournalState, JournalError> {
    let rec = recover_journal(journal_path)?;
    if let Some(first) = rec.frames.first() {
        if first.session_id != session_id {
            return Err(JournalError::ChainCorrupted {
                line: 1,
                detail: format!(
                    "journal session_id '{}' does not match requested '{session_id}'",
                    first.session_id
                ),
            });
        }
    }
    if rec.had_corrupt_tail {
        let mut trunc_opts = OpenOptions::new();
        trunc_opts.write(true);
        let trunc = open_private_regular_file(journal_path, &mut trunc_opts)?;
        trunc.set_len(rec.valid_byte_len).map_err(|e| JournalError::Io(e.to_string()))?;
        trunc.sync_data().map_err(|e| JournalError::Io(e.to_string()))?;
        sync_parent_dir(canonical_dir)?;
    }
    let intents = rec
        .interrupted_tools
        .into_iter()
        .map(|t| (t.tool_call_id, (t.turn_id, t.tool_name)))
        .collect();
    Ok((rec.frames.len() as u64 + 1, rec.last_hash, rec.last_epoch, intents))
}

impl WalSessionJournal {
    /// Open or create a private, single-writer session journal under `sessions_root`.
    pub fn open(sessions_root: &Path, session_id: &str) -> Result<Self, JournalError> {
        validate_session_id(session_id)?;
        fs::create_dir_all(sessions_root).map_err(|e| JournalError::Io(e.to_string()))?;
        let canonical_root =
            fs::canonicalize(sessions_root).map_err(|e| JournalError::Io(e.to_string()))?;

        let session_dir = canonical_root.join(session_id);
        if create_or_open_private_dir(&session_dir)? {
            sync_parent_dir(&canonical_root)?;
        }

        let canonical_dir =
            fs::canonicalize(&session_dir).map_err(|e| JournalError::Io(e.to_string()))?;
        if !canonical_dir.starts_with(&canonical_root) {
            return Err(JournalError::UnsafePath(format!(
                "{} escaped {}",
                canonical_dir.display(),
                canonical_root.display()
            )));
        }

        let lock_path = canonical_dir.join(".writer.lock");
        let mut lock_opts = OpenOptions::new();
        lock_opts.create(true).read(true).write(true).truncate(false);
        let lock_file = open_private_regular_file(&lock_path, &mut lock_opts)?;
        match lock_file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                return Err(JournalError::AlreadyLocked(session_id.to_string()));
            }
            Err(TryLockError::Error(e)) => return Err(JournalError::Io(e.to_string())),
        }

        let journal_path = canonical_dir.join("journal.jsonl");
        let journal_existed = check_journal_exists_no_symlink(&journal_path)?;
        let (next_seq, last_hash, last_epoch, open_intents) = if journal_existed {
            recover_existing_journal_state(&canonical_dir, &journal_path, session_id)?
        } else {
            (1, GENESIS_PREV_HASH.to_string(), 0, BTreeMap::new())
        };

        let mut writer_opts = OpenOptions::new();
        writer_opts.create(true).append(true);
        let writer = open_private_regular_file(&journal_path, &mut writer_opts)?;
        if !journal_existed {
            sync_parent_dir(&canonical_dir)?;
        }

        Ok(Self {
            session_id: session_id.to_string(),
            session_dir: canonical_dir,
            journal_path,
            _lock_file: lock_file,
            writer,
            next_seq,
            last_hash,
            last_epoch,
            open_intents,
            poisoned: false,
        })
    }

    /// Path to `journal.jsonl`.
    #[must_use]
    pub fn journal_path(&self) -> &Path {
        &self.journal_path
    }

    /// Returns true if the writer handle has been poisoned by an unrecoverable I/O failure.
    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    fn rollback_failed_append(&mut self, pre_offset: u64) {
        let trunc_ok = self.writer.set_len(pre_offset).is_ok() && self.writer.sync_data().is_ok();
        if !trunc_ok {
            self.poisoned = true;
        }
    }

    /// Durably append one [`SessionRecord`] wrapped in a [`WalFrame`] and `fdatasync`.
    pub fn append_durable(
        &mut self,
        turn_epoch: u64,
        record: &SessionRecord,
    ) -> Result<WalFrame, JournalError> {
        if self.poisoned {
            return Err(JournalError::WriterPoisoned(
                "writer handle poisoned after previous write/sync failure".to_string(),
            ));
        }
        record.validate_invariants(Some(turn_epoch))?;
        if turn_epoch < self.last_epoch {
            return Err(JournalError::InvalidRecord(format!(
                "non-monotonic turn_epoch {turn_epoch} < {}",
                self.last_epoch
            )));
        }
        validate_intent_transition(record, &self.open_intents)?;

        let seq = self.next_seq;
        let ts_unix_ms = now_unix_ms();
        let frame_hash = compute_frame_hash(
            WAL_SCHEMA_VERSION,
            seq,
            turn_epoch,
            &self.session_id,
            ts_unix_ms,
            &self.last_hash,
            record,
        )?;
        let frame = WalFrame {
            schema_version: WAL_SCHEMA_VERSION,
            seq,
            turn_epoch,
            session_id: self.session_id.clone(),
            ts_unix_ms,
            prev_hash: self.last_hash.clone(),
            frame_hash: frame_hash.clone(),
            record: record.clone(),
        };
        let mut line =
            serde_json::to_string(&frame).map_err(|e| JournalError::Io(e.to_string()))?;
        line.push('\n');
        if line.len() > MAX_WAL_FRAME_BYTES {
            return Err(JournalError::FrameTooLarge(line.len()));
        }

        let pre_offset = self.writer.metadata().map_err(|e| JournalError::Io(e.to_string()))?.len();

        if let Err(e) =
            self.writer.write_all(line.as_bytes()).and_then(|()| self.writer.sync_data())
        {
            self.rollback_failed_append(pre_offset);
            return Err(JournalError::Io(e.to_string()));
        }

        apply_intent_transition(record, &mut self.open_intents);
        self.next_seq += 1;
        self.last_hash = frame_hash;
        self.last_epoch = turn_epoch;
        Ok(frame)
    }

    /// Truncate ONLY proven unterminated trailing bytes after the last verified `\n`.
    pub fn truncate_uncommitted_tail(&mut self) -> Result<u64, JournalError> {
        let rec = recover_journal(&self.journal_path)?;
        if let Some(first) = rec.frames.first() {
            if first.session_id != self.session_id {
                return Err(JournalError::ChainCorrupted {
                    line: 1,
                    detail: format!(
                        "journal session_id '{}' does not match writer session_id '{}'",
                        first.session_id, self.session_id
                    ),
                });
            }
        }
        if rec.had_corrupt_tail {
            let mut trunc_opts = OpenOptions::new();
            trunc_opts.write(true);
            let f = open_private_regular_file(&self.journal_path, &mut trunc_opts)?;
            f.set_len(rec.valid_byte_len).map_err(|e| JournalError::Io(e.to_string()))?;
            f.sync_data().map_err(|e| JournalError::Io(e.to_string()))?;
            sync_parent_dir(&self.session_dir)?;
            let mut reopen_opts = OpenOptions::new();
            reopen_opts.create(true).append(true);
            self.writer = open_private_regular_file(&self.journal_path, &mut reopen_opts)?;
        }
        self.next_seq = rec.frames.len() as u64 + 1;
        self.last_hash = rec.last_hash;
        self.last_epoch = rec.last_epoch;
        self.open_intents = rec
            .interrupted_tools
            .into_iter()
            .map(|t| (t.tool_call_id, (t.turn_id, t.tool_name)))
            .collect();
        self.poisoned = false;
        Ok(rec.valid_byte_len)
    }
}

struct ChainState {
    expected_seq: u64,
    expected_prev: String,
    session_id: Option<String>,
    last_epoch: u64,
    open_intents: BTreeMap<String, (u64, String)>,
}

fn validate_intent_transition(
    record: &SessionRecord,
    open_intents: &BTreeMap<String, (u64, String)>,
) -> Result<(), JournalError> {
    match record {
        SessionRecord::ToolIntent { tool_call_id, .. } => {
            if open_intents.contains_key(tool_call_id) {
                return Err(JournalError::InvalidRecord(format!(
                    "duplicate open ToolIntent '{tool_call_id}'"
                )));
            }
        }
        SessionRecord::ToolOutcome { turn_id, tool_call_id, .. } => {
            let Some((intent_turn_id, _)) = open_intents.get(tool_call_id) else {
                return Err(JournalError::InvalidRecord(format!(
                    "ToolOutcome for unknown or already-resolved tool_call_id '{tool_call_id}'"
                )));
            };
            if intent_turn_id != turn_id {
                return Err(JournalError::InvalidRecord(format!(
                    "ToolOutcome turn_id {turn_id} does not match ToolIntent turn_id {intent_turn_id} for '{tool_call_id}'"
                )));
            }
        }
        SessionRecord::TurnEnd { turn_id, .. } => {
            let unresolved: BTreeSet<&str> = open_intents
                .iter()
                .filter(|(_, (tid, _))| tid == turn_id)
                .map(|(id, _)| id.as_str())
                .collect();
            if !unresolved.is_empty() {
                return Err(JournalError::InvalidRecord(format!(
                    "TurnEnd for turn {turn_id} with unresolved ToolIntent(s): {:?}",
                    unresolved
                )));
            }
        }
        _ => {}
    }
    Ok(())
}

fn apply_intent_transition(
    record: &SessionRecord,
    open_intents: &mut BTreeMap<String, (u64, String)>,
) {
    match record {
        SessionRecord::ToolIntent { turn_id, tool_call_id, tool_name, .. } => {
            open_intents.insert(tool_call_id.clone(), (*turn_id, tool_name.clone()));
        }
        SessionRecord::ToolOutcome { tool_call_id, .. } => {
            open_intents.remove(tool_call_id);
        }
        _ => {}
    }
}

fn verify_frame_line(raw_line: &[u8], state: &mut ChainState) -> Result<WalFrame, JournalError> {
    let line_no = state.expected_seq as usize;
    if raw_line.len() > MAX_WAL_FRAME_BYTES {
        return Err(JournalError::ChainCorrupted {
            line: line_no,
            detail: format!("frame exceeds {MAX_WAL_FRAME_BYTES} bytes"),
        });
    }
    let text = std::str::from_utf8(raw_line).map_err(|e| JournalError::ChainCorrupted {
        line: line_no,
        detail: format!("invalid UTF-8: {e}"),
    })?;
    reject_duplicate_json_keys(text)
        .map_err(|e| JournalError::ChainCorrupted { line: line_no, detail: e.to_string() })?;
    let frame: WalFrame = serde_json::from_str(text)
        .map_err(|e| JournalError::ChainCorrupted { line: line_no, detail: e.to_string() })?;
    verify_frame_invariants(&frame, state, line_no)?;
    Ok(frame)
}

fn verify_frame_session(
    session_id: &str,
    state: &mut ChainState,
    line_no: usize,
) -> Result<(), JournalError> {
    if let Some(ref sid) = state.session_id {
        if session_id != sid {
            return Err(JournalError::ChainCorrupted {
                line: line_no,
                detail: format!("session_id mismatch '{session_id}' != '{sid}'"),
            });
        }
        return Ok(());
    }
    validate_session_id(session_id)
        .map_err(|e| JournalError::ChainCorrupted { line: line_no, detail: e.to_string() })?;
    state.session_id = Some(session_id.to_string());
    Ok(())
}

fn verify_frame_invariants(
    frame: &WalFrame,
    state: &mut ChainState,
    line_no: usize,
) -> Result<(), JournalError> {
    if frame.schema_version != WAL_SCHEMA_VERSION {
        return Err(JournalError::ChainCorrupted {
            line: line_no,
            detail: format!("unsupported schema_version {}", frame.schema_version),
        });
    }
    if frame.seq != state.expected_seq {
        return Err(JournalError::ChainCorrupted {
            line: line_no,
            detail: format!("non-contiguous seq {} (expected {})", frame.seq, state.expected_seq),
        });
    }
    if frame.turn_epoch < state.last_epoch {
        return Err(JournalError::ChainCorrupted {
            line: line_no,
            detail: format!("turn_epoch regressed {} < {}", frame.turn_epoch, state.last_epoch),
        });
    }
    verify_frame_session(&frame.session_id, state, line_no)?;
    if frame.prev_hash != state.expected_prev {
        return Err(JournalError::ChainCorrupted {
            line: line_no,
            detail: "prev_hash mismatch".to_string(),
        });
    }
    frame
        .record
        .validate_invariants(Some(frame.turn_epoch))
        .map_err(|e| JournalError::ChainCorrupted { line: line_no, detail: e.to_string() })?;
    let expected_hash = compute_frame_hash(
        frame.schema_version,
        frame.seq,
        frame.turn_epoch,
        &frame.session_id,
        frame.ts_unix_ms,
        &frame.prev_hash,
        &frame.record,
    )?;
    if frame.frame_hash != expected_hash {
        return Err(JournalError::ChainCorrupted {
            line: line_no,
            detail: "frame_hash mismatch".to_string(),
        });
    }
    validate_intent_transition(&frame.record, &state.open_intents)
        .map_err(|e| JournalError::ChainCorrupted { line: line_no, detail: e.to_string() })?;
    apply_intent_transition(&frame.record, &mut state.open_intents);
    state.expected_seq += 1;
    state.expected_prev = frame.frame_hash.clone();
    state.last_epoch = frame.turn_epoch;
    Ok(())
}

enum LineRead {
    Eof,
    CompleteLine,
    UnterminatedTail,
    LineTooLong(usize),
}

enum ChunkStep {
    Continue(usize),
    Done(LineRead, usize),
}

fn process_line_chunk(avail: &[u8], buf: &mut Vec<u8>, max_line_bytes: usize) -> ChunkStep {
    if let Some(nl_pos) = avail.iter().position(|&b| b == b'\n') {
        let total = buf.len() + nl_pos;
        if total > max_line_bytes {
            return ChunkStep::Done(LineRead::LineTooLong(total), 0);
        }
        buf.extend_from_slice(&avail[..nl_pos]);
        return ChunkStep::Done(LineRead::CompleteLine, nl_pos + 1);
    }
    let total = buf.len() + avail.len();
    if total > max_line_bytes {
        return ChunkStep::Done(LineRead::LineTooLong(total), 0);
    }
    buf.extend_from_slice(avail);
    ChunkStep::Continue(avail.len())
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_line_bytes: usize,
) -> Result<LineRead, JournalError> {
    buf.clear();
    loop {
        let avail = match reader.fill_buf() {
            Ok(avail) => avail,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(JournalError::Io(e.to_string())),
        };
        if avail.is_empty() {
            return Ok(if buf.is_empty() { LineRead::Eof } else { LineRead::UnterminatedTail });
        }
        match process_line_chunk(avail, buf, max_line_bytes) {
            ChunkStep::Continue(n) => reader.consume(n),
            ChunkStep::Done(res, n) => {
                reader.consume(n);
                return Ok(res);
            }
        }
    }
}

/// Recover committed frames and identify any interrupted `ToolIntent`s without
/// mutating the original journal file.
pub fn recover_journal(journal_path: &Path) -> Result<RecoveredJournal, JournalError> {
    let mut read_opts = OpenOptions::new();
    read_opts.read(true);
    let file = open_regular_file_nofollow(journal_path, &mut read_opts)?;
    let mut reader = BufReader::new(file);

    let mut state = ChainState {
        expected_seq: 1,
        expected_prev: GENESIS_PREV_HASH.to_string(),
        session_id: None,
        last_epoch: 0,
        open_intents: BTreeMap::new(),
    };

    let mut frames = Vec::new();
    let mut line_buf = Vec::new();
    let mut valid_byte_len = 0u64;
    let mut had_corrupt_tail = false;

    loop {
        match read_bounded_line(&mut reader, &mut line_buf, MAX_WAL_FRAME_BYTES)? {
            LineRead::Eof => break,
            LineRead::UnterminatedTail => {
                // Unterminated trailing bytes after the last verified `\n` commit boundary.
                had_corrupt_tail = true;
                break;
            }
            LineRead::LineTooLong(len) => {
                return Err(JournalError::ChainCorrupted {
                    line: state.expected_seq as usize,
                    detail: format!("frame size {len} exceeds {MAX_WAL_FRAME_BYTES} bytes"),
                });
            }
            LineRead::CompleteLine => {
                let frame = verify_frame_line(&line_buf, &mut state)?;
                valid_byte_len += line_buf.len() as u64 + 1;
                frames.push(frame);
            }
        }
    }

    let interrupted_tools = state
        .open_intents
        .into_iter()
        .map(|(tool_call_id, (turn_id, tool_name))| InterruptedTool {
            turn_id,
            tool_call_id,
            tool_name,
        })
        .collect();

    Ok(RecoveredJournal {
        frames,
        had_corrupt_tail,
        valid_byte_len,
        last_hash: state.expected_prev,
        last_epoch: state.last_epoch,
        interrupted_tools,
    })
}

#[cfg(test)]
#[path = "wal_journal_tests.rs"]
mod tests;
