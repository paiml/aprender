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
use std::fs::{self, File, OpenOptions};
use std::io::Write;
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

const WAL_HASH_DOMAIN: &[u8] = b"aprender.wal.v1\0";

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

    fn validate_invariants(&self) -> Result<(), JournalError> {
        if let Self::TurnBegin { is_provider_turn: true, prompt_receipt: None, .. } = self {
            return Err(JournalError::InvalidRecord(
                "provider-backed TurnBegin requires prompt_receipt".to_string(),
            ));
        }
        Ok(())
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
        self.record.validate_invariants()?;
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

fn canonicalize_json(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, Value> =
                map.iter().map(|(k, v)| (k, canonicalize_json(v))).collect();
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k.clone(), v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

/// Compute lowercase SHA-256 hex digest of a canonical JSON argument value.
#[must_use]
pub fn canonical_args_sha256(val: &Value) -> String {
    let canon = canonicalize_json(val);
    let encoded = serde_json::to_string(&canon).unwrap_or_default();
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
    let rec_bytes = serde_json::to_vec(&canonicalize_json(&rec_val))
        .map_err(|e| JournalError::Io(e.to_string()))?;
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
fn set_dir_mode_0700(path: &Path) -> Result<(), JournalError> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
        .map_err(|e| JournalError::Io(e.to_string()))
}

#[cfg(not(unix))]
fn set_dir_mode_0700(_path: &Path) -> Result<(), JournalError> {
    Ok(())
}

#[cfg(unix)]
fn set_file_mode_0600(path: &Path) -> Result<(), JournalError> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
        .map_err(|e| JournalError::Io(e.to_string()))
}

#[cfg(not(unix))]
fn set_file_mode_0600(_path: &Path) -> Result<(), JournalError> {
    Ok(())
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

fn now_unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

fn sync_parent_dir(dir: &Path) -> Result<(), JournalError> {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(())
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
}

impl WalSessionJournal {
    /// Open or create a private, single-writer session journal under `sessions_root`.
    pub fn open(sessions_root: &Path, session_id: &str) -> Result<Self, JournalError> {
        validate_session_id(session_id)?;
        fs::create_dir_all(sessions_root).map_err(|e| JournalError::Io(e.to_string()))?;
        let canonical_root =
            fs::canonicalize(sessions_root).map_err(|e| JournalError::Io(e.to_string()))?;

        let session_dir = canonical_root.join(session_id);
        reject_if_symlink(&session_dir)?;
        fs::create_dir_all(&session_dir).map_err(|e| JournalError::Io(e.to_string()))?;
        set_dir_mode_0700(&session_dir)?;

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
        reject_if_symlink(&lock_path)?;
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| JournalError::Io(e.to_string()))?;
        verify_regular_handle(&lock_file, &lock_path)?;
        set_file_mode_0600(&lock_path)?;
        lock_file.try_lock().map_err(|_| JournalError::AlreadyLocked(session_id.to_string()))?;

        let journal_path = canonical_dir.join("journal.jsonl");
        reject_if_symlink(&journal_path)?;
        let (next_seq, last_hash, last_epoch) = if journal_path.exists() {
            let rec = recover_journal(&journal_path)?;
            if rec.had_corrupt_tail {
                let trunc = OpenOptions::new()
                    .write(true)
                    .open(&journal_path)
                    .map_err(|e| JournalError::Io(e.to_string()))?;
                trunc.set_len(rec.valid_byte_len).map_err(|e| JournalError::Io(e.to_string()))?;
                trunc.sync_data().map_err(|e| JournalError::Io(e.to_string()))?;
                sync_parent_dir(&canonical_dir)?;
            }
            (rec.frames.len() as u64 + 1, rec.last_hash, rec.last_epoch)
        } else {
            (1, GENESIS_PREV_HASH.to_string(), 0)
        };

        let writer = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&journal_path)
            .map_err(|e| JournalError::Io(e.to_string()))?;
        verify_regular_handle(&writer, &journal_path)?;
        set_file_mode_0600(&journal_path)?;

        Ok(Self {
            session_id: session_id.to_string(),
            session_dir: canonical_dir,
            journal_path,
            _lock_file: lock_file,
            writer,
            next_seq,
            last_hash,
            last_epoch,
        })
    }

    /// Path to `journal.jsonl`.
    #[must_use]
    pub fn journal_path(&self) -> &Path {
        &self.journal_path
    }

    /// Durably append one [`SessionRecord`] wrapped in a [`WalFrame`] and `fdatasync`.
    pub fn append_durable(
        &mut self,
        turn_epoch: u64,
        record: &SessionRecord,
    ) -> Result<WalFrame, JournalError> {
        record.validate_invariants()?;
        if turn_epoch < self.last_epoch {
            return Err(JournalError::InvalidRecord(format!(
                "non-monotonic turn_epoch {turn_epoch} < {}",
                self.last_epoch
            )));
        }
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
        self.writer.write_all(line.as_bytes()).map_err(|e| JournalError::Io(e.to_string()))?;
        self.writer.sync_data().map_err(|e| JournalError::Io(e.to_string()))?;
        self.next_seq += 1;
        self.last_hash = frame_hash;
        self.last_epoch = turn_epoch;
        Ok(frame)
    }

    /// Truncate ONLY proven unterminated trailing bytes after the last verified `\n`.
    pub fn truncate_uncommitted_tail(&mut self) -> Result<u64, JournalError> {
        let rec = recover_journal(&self.journal_path)?;
        if !rec.had_corrupt_tail {
            return Ok(rec.valid_byte_len);
        }
        let f = OpenOptions::new()
            .write(true)
            .open(&self.journal_path)
            .map_err(|e| JournalError::Io(e.to_string()))?;
        verify_regular_handle(&f, &self.journal_path)?;
        f.set_len(rec.valid_byte_len).map_err(|e| JournalError::Io(e.to_string()))?;
        f.sync_data().map_err(|e| JournalError::Io(e.to_string()))?;
        sync_parent_dir(&self.session_dir)?;
        self.writer = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.journal_path)
            .map_err(|e| JournalError::Io(e.to_string()))?;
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
        .validate_invariants()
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
    update_intent_state(&frame.record, &mut state.open_intents, line_no)?;
    state.expected_seq += 1;
    state.expected_prev = frame.frame_hash.clone();
    state.last_epoch = frame.turn_epoch;
    Ok(())
}

fn update_intent_state(
    record: &SessionRecord,
    open_intents: &mut BTreeMap<String, (u64, String)>,
    line_no: usize,
) -> Result<(), JournalError> {
    match record {
        SessionRecord::ToolIntent { turn_id, tool_call_id, tool_name, .. } => {
            open_intents.insert(tool_call_id.clone(), (*turn_id, tool_name.clone()));
        }
        SessionRecord::ToolOutcome { tool_call_id, .. } => {
            open_intents.remove(tool_call_id);
        }
        SessionRecord::TurnEnd { turn_id, .. } => {
            let unresolved: BTreeSet<&str> = open_intents
                .iter()
                .filter(|(_, (tid, _))| tid == turn_id)
                .map(|(id, _)| id.as_str())
                .collect();
            if !unresolved.is_empty() {
                return Err(JournalError::ChainCorrupted {
                    line: line_no,
                    detail: format!(
                        "TurnEnd for turn {turn_id} with unresolved ToolIntent(s): {:?}",
                        unresolved
                    ),
                });
            }
        }
        _ => {}
    }
    Ok(())
}

/// Recover committed frames and identify any interrupted `ToolIntent`s without
/// mutating the original journal file.
pub fn recover_journal(journal_path: &Path) -> Result<RecoveredJournal, JournalError> {
    reject_if_symlink(journal_path)?;
    let bytes = fs::read(journal_path).map_err(|e| JournalError::Io(e.to_string()))?;

    let mut state = ChainState {
        expected_seq: 1,
        expected_prev: GENESIS_PREV_HASH.to_string(),
        session_id: None,
        last_epoch: 0,
        open_intents: BTreeMap::new(),
    };

    let mut frames = Vec::new();
    let mut offset = 0usize;
    let mut had_corrupt_tail = false;

    while offset < bytes.len() {
        let Some(rel_nl) = bytes[offset..].iter().position(|&b| b == b'\n') else {
            // Unterminated trailing bytes after the last verified `\n` commit boundary.
            had_corrupt_tail = true;
            break;
        };
        let line_bytes = &bytes[offset..offset + rel_nl];
        let frame = verify_frame_line(line_bytes, &mut state)?;
        frames.push(frame);
        offset += rel_nl + 1;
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
        valid_byte_len: offset as u64,
        last_hash: state.expected_prev,
        last_epoch: state.last_epoch,
        interrupted_tools,
    })
}

#[cfg(test)]
#[path = "wal_journal_tests.rs"]
mod tests;
