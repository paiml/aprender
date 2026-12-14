//! Terminal training receipts and `catch_unwind`-guarded step loop closeout.

use core::{any::Any, fmt};
use std::fs::{self, File};
use std::io::{self, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::*;

/// Canonical schema identifier for [`ReceiptV1`] JSON files.
pub const RECEIPT_SCHEMA: &str = "apr-train-receipt-v1";

/// Error returned while constructing, writing, reading, or closing out a [`ReceiptV1`].
#[derive(Debug)]
pub enum ReceiptError {
    Io(io::Error),
    Wal(WalError),
    Transition(TransitionError),
    NonTerminalStatus(JobStatus),
    InvalidSchema(String),
}

#[rustfmt::skip]
impl fmt::Display for ReceiptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "receipt i/o: {e}"),
            Self::Wal(e) => write!(f, "receipt wal: {e}"),
            Self::Transition(e) => write!(f, "receipt lifecycle: {e}"),
            Self::NonTerminalStatus(s) => write!(f, "non-terminal status: {s:?}"),
            Self::InvalidSchema(s) => write!(f, "unexpected receipt schema: {s}"),
        }
    }
}

impl std::error::Error for ReceiptError {}
#[rustfmt::skip]
impl From<io::Error> for ReceiptError { fn from(e: io::Error) -> Self { Self::Io(e) } }
#[rustfmt::skip]
impl From<WalError> for ReceiptError { fn from(e: WalError) -> Self { Self::Wal(e) } }
#[rustfmt::skip]
impl From<TransitionError> for ReceiptError { fn from(e: TransitionError) -> Self { Self::Transition(e) } }

/// Terminal run receipt persisted atomically as `.receipt.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptV1 {
    pub schema: String,
    pub status: JobStatus,
    pub final_step: u64,
    pub reason: Option<String>,
    pub timestamp_unix_ms: u64,
}

impl ReceiptV1 {
    /// Builds a terminal receipt, refusing any non-terminal [`JobStatus`].
    pub fn new(
        status: JobStatus,
        final_step: u64,
        reason: Option<String>,
        ts: u64,
    ) -> Result<Self, ReceiptError> {
        if !status.is_terminal() {
            return Err(ReceiptError::NonTerminalStatus(status));
        }
        let trimmed = reason.and_then(|r| (!r.trim().is_empty()).then(|| r.trim().to_string()));
        let reason = match status {
            JobStatus::Failed => Some(trimmed.unwrap_or_else(|| "unknown failure".into())),
            JobStatus::Cancelled => Some(trimmed.unwrap_or_else(|| "cancelled".into())),
            _ => trimmed,
        };
        #[rustfmt::skip]
        let receipt = Self { schema: RECEIPT_SCHEMA.into(), status, final_step, reason, timestamp_unix_ms: ts };
        Ok(receipt)
    }
}

/// Atomically writes a terminal [`ReceiptV1`] via `<path>.tmp.<pid>` then rename.
pub fn write_receipt_atomic(path: &Path, receipt: &ReceiptV1) -> Result<(), ReceiptError> {
    if !receipt.status.is_terminal() {
        return Err(ReceiptError::NonTerminalStatus(receipt.status));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut bytes = serde_json::to_vec_pretty(receipt).map_err(io::Error::other)?;
    bytes.push(b'\n');
    #[rustfmt::skip]
    let pid = if cfg!(target_arch = "wasm32") { 0 } else { std::process::id() };
    let mut os = path.as_os_str().to_os_string();
    os.push(format!(".tmp.{pid}"));
    let tmp = PathBuf::from(os);
    #[rustfmt::skip]
    let write_res = File::create(&tmp).and_then(|mut f| { f.write_all(&bytes)?; f.sync_all() });
    #[rustfmt::skip]
    let res = write_res.and_then(|()| fs::rename(&tmp, path));
    res.map_err(|e| {
        let _ = fs::remove_file(&tmp);
        ReceiptError::Io(e)
    })
}

/// Reads and validates a terminal [`ReceiptV1`] from `path`.
pub fn read_receipt(path: &Path) -> Result<ReceiptV1, ReceiptError> {
    let r: ReceiptV1 = serde_json::from_slice(&fs::read(path)?).map_err(io::Error::other)?;
    if r.schema != RECEIPT_SCHEMA {
        return Err(ReceiptError::InvalidSchema(r.schema));
    }
    if !r.status.is_terminal() {
        return Err(ReceiptError::NonTerminalStatus(r.status));
    }
    Ok(r)
}

/// Extracts a non-empty failure reason from a `catch_unwind` panic payload.
#[must_use]
pub fn extract_panic_reason(payload: Box<dyn Any + Send>) -> String {
    #[rustfmt::skip]
    let raw = payload.downcast_ref::<&'static str>().copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str)).unwrap_or("").trim();
    if raw.is_empty() {
        "unknown panic".into()
    } else {
        raw.into()
    }
}

fn record_transition(
    sm: &mut JobStateMachine,
    next: JobStatus,
    wal: &mut Option<&mut EventWalWriter>,
    ts: u64,
) -> Result<(), ReceiptError> {
    let from = sm.status();
    sm.transition(next)?;
    if let Some(w) = wal.as_deref_mut() {
        let seq_id = w.last_seq_id().map_or(0, |s| s.saturating_add(1));
        #[rustfmt::skip]
        let payload = TrainEventPayload::StateChanged { from, to: next };
        w.append(&SequencedTrainEvent {
            seq_id,
            timestamp_unix_ms: ts,
            payload,
        })?;
    }
    Ok(())
}

fn run_steps<E: fmt::Display, F: FnMut(u64) -> Result<(), E>>(
    interrupter: &Interrupter,
    total_steps: u64,
    mut step_fn: F,
) -> (u64, JobStatus, Option<String>) {
    let mut last = 0_u64;
    for step in 0..total_steps {
        if interrupter.should_stop() {
            return (last, JobStatus::Cancelled, None);
        }
        match catch_unwind(AssertUnwindSafe(|| step_fn(step))) {
            Ok(Ok(())) => last = step,
            Ok(Err(e)) => return (last, JobStatus::Failed, Some(e.to_string())),
            Err(p) => return (last, JobStatus::Failed, Some(extract_panic_reason(p))),
        }
    }
    #[rustfmt::skip]
    let status = if interrupter.should_stop() { JobStatus::Cancelled } else { JobStatus::Succeeded };
    (last, status, None)
}

/// Runs `0..total_steps` under `catch_unwind` + `Interrupter`, closing out WAL and `.receipt.json`.
pub fn run_guarded_step_loop<E: fmt::Display, F: FnMut(u64) -> Result<(), E>>(
    sm: &mut JobStateMachine,
    interrupter: &Interrupter,
    mut wal: Option<&mut EventWalWriter>,
    receipt_path: &Path,
    total_steps: u64,
    ts: u64,
    step_fn: F,
) -> Result<ReceiptV1, ReceiptError> {
    if sm.status() != JobStatus::Running {
        record_transition(sm, JobStatus::Running, &mut wal, ts)?;
    }
    let (final_step, status, reason) = run_steps(interrupter, total_steps, step_fn);
    let close_res = (|| -> Result<(), ReceiptError> {
        if status == JobStatus::Cancelled && sm.status() == JobStatus::Running {
            record_transition(sm, JobStatus::Cancelling, &mut wal, ts)?;
        }
        record_transition(sm, status, &mut wal, ts)?;
        wal.as_deref_mut().map_or(Ok(()), EventWalWriter::sync)?;
        Ok(())
    })();
    let receipt = ReceiptV1::new(status, final_step, reason, ts)?;
    write_receipt_atomic(receipt_path, &receipt)?;
    close_res?;
    Ok(receipt)
}
