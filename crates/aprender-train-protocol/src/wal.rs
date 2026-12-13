//! Append-only `events.jsonl` WAL with IEEE CRC-32, tail recovery, and SPSC drain.

use core::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crate::{AndonCode, InlineStr, SequencedTrainEvent, SpscConsumer, TrainEventPayload};

/// Standard IEEE 802.3 CRC-32 checksum.
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (0_u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

#[derive(Debug)]
pub enum WalError {
    Io(io::Error),
    CorruptLine(usize, String),
    NonMonotonicSeq(u64, u64),
}

impl fmt::Display for WalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "wal i/o: {e}"),
            Self::CorruptLine(n, d) => write!(f, "wal line {n}: {d}"),
            Self::NonMonotonicSeq(p, g) => write!(f, "non-monotonic seq {g} <= {p}"),
        }
    }
}
impl std::error::Error for WalError {}
impl From<io::Error> for WalError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WalRecovery {
    pub events: Vec<SequencedTrainEvent>,
    pub valid_bytes: u64,
    pub dropped_tail_bytes: u64,
}

fn check_seq(prev: Option<u64>, got: u64) -> Result<(), WalError> {
    match prev {
        Some(p) if got <= p => Err(WalError::NonMonotonicSeq(p, got)),
        _ => Ok(()),
    }
}

fn decode_slice(raw: &[u8], line_no: usize) -> Result<SequencedTrainEvent, WalError> {
    let bad = |d: &str| WalError::CorruptLine(line_no, d.into());
    let line = std::str::from_utf8(raw).map_err(|e| bad(&e.to_string()))?;
    let Some(rest) = line.strip_prefix("{\"crc32\":\"") else {
        return Err(bad("missing crc32"));
    };
    let rb = rest.as_bytes();
    if rb.len() < 21 || &rb[8..18] != b"\",\"event\":" || rb.last() != Some(&b'}') {
        return Err(bad("invalid envelope"));
    }
    let hex = std::str::from_utf8(&rb[..8]).map_err(|_| bad("bad hex"))?;
    let want = u32::from_str_radix(hex, 16).map_err(|_| bad("bad crc32"))?;
    let payload = &rb[18..rb.len() - 1];
    if crc32_ieee(payload) != want {
        return Err(bad("crc32 mismatch"));
    }
    serde_json::from_slice(payload).map_err(|e| bad(&e.to_string()))
}

/// Recovers valid records from `path`, dropping an incomplete EOF tail line.
pub fn recover_events_wal(path: &Path) -> Result<WalRecovery, WalError> {
    let raw = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(WalRecovery::default()),
        Err(e) => return Err(e.into()),
    };
    let (mut events, mut off, mut line_no, mut dropped_tail_bytes) = (Vec::new(), 0, 0, 0);
    while off < raw.len() {
        line_no += 1;
        let nl = raw[off..].iter().position(|&b| b == b'\n');
        let end = nl.map_or(raw.len(), |i| off + i);
        let s = &raw[off..end];
        let s = s.strip_suffix(b"\r").unwrap_or(s);
        let last_seq = events.last().map(|p: &SequencedTrainEvent| p.seq_id);
        if nl.is_none() {
            if let Ok(ev) = decode_slice(s, line_no) {
                if check_seq(last_seq, ev.seq_id).is_ok() {
                    events.push(ev);
                    off = end;
                }
            }
            dropped_tail_bytes = (raw.len() - off) as u64;
            break;
        }
        if !s.is_empty() {
            let ev = decode_slice(s, line_no)?;
            check_seq(last_seq, ev.seq_id)?;
            events.push(ev);
        }
        off = end + 1;
    }
    let valid_bytes = off as u64;
    Ok(WalRecovery {
        events,
        valid_bytes,
        dropped_tail_bytes,
    })
}

/// Append-only writer for CRC32-protected `events.jsonl` records.
pub struct EventWalWriter {
    writer: BufWriter<File>,
    last_seq: Option<u64>,
}

impl EventWalWriter {
    /// Opens `path`, healing any crash-truncated EOF tail before appending.
    pub fn open(path: &Path) -> Result<Self, WalError> {
        let rec = recover_events_wal(path)?;
        if let Some(p) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(p)?;
        }
        let mut opts = OpenOptions::new();
        opts.create(true).read(true).write(true);
        let mut f = opts.open(path)?;
        if rec.dropped_tail_bytes > 0 {
            f.set_len(rec.valid_bytes)?;
            f.sync_data()?;
        }
        f.seek(SeekFrom::Start(rec.valid_bytes))?;
        let (writer, last_seq) = (BufWriter::new(f), rec.events.last().map(|e| e.seq_id));
        Ok(Self { writer, last_seq })
    }

    #[must_use]
    pub const fn last_seq_id(&self) -> Option<u64> {
        self.last_seq
    }

    /// Appends `ev` if its `seq_id` strictly exceeds the last written `seq_id`.
    pub fn append(&mut self, ev: &SequencedTrainEvent) -> Result<usize, WalError> {
        check_seq(self.last_seq, ev.seq_id)?;
        let p = serde_json::to_string(ev).map_err(io::Error::other)?;
        let crc = crc32_ieee(p.as_bytes());
        let line = format!("{{\"crc32\":\"{crc:08x}\",\"event\":{p}}}\n");
        self.writer.write_all(line.as_bytes())?;
        self.writer.flush()?;
        self.last_seq = Some(ev.seq_id);
        Ok(line.len())
    }

    /// Flushes buffered bytes and calls `sync_data` on the underlying WAL file.
    pub fn sync(&mut self) -> Result<(), WalError> {
        self.writer.flush()?;
        Ok(self.writer.get_ref().sync_data()?)
    }

    /// Drains queued SPSC events to the WAL and emits one `TelemetryOverflow` when `dropped > 0`.
    pub fn drain_ring(
        &mut self,
        cons: &mut SpscConsumer,
        timestamp_unix_ms: u64,
    ) -> Result<(usize, u64, Option<SequencedTrainEvent>), WalError> {
        let mut drained = 0usize;
        while let Some(ev) = cons.try_pop() {
            self.append(&ev)?;
            drained += 1;
        }
        let dropped = cons.take_dropped();
        if dropped == 0 {
            return Ok((drained, 0, None));
        }
        let code = AndonCode::TelemetryOverflow;
        let message = InlineStr::from_trunc(&format!("dropped {dropped} telemetry events"));
        let payload = TrainEventPayload::AndonAlert { code, message };
        let seq_id = self.last_seq.map_or(0, |s| s + 1);
        let ev = SequencedTrainEvent {
            seq_id,
            timestamp_unix_ms,
            payload,
        };
        self.append(&ev)?;
        Ok((drained, dropped, Some(ev)))
    }
}
