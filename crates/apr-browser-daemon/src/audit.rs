//! Append-only SHA256 `prev_hash` hash-chained audit ledger.

use crate::DaemonError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;

const GENESIS_PREV_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Single hash-chained audit record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditEntry {
    /// Monotonic sequence index (`0`, `1`, ...).
    pub seq: u64,
    /// UTC UNIX timestamp (seconds).
    pub ts_unix: u64,
    /// Profile slug (`dev`, `coursera`, ...).
    pub profile: String,
    /// Redacted action summary.
    pub action: String,
    /// `entry_hash` of the preceding entry (`0x64` for genesis).
    pub prev_hash: String,
    /// SHA256 digest of `(seq, ts_unix, profile, action, prev_hash)`.
    pub entry_hash: String,
}

impl AuditEntry {
    fn compute_hash(
        seq: u64,
        ts_unix: u64,
        profile: &str,
        action: &str,
        prev_hash: &str,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"apr-browser-daemon:audit-entry:v1");
        hasher.update(seq.to_le_bytes());
        hasher.update(ts_unix.to_le_bytes());
        for field in [profile, action, prev_hash] {
            hasher.update((field.len() as u64).to_le_bytes());
            hasher.update(field.as_bytes());
        }
        let bytes = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in bytes {
            let _ = write!(hex, "{b:02x}");
        }
        hex
    }
}

/// In-memory & verifiable hash-chained audit ledger.
#[derive(Debug, Default, Clone)]
pub struct AuditLedger {
    entries: Vec<AuditEntry>,
}

impl AuditLedger {
    /// Create an empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a new entry linked to the previous entry's hash.
    pub fn append(
        &mut self,
        ts_unix: u64,
        profile: impl Into<String>,
        action: impl Into<String>,
    ) -> &AuditEntry {
        let seq = self.entries.len() as u64;
        let prev_hash = self
            .entries
            .last()
            .map_or_else(|| GENESIS_PREV_HASH.to_string(), |e| e.entry_hash.clone());
        let profile_s = profile.into();
        let action_s = action.into();
        let entry_hash = AuditEntry::compute_hash(seq, ts_unix, &profile_s, &action_s, &prev_hash);
        self.entries.push(AuditEntry {
            seq,
            ts_unix,
            profile: profile_s,
            action: action_s,
            prev_hash,
            entry_hash,
        });
        &self.entries[self.entries.len() - 1]
    }

    /// Return all entries.
    #[must_use]
    pub fn entries(&self) -> &[AuditEntry] {
        &self.entries
    }

    /// Return a mutable slice for tamper-detection tests.
    #[must_use]
    pub fn entries_mut(&mut self) -> &mut [AuditEntry] {
        &mut self.entries
    }

    /// Verify every `seq`, `prev_hash`, and `entry_hash` link in the chain.
    pub fn verify_chain(&self) -> Result<(), DaemonError> {
        let mut expected_prev = GENESIS_PREV_HASH;
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.seq != idx as u64 {
                return Err(DaemonError::AuditTampered(format!(
                    "seq mismatch at index {idx}: got {}",
                    entry.seq
                )));
            }
            if entry.prev_hash != expected_prev {
                return Err(DaemonError::AuditTampered(format!(
                    "prev_hash broken at seq {}",
                    entry.seq
                )));
            }
            let recomputed = AuditEntry::compute_hash(
                entry.seq,
                entry.ts_unix,
                &entry.profile,
                &entry.action,
                &entry.prev_hash,
            );
            if entry.entry_hash != recomputed {
                return Err(DaemonError::AuditTampered(format!(
                    "entry_hash mismatch at seq {}",
                    entry.seq
                )));
            }
            expected_prev = &entry.entry_hash;
        }
        Ok(())
    }
}
