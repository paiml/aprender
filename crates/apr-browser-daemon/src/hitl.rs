//! Non-self HITL approval gate bound to canonical SHA256 action envelopes.

use crate::DaemonError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;

/// Canonical action envelope hashed for HITL approval binding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionEnvelope {
    /// Tool or command name (e.g., `"browser_click"`, `"browser_upload"`).
    pub tool: String,
    /// Target element reference or selector.
    pub target_ref: String,
    /// Canonical target origin (`https://www.coursera.org`).
    pub origin: String,
    /// Lowercase 64-hex SHA256 digest of the action payload.
    pub payload_digest: String,
    /// Active `nav_epoch` at request time.
    pub epoch: u64,
    /// Approval expiration UNIX timestamp (seconds).
    pub expiry: u64,
}

impl ActionEnvelope {
    /// Compute canonical deterministic SHA256 hex digest of this action envelope
    /// using unambiguous length-prefixed framing (delimiter-injection immune).
    #[must_use]
    pub fn digest_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"apr-browser-daemon:action-envelope:v1");
        for field in [
            self.tool.as_str(),
            self.target_ref.as_str(),
            self.origin.as_str(),
            self.payload_digest.as_str(),
        ] {
            hasher.update((field.len() as u64).to_le_bytes());
            hasher.update(field.as_bytes());
        }
        hasher.update(self.epoch.to_le_bytes());
        hasher.update(self.expiry.to_le_bytes());
        let bytes = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in bytes {
            let _ = write!(hex, "{b:02x}");
        }
        hex
    }
}

/// Out-of-band HITL approval record produced by an independent approver UID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HitlApproval {
    /// UID of the requesting agent/process.
    pub requester_uid: u32,
    /// UID of the independent approver (MUST differ from `requester_uid`).
    pub approver_uid: u32,
    /// SHA256 hex digest of the exact approved `ActionEnvelope`.
    pub envelope_digest: String,
}

/// Non-self HITL approval verifier.
#[derive(Debug, Default, Clone, Copy)]
pub struct HitlGate;

impl HitlGate {
    /// Verify that `approval` was issued by a distinct UID, matches `envelope`, and is unexpired.
    pub fn verify(
        envelope: &ActionEnvelope,
        approval: &HitlApproval,
        now_unix_secs: u64,
    ) -> Result<(), DaemonError> {
        if approval.approver_uid == approval.requester_uid {
            return Err(DaemonError::SelfApprovalDenied {
                uid: approval.requester_uid,
            });
        }
        if now_unix_secs > envelope.expiry {
            return Err(DaemonError::HitlInvalid(format!(
                "approval expired at {} (now={now_unix_secs})",
                envelope.expiry
            )));
        }
        let expected = envelope.digest_sha256();
        if approval.envelope_digest != expected {
            return Err(DaemonError::HitlInvalid(format!(
                "envelope digest mismatch: expected {expected}, got {}",
                approval.envelope_digest
            )));
        }
        Ok(())
    }
}
