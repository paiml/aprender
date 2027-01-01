#![forbid(unsafe_code)]
//! Sovereign per-profile browser daemon (`APR-BROWSER-001` Track A PR-2/3).

pub mod audit;
pub mod hitl;
pub mod profile;
pub mod receipt;
pub mod session;

use thiserror::Error;

/// Top-level daemon security and lifecycle errors.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DaemonError {
    /// Unknown or disallowed profile identifier.
    #[error("E_INVALID_PROFILE: {0}")]
    InvalidProfile(String),
    /// Profile already has an active Chrome process or lock conflict.
    #[error("E_PROFILE_BUSY: {0}")]
    ProfileBusy(String),
    /// Session attempted cross-profile target access or wrong peer credential.
    #[error("E_CROSS_PROFILE_DENIED: {0}")]
    CrossProfileDenied(String),
    /// HITL requester attempted to approve their own action.
    #[error("E_SELF_APPROVAL_DENIED: approver uid {uid} equals requester uid")]
    SelfApprovalDenied {
        /// Matching requester/approver UID.
        uid: u32,
    },
    /// HITL approval digest mismatch or expiration.
    #[error("E_HITL_INVALID: {0}")]
    HitlInvalid(String),
    /// Ed25519 `PUBLISH FREE` receipt already used (`used_nonces` hit).
    #[error("E_RECEIPT_REPLAY: nonce '{nonce}' already consumed")]
    ReceiptReplay {
        /// Replayed 128-bit hex nonce.
        nonce: String,
    },
    /// Ed25519 `PUBLISH FREE` receipt failed signature, issuer, scope, or expiry verification.
    #[error("E_RECEIPT_INVALID: {0}")]
    ReceiptInvalid(String),
    /// Upload file SHA256 did not match receipt `content_sha256` (TOCTOU defense).
    #[error("E_UPLOAD_HASH_MISMATCH: expected {expected}, got {actual}")]
    UploadHashMismatch {
        /// Expected hex SHA256 from signed receipt.
        expected: String,
        /// Actual SHA256 hashed while streaming into sealed staging file.
        actual: String,
    },
    /// Audit ledger chain integrity failure.
    #[error("E_AUDIT_TAMPERED: {0}")]
    AuditTampered(String),
    /// Filesystem or persistence error.
    #[error("E_IO: {0}")]
    Io(String),
}

pub use audit::{AuditEntry, AuditLedger};
pub use hitl::{ActionEnvelope, HitlApproval, HitlGate};
pub use profile::{BrowserProcState, ProfileId, ProfileRegistry, SingletonLockStatus};
pub use receipt::{
    stage_and_verify_upload, CanonicalPublishReceipt, NonceReplayStore, PublishReceiptVerifier,
    MAX_RECEIPT_TTL_SECS,
};
pub use session::{DaemonSession, DaemonSessionId, PeerCred, SessionTable};
