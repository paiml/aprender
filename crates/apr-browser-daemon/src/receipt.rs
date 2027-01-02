//! Ed25519 signed `PUBLISH FREE` receipts, durable `fsync` nonce replay defense
//! (`E_RECEIPT_REPLAY`), and streaming-hash upload staging (zero TOCTOU).

use crate::DaemonError;
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Maximum permitted `PUBLISH FREE` receipt lifetime (`<= 1 hour`).
pub const MAX_RECEIPT_TTL_SECS: u64 = 3600;

/// Canonical `PUBLISH FREE` receipt payload (strictly narrower than HITL: `publish` only).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalPublishReceipt {
    /// Receipt schema version (must be `1`).
    pub v: u32,
    /// Compiled-in issuer public key identifier (never embedded key / `alg:none`).
    pub issuer_key_id: String,
    /// Target profile (must be `"coursera"`).
    pub profile: String,
    /// Action (must be `"publish"`).
    pub action: String,
    /// Target Coursera course ID.
    pub course_id: String,
    /// Target lesson ID.
    pub lesson_id: String,
    /// Single target item ID.
    pub item_id: String,
    /// Lowercase 64-hex SHA256 of the film/SRT bytes to upload.
    pub content_sha256: String,
    /// Lowercase 64-hex SHA256 envelope digest binding the action.
    pub envelope_digest: String,
    /// Issued-at UNIX timestamp (seconds).
    pub iat: u64,
    /// Expiration UNIX timestamp (seconds, MUST satisfy `exp <= iat + 3600`).
    pub exp: u64,
    /// 128-bit lowercase hex single-use nonce (32 hex chars).
    pub nonce128: String,
}

impl CanonicalPublishReceipt {
    /// Deterministic length-prefixed canonical byte serialization
    /// (delimiter-injection immune; any field or whitespace mutation breaks sig).
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"apr-browser-daemon:publish-receipt:v1\0");
        out.extend_from_slice(&self.v.to_le_bytes());
        for field in [
            self.issuer_key_id.as_str(),
            self.profile.as_str(),
            self.action.as_str(),
            self.course_id.as_str(),
            self.lesson_id.as_str(),
            self.item_id.as_str(),
            self.content_sha256.as_str(),
            self.envelope_digest.as_str(),
        ] {
            out.extend_from_slice(&(field.len() as u64).to_le_bytes());
            out.extend_from_slice(field.as_bytes());
        }
        out.extend_from_slice(&self.iat.to_le_bytes());
        out.extend_from_slice(&self.exp.to_le_bytes());
        out.extend_from_slice(&(self.nonce128.len() as u64).to_le_bytes());
        out.extend_from_slice(self.nonce128.as_bytes());
        out
    }
}

/// Durable `fsync`'d `used_nonces` table rejecting replay (`E_RECEIPT_REPLAY`).
#[derive(Debug)]
pub struct NonceReplayStore {
    path: PathBuf,
    used: BTreeSet<String>,
}

impl NonceReplayStore {
    /// Open or create a durable newline-delimited nonce replay store.
    pub fn open(path: PathBuf) -> Result<Self, DaemonError> {
        let mut used = BTreeSet::new();
        if path.exists() {
            let content = fs::read_to_string(&path)
                .map_err(|e| DaemonError::Io(format!("read used_nonces: {e}")))?;
            for line in content.lines() {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    used.insert(trimmed.to_string());
                }
            }
        }
        Ok(Self { path, used })
    }

    /// Atomically check and durably record `nonce`, calling `sync_all()` before returning.
    pub fn consume_once(&mut self, nonce: &str) -> Result<(), DaemonError> {
        if self.used.contains(nonce) {
            return Err(DaemonError::ReceiptReplay {
                nonce: nonce.to_string(),
            });
        }
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| DaemonError::Io(format!("mkdir used_nonces parent: {e}")))?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| DaemonError::Io(format!("open used_nonces: {e}")))?;
        writeln!(file, "{nonce}")
            .map_err(|e| DaemonError::Io(format!("write used_nonces: {e}")))?;
        file.sync_all()
            .map_err(|e| DaemonError::Io(format!("fsync used_nonces: {e}")))?;
        self.used.insert(nonce.to_string());
        Ok(())
    }
}

/// Ed25519 `PUBLISH FREE` receipt verifier with static allowlisted issuer keys.
#[derive(Debug, Default)]
pub struct PublishReceiptVerifier {
    trusted_keys: BTreeMap<String, VerifyingKey>,
}

impl PublishReceiptVerifier {
    /// Create a verifier with an empty trusted-key table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a compiled-in / operator-pinned Ed25519 verifying key under `issuer_key_id`.
    pub fn add_trusted_issuer(&mut self, issuer_key_id: impl Into<String>, key: VerifyingKey) {
        self.trusted_keys.insert(issuer_key_id.into(), key);
    }

    /// Verify receipt schema, scope, TTL, Ed25519 signature, and consume `nonce128` once.
    pub fn verify_and_consume(
        &self,
        receipt: &CanonicalPublishReceipt,
        signature_bytes: &[u8; 64],
        expected_item_id: &str,
        now_unix_secs: u64,
        nonces: &mut NonceReplayStore,
    ) -> Result<(), DaemonError> {
        validate_receipt_fields(receipt, expected_item_id, now_unix_secs)?;
        let key = self
            .trusted_keys
            .get(&receipt.issuer_key_id)
            .ok_or_else(|| {
                DaemonError::ReceiptInvalid(format!(
                    "untrusted issuer_key_id '{}'",
                    receipt.issuer_key_id
                ))
            })?;
        let sig = Signature::from_bytes(signature_bytes);
        let payload = receipt.canonical_bytes();
        key.verify(&payload, &sig).map_err(|_| {
            DaemonError::ReceiptInvalid("Ed25519 signature verification failed".to_string())
        })?;
        nonces.consume_once(&receipt.nonce128)
    }
}

fn validate_receipt_fields(
    receipt: &CanonicalPublishReceipt,
    expected_item_id: &str,
    now_unix_secs: u64,
) -> Result<(), DaemonError> {
    if receipt.v != 1 {
        return Err(DaemonError::ReceiptInvalid(format!(
            "unsupported receipt version {}",
            receipt.v
        )));
    }
    if receipt.profile != "coursera" || receipt.action != "publish" {
        return Err(DaemonError::ReceiptInvalid(format!(
            "receipt scope must be profile=coursera action=publish (got {}/{})",
            receipt.profile, receipt.action
        )));
    }
    if receipt.item_id != expected_item_id {
        return Err(DaemonError::ReceiptInvalid(format!(
            "receipt item_id '{}' does not match target '{expected_item_id}'",
            receipt.item_id
        )));
    }
    if receipt.exp < receipt.iat || receipt.exp - receipt.iat > MAX_RECEIPT_TTL_SECS {
        return Err(DaemonError::ReceiptInvalid(
            "receipt TTL must satisfy iat <= exp <= iat + 3600".to_string(),
        ));
    }
    if now_unix_secs > receipt.exp {
        return Err(DaemonError::ReceiptInvalid(format!(
            "receipt expired at {} (now={now_unix_secs})",
            receipt.exp
        )));
    }
    if !is_lower_hex(&receipt.content_sha256, 64)
        || !is_lower_hex(&receipt.envelope_digest, 64)
        || !is_lower_hex(&receipt.nonce128, 32)
    {
        return Err(DaemonError::ReceiptInvalid(
            "malformed hex digest or nonce128".to_string(),
        ));
    }
    Ok(())
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Stream `src_path` into a freshly created sealed staging file inside `staging_dir` while
/// hashing bytes on the fly, verifying SHA256 against `expected_sha256` (zero upload TOCTOU).
pub fn stage_and_verify_upload(
    src_path: &Path,
    staging_dir: &Path,
    expected_sha256: &str,
) -> Result<PathBuf, DaemonError> {
    fs::create_dir_all(staging_dir)
        .map_err(|e| DaemonError::Io(format!("mkdir staging_dir: {e}")))?;
    let mut src =
        File::open(src_path).map_err(|e| DaemonError::Io(format!("open upload src: {e}")))?;
    let staged_name = format!(
        "staged-{}.bin",
        crate::session::DaemonSessionId::generate().0
    );
    let staged_path = staging_dir.join(staged_name);
    let mut dst = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&staged_path)
        .map_err(|e| DaemonError::Io(format!("create staged upload: {e}")))?;

    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = src
            .read(&mut buf)
            .map_err(|e| DaemonError::Io(format!("read upload src: {e}")))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        dst.write_all(&buf[..n])
            .map_err(|e| DaemonError::Io(format!("write staged upload: {e}")))?;
    }
    dst.sync_all()
        .map_err(|e| DaemonError::Io(format!("fsync staged upload: {e}")))?;

    let actual_bytes = hasher.finalize();
    let mut actual_hex = String::with_capacity(64);
    for b in actual_bytes {
        let _ = write!(actual_hex, "{b:02x}");
    }
    if actual_hex != expected_sha256 {
        let _ = fs::remove_file(&staged_path);
        return Err(DaemonError::UploadHashMismatch {
            expected: expected_sha256.to_string(),
            actual: actual_hex,
        });
    }
    Ok(staged_path)
}
