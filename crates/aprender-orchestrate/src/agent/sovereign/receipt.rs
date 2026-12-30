//! L22 prompt-consumption accounting and `model_sha256` pinning (`PV-CODE-002`).
//!
//! Mirrors `AprenderLean.Core.AprCode.PV002` (`drop_triggers_not_consumed`,
//! `ok_implies_integrity`).

use super::EnvelopeError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Per-turn prompt accounting and served model identity (`PV-CODE-002`, `#5190`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptReceipt {
    pub input_bytes_sent: u64,
    pub input_bytes_consumed: u64,
    /// Lowercase hex SHA-256 digest of the prompt bytes (64 hex chars).
    pub prompt_sha256: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    /// Lowercase hex SHA-256 digest of the model weights that actually served the turn.
    pub actual_model_sha256: String,
}

/// Pure verdict mirroring `AprenderLean.Core.AprCode.PV002.TurnVerdict`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnReceiptVerdict {
    Ok,
    InputNotConsumed,
    MissingPromptHash,
    ModelRerouteDetected,
}

/// Compute lowercase hexadecimal SHA-256 digest for prompt or artifact bytes.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Return `true` iff `value` is a canonical 64-character lowercase ASCII hex SHA-256 digest.
#[must_use]
pub fn is_valid_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Classify a [`PromptReceipt`] against an expected pinned lowercase `model_sha256`.
#[must_use]
pub fn classify_turn_receipt(
    receipt: &PromptReceipt,
    expected_model_sha256: &str,
) -> TurnReceiptVerdict {
    if receipt.input_bytes_consumed != receipt.input_bytes_sent {
        return TurnReceiptVerdict::InputNotConsumed;
    }
    if !is_valid_sha256_hex(&receipt.prompt_sha256) {
        return TurnReceiptVerdict::MissingPromptHash;
    }
    if !is_valid_sha256_hex(expected_model_sha256)
        || !is_valid_sha256_hex(&receipt.actual_model_sha256)
        || receipt.actual_model_sha256 != expected_model_sha256
    {
        return TurnReceiptVerdict::ModelRerouteDetected;
    }
    TurnReceiptVerdict::Ok
}

/// Validate a [`PromptReceipt`] against `expected_model_sha256`, failing loudly on any violation.
pub fn validate_turn_receipt(
    receipt: &PromptReceipt,
    expected_model_sha256: &str,
) -> Result<(), EnvelopeError> {
    match classify_turn_receipt(receipt, expected_model_sha256) {
        TurnReceiptVerdict::Ok => Ok(()),
        TurnReceiptVerdict::InputNotConsumed => Err(EnvelopeError::input_not_consumed(format!(
            "prompt bytes mismatch: sent {}, consumed {}",
            receipt.input_bytes_sent, receipt.input_bytes_consumed
        ))),
        TurnReceiptVerdict::MissingPromptHash => Err(EnvelopeError::missing_prompt_hash(
            "prompt_sha256 is missing or not a valid 64-character lowercase hex SHA-256 digest",
        )),
        TurnReceiptVerdict::ModelRerouteDetected => Err(EnvelopeError::model_reroute(format!(
            "model_sha256 mismatch or invalid digest: expected '{expected_model_sha256}', got '{}'",
            receipt.actual_model_sha256
        ))),
    }
}
