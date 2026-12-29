//! Sovereign coding agent primitives (`APR-CODE-SOVEREIGN-001`, Wave 1).
//!
//! Pure-Rust enforcement of provable contracts `PV-CODE-001` through `PV-CODE-005`:
//! - [`airgap`]: zero-telemetry egress policy and `unshare -r -n` isolation probe (`PV-CODE-001`)
//! - [`receipt`]: L22 prompt byte conservation and `model_sha256` pinning (`PV-CODE-002`)
//! - [`sandbox`]: workspace confinement, read-only eval/contract digests, and verified pass gate
//!   (`PV-CODE-004`, `PV-CODE-005`)

pub mod airgap;
pub mod receipt;
pub mod sandbox;

#[cfg(test)]
mod sovereign_tests;

use serde::{Deserialize, Serialize};
use std::fmt;

/// Exit code when `input_bytes_consumed != input_bytes_sent` or `prompt_sha256` is missing (`PV-CODE-002`).
pub const EXIT_INPUT_NOT_CONSUMED: i32 = 22;

/// Exit code when `actual_model_sha256 != expected_model_sha256` (`PV-CODE-002`).
pub const EXIT_MODEL_REROUTE: i32 = 23;

/// Exit code when local air-gap isolation blocks external egress or telemetry (`PV-CODE-001`).
pub const EXIT_AIRGAP_BLOCKED: i32 = 24;

/// Exit code when a tool attempts to escape the writable workspace or mutate read-only eval/contract files (`PV-CODE-004`).
pub const EXIT_SANDBOX_VIOLATION: i32 = 25;

/// Explicit compute lane for local sovereign inference (`PV-CODE-003`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceLane {
    /// Automatically choose the fastest available local accelerator with CPU fallback.
    Auto,
    /// Force CUDA execution.
    Cuda,
    /// Force WebGPU/wgpu execution.
    Wgpu,
    /// Force CPU-only execution for clean-room runners without GPUs.
    CpuOnly,
}

/// Machine-readable error payload emitted when a sovereign invariant halts a turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvelopeError {
    /// Stable snake_case error kind (e.g., `"input_not_consumed"`, `"model_reroute_detected"`).
    pub kind: String,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Process exit code associated with this violation (`22`–`25`).
    pub exit_code: i32,
}

impl EnvelopeError {
    /// Construct an `EnvelopeError` with explicit kind, message, and exit code.
    #[must_use]
    pub fn new(kind: impl Into<String>, message: impl Into<String>, exit_code: i32) -> Self {
        Self { kind: kind.into(), message: message.into(), exit_code }
    }

    /// Construct a `PV-CODE-002` byte-conservation error (`exit_code = 22`).
    #[must_use]
    pub fn input_not_consumed(message: impl Into<String>) -> Self {
        Self::new("input_not_consumed", message, EXIT_INPUT_NOT_CONSUMED)
    }

    /// Construct a `PV-CODE-002` missing prompt hash error (`exit_code = 22`).
    #[must_use]
    pub fn missing_prompt_hash(message: impl Into<String>) -> Self {
        Self::new("missing_prompt_hash", message, EXIT_INPUT_NOT_CONSUMED)
    }

    /// Construct a `PV-CODE-002` model-hash mismatch error (`exit_code = 23`).
    #[must_use]
    pub fn model_reroute(message: impl Into<String>) -> Self {
        Self::new("model_reroute_detected", message, EXIT_MODEL_REROUTE)
    }

    /// Construct a `PV-CODE-001` air-gap or telemetry violation error (`exit_code = 24`).
    #[must_use]
    pub fn airgap_blocked(message: impl Into<String>) -> Self {
        Self::new("airgap_blocked", message, EXIT_AIRGAP_BLOCKED)
    }

    /// Construct a `PV-CODE-004` sandbox boundary violation error (`exit_code = 25`).
    #[must_use]
    pub fn sandbox_violation(message: impl Into<String>) -> Self {
        Self::new("sandbox_violation", message, EXIT_SANDBOX_VIOLATION)
    }
}

impl fmt::Display for EnvelopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (exit {}): {}", self.kind, self.exit_code, self.message)
    }
}

impl std::error::Error for EnvelopeError {}

pub use airgap::{
    allow_egress, classify_endpoint_url, unshare_net_airgap_probe, AirGapProbeOutcome,
    EgressAttempt, EndpointKind, NetworkPolicy,
};
pub use receipt::{
    classify_turn_receipt, sha256_hex, validate_turn_receipt, PromptReceipt, TurnReceiptVerdict,
};
pub use sandbox::{
    allow_write, classify_path, enforce_write_allowed, hash_directory_digest, is_verified_pass,
    PathZone, SandboxPolicy, TaskOutcome, ToolExecutionReceipt,
};
