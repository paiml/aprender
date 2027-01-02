//! Sovereign Hugging Face Publishing & Provenance Standard (APR-PUBLISH-001).
//!
//! Always-compiled pure-Rust Track 0 core enforcing `PV-PUB-001` through `PV-PUB-006`
//! without requiring the optional `hf-hub-integration` network feature.

pub mod card;
pub mod hardening;
pub mod lineage;
pub mod manifest;
pub mod receipt_gate;
pub mod validators;

use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

pub use card::{verify_card_matches, ModelCardRenderer};
pub use hardening::{
    is_allowed_spdx_id, is_valid_git_commit_sha, scan_bundle_hygiene, validate_dual_format_parity,
    validate_dual_format_parity_in_dir, validate_spdx_provenance, verify_download_back,
    verify_download_back_in_dir, DownloadBackArtifact, DownloadBackReceipt,
    DualFormatParityReceipt, PublishTargetBranch, SpdxProvenance, TrainingShardLicense,
    ALLOWED_SPDX_IDS, MAX_DUAL_FORMAT_LOGIT_DIFF_CAP, MIN_DUAL_FORMAT_TOP1_FLOOR,
};
pub use lineage::{
    enforce_network_policy, lineage_consistent, verify_lineage_pin, HubReleasePin,
    LeaderboardSubmissionPacker, PublishLedgerRecord,
};
pub use manifest::{
    is_valid_hex_digest, ArtifactEntry, ArtifactFormat, Blake3Hex, HubRepoKind, LicensePolicy,
    PublishManifest, ReceiptBundle, Sha256Hex, VerifiedMetric, PUBLISH_MANIFEST_SCHEMA,
};
pub use receipt_gate::{
    check_from_manifest, check_no_python_loaders, eval_publish_gate, validate_manifest,
    validate_pv_pub_001, validate_pv_pub_003, validate_pv_pub_005_license,
    verify_metric_receipts_in_dir, PublishCheck, PublishVerdict,
};
pub use validators::{
    has_no_control_chars, is_safe_rel_path, is_valid_hf_repo_id, is_valid_pipeline_tag,
    is_valid_release_tag,
};

/// Jidoka halt errors returned by sovereign publish gates (`PV-PUB-001`..`006`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PublishError {
    /// One or more provable-contract (`pv`) gates failed (`PV-PUB-001`).
    FailedPvContracts(Vec<String>),
    /// One or more ground-truth evaluation fixtures were skipped (`PV-PUB-001`).
    SkippedGroundTruthTests(u64),
    /// Lean 4 zero-`sorry` verification receipt is missing or false (`PV-PUB-001`).
    Lean4ZeroSorryUnverified,
    /// One or more silence hallucinations were detected (`PV-PUB-001` / `PV-WAPR-005`).
    SilenceHallucinationsDetected(u64),
    /// Metric lacks a valid lowercase 64-hex BLAKE3 digest or is non-finite (`PV-PUB-002`).
    UnverifiedMetric(String),
    /// Model repository is missing a canonical `.apr` artifact (`PV-PUB-001`).
    MissingCanonicalAprArtifact,
    /// Quantized artifact was not calibrated from BF16/FP32 master weights (`PV-PUB-003`).
    DoubleQuantizationForbidden(PathBuf),
    /// Repository license violates Apache-2.0 policy (`PV-PUB-005`).
    NonApacheLicenseRejected,
    /// Release bundle contains a forbidden Python loader script (`PV-PUB-005`).
    PythonLoaderScriptForbidden(PathBuf),
    /// Manifest schema version is unrecognized or unsupported.
    InvalidSchema(String),
    /// Manifest field, identifier, path, digest, or bundle hygiene check failed.
    InvalidManifest(String),
    /// Existing `README.md` diverges from the receipt-rendered Model Card (`PV-PUB-002`).
    CardDriftDetected,
    /// Uploaded artifact hash, receipt hash, or tag immutability failed (`PV-PUB-004`).
    LineageMismatch(String),
    /// Network publishing was attempted without explicit `--allow-network` (`PV-PUB-006`).
    NetworkDisallowed,
    /// Dual-format (`.apr` + `.gguf`) parity receipt missing or out of bounds (`PV-PUB-003`).
    DualFormatParityFailed(String),
    /// Base-model or training-shard SPDX license policy rejected (`PV-PUB-005`).
    SpdxPolicyRejected(String),
    /// Secret token, private key, or local path leak detected in release bundle (`PV-PUB-005`).
    HygieneViolation(Vec<String>),
    /// Transport, serialization, or filesystem error during publishing (`PV-PUB-006`).
    HubTransport(String),
}

impl fmt::Display for PublishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FailedPvContracts(contracts) => {
                write!(
                    f,
                    "PV-PUB-001 halt: failed pv contracts: {}",
                    contracts.join(", ")
                )
            }
            Self::SkippedGroundTruthTests(n) => {
                write!(f, "PV-PUB-001 halt: {n} ground-truth test(s) skipped")
            }
            Self::Lean4ZeroSorryUnverified => {
                write!(
                    f,
                    "PV-PUB-001 halt: Lean 4 zero-sorry verification is false"
                )
            }
            Self::SilenceHallucinationsDetected(n) => {
                write!(f, "PV-PUB-001 halt: {n} silence hallucination(s) detected")
            }
            Self::UnverifiedMetric(name) => {
                write!(f, "PV-PUB-002 halt: unverified or unhashed metric '{name}'")
            }
            Self::MissingCanonicalAprArtifact => {
                write!(
                    f,
                    "PV-PUB-001 halt: model repo missing canonical .apr artifact"
                )
            }
            Self::DoubleQuantizationForbidden(path) => write!(
                f,
                "PV-PUB-003 halt: double quantization forbidden for {}",
                path.display()
            ),
            Self::NonApacheLicenseRejected => {
                write!(f, "PV-PUB-005 halt: only Apache-2.0 license is permitted")
            }
            Self::PythonLoaderScriptForbidden(path) => write!(
                f,
                "PV-PUB-005 halt: Python loader script forbidden in bundle: {}",
                path.display()
            ),
            Self::InvalidSchema(schema) => {
                write!(f, "invalid publish manifest schema '{schema}'")
            }
            Self::InvalidManifest(msg) => write!(f, "invalid publish manifest: {msg}"),
            Self::CardDriftDetected => {
                write!(
                    f,
                    "PV-PUB-002 halt: README.md drifted from receipt-generated card"
                )
            }
            Self::LineageMismatch(msg) => write!(f, "PV-PUB-004 halt: {msg}"),
            Self::NetworkDisallowed => {
                write!(
                    f,
                    "PV-PUB-006 halt: network upload requires --allow-network"
                )
            }
            Self::DualFormatParityFailed(msg) => {
                write!(f, "PV-PUB-003 halt: dual-format parity failed: {msg}")
            }
            Self::SpdxPolicyRejected(msg) => {
                write!(f, "PV-PUB-005 halt: SPDX license policy rejected: {msg}")
            }
            Self::HygieneViolation(findings) => {
                write!(
                    f,
                    "PV-PUB-005 halt: bundle hygiene violation(s): {}",
                    findings.join(", ")
                )
            }
            Self::HubTransport(msg) => write!(f, "hub transport error: {msg}"),
        }
    }
}

impl std::error::Error for PublishError {}

#[cfg(test)]
mod sovereign_tests;
