//! Gate 0 hardening for sovereign Hugging Face publishing (`APR-PUBLISH-001`).
//!
//! Enforces deterministic dual-format (`.apr` + `.gguf`) parity, machine-readable
//! SPDX license provenance for base models and training shards, pure-Rust bundle
//! secret/path hygiene scanning, and download-back SHA-256/LFS verification.

use super::manifest::{
    is_valid_hex_digest, ArtifactFormat, Blake3Hex, HubRepoKind, PublishManifest, Sha256Hex,
};
use super::validators::{has_no_control_chars, is_safe_rel_path};
use super::PublishError;
use crate::format::v2::{AprV2Header, HEADER_SIZE_V2};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::{self, Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};

/// Maximum allowed logit absolute difference for dual-format parity.
pub const MAX_DUAL_FORMAT_LOGIT_DIFF_CAP: f64 = 0.25;

/// Minimum allowed top-1 token agreement for dual-format parity.
pub const MIN_DUAL_FORMAT_TOP1_FLOOR: f64 = 0.90;

/// Streaming chunk size for hygiene scanning (64 KiB).
const HYGIENE_CHUNK_BYTES: usize = 64 * 1024;

/// Overlap carried across adjacent hygiene chunks so boundary-straddling secrets are caught.
const HYGIENE_OVERLAP_BYTES: usize = 512;

/// Fail-closed hard cap for streaming text/config hygiene scans (128 MiB).
const MAX_TEXT_HYGIENE_BYTES: u64 = 128 * 1024 * 1024;

/// Fail-closed hard cap for binary metadata header hygiene scans (64 MiB).
const MAX_HEADER_HYGIENE_BYTES: u64 = 64 * 1024 * 1024;

/// Fail-closed hard cap for `LICENSE`/`NOTICE` text files (16 MiB).
const MAX_LICENSE_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Machine-readable permissive SPDX allowlist for sovereign model provenance.
pub const ALLOWED_SPDX_IDS: &[&str] = &[
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC-BY-4.0",
    "CC0-1.0",
    "ISC",
    "Unlicense",
];

/// Return `true` iff `spdx_id` is on the permissive sovereign SPDX allowlist.
#[must_use]
pub fn is_allowed_spdx_id(spdx_id: &str) -> bool {
    ALLOWED_SPDX_IDS.contains(&spdx_id)
}

/// Deterministic dual-format (`.apr` + `.gguf`) parity receipt bound to one checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DualFormatParityReceipt {
    /// Lowercase 64-hex SHA-256 of the single canonical master checkpoint.
    pub checkpoint_sha256: Sha256Hex,
    /// Immutable converter crate/tool version string.
    pub converter_version: String,
    /// Lowercase 64-hex SHA-256 of the canonical tokenizer file.
    pub tokenizer_sha256: Sha256Hex,
    /// Lowercase 64-hex SHA-256 of the canonical model config file.
    pub config_sha256: Sha256Hex,
    /// Relative path of the `.apr` artifact in `manifest.artifacts`.
    pub apr_rel_path: PathBuf,
    /// Relative path of the `.gguf` artifact in `manifest.artifacts`.
    pub gguf_rel_path: PathBuf,
    /// Measured maximum absolute logit difference across the parity probe set.
    pub max_logit_abs_diff: f64,
    /// Maximum allowed absolute logit difference (`0 < tol <= 0.25`).
    pub max_allowed_logit_diff: f64,
    /// Measured top-1 argmax agreement ratio in `[min_top1_agreement, 1.0]`.
    pub top1_agreement: f64,
    /// Minimum required top-1 agreement (`0.90 <= min <= 1.0`).
    pub min_top1_agreement: f64,
    /// Count of NaN or Inf logits observed in either format (must be `0`).
    pub nan_or_inf_count: u64,
    /// Lowercase 64-hex BLAKE3 digest of the `.apr` evaluation receipt.
    pub apr_eval_receipt_blake3: Blake3Hex,
    /// Lowercase 64-hex BLAKE3 digest of the `.gguf` evaluation receipt.
    pub gguf_eval_receipt_blake3: Blake3Hex,
}

/// License attestation for a single training data shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingShardLicense {
    /// Dataset or shard identifier (e.g., `paiml/ruchy-corpus@v1`).
    pub shard_id: String,
    /// Exact SPDX license identifier (must be in [`ALLOWED_SPDX_IDS`]).
    pub spdx_id: String,
    /// True iff upstream terms require preserving a `NOTICE` attribution file.
    pub attribution_required: bool,
}

/// Machine-readable SPDX provenance for base model and training shards.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpdxProvenance {
    /// SPDX identifier of `manifest.base_model` (required whenever `base_model` is `Some`).
    pub base_model_spdx: Option<String>,
    /// Per-shard SPDX attestations for all training data shards.
    pub training_shards: Vec<TrainingShardLicense>,
}

/// Target branch policy enforced by download-back verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PublishTargetBranch {
    /// Release-candidate branch (`rc`): must leave `main` and immutable tags unchanged.
    Rc,
    /// Stable `main` promotion: requires a signed promotion receipt and `YES ...` approval.
    Main {
        /// Lowercase 64-hex SHA-256 of the signed promotion receipt.
        promotion_receipt_sha256: Sha256Hex,
        /// Explicit operator approval quote matching `'YES <model> <version>'`.
        approval_quote: String,
    },
}

/// Single file verified after downloading back from the Hub revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DownloadBackArtifact {
    /// Relative path inside the release bundle.
    pub rel_path: PathBuf,
    /// Verified byte length downloaded back from the Hub.
    pub size_bytes: u64,
    /// Verified SHA-256 digest of the downloaded bytes.
    pub sha256: Sha256Hex,
    /// Verified Git-LFS / Xet OID reported by the Hub (must equal `sha256`).
    pub lfs_oid: Sha256Hex,
}

/// Post-upload download-back verification receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DownloadBackReceipt {
    /// 40-hex Hub Git commit SHA produced by the upload.
    pub hf_commit_sha: String,
    /// Target branch policy (`rc` or `main`).
    pub target_branch: PublishTargetBranch,
    /// 40-hex SHA of `main` immediately before the upload.
    pub main_sha_before: String,
    /// 40-hex SHA of `main` immediately after the upload.
    pub main_sha_after: String,
    /// True iff existing immutable tags were not modified or deleted.
    pub tags_unchanged: bool,
    /// Lowercase 64-hex SHA-256 binding the evaluation receipt to this revision.
    pub eval_receipt_sha256: Sha256Hex,
    /// Downloaded-back artifact hashes and LFS OIDs.
    pub artifacts: Vec<DownloadBackArtifact>,
}

impl DownloadBackReceipt {
    /// Deserialize a download-back receipt from JSON text (`PV-PUB-004`).
    pub fn from_json_str(raw: &str) -> Result<Self, PublishError> {
        serde_json::from_str(raw)
            .map_err(|e| PublishError::LineageMismatch(format!("invalid download-back JSON: {e}")))
    }
}

/// Validate a 40-character lowercase non-zero Git commit SHA.
#[must_use]
pub fn is_valid_git_commit_sha(sha: &str) -> bool {
    sha.len() == 40
        && sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && sha.bytes().any(|b| b != b'0')
}

fn validate_parity_hashes(p: &DualFormatParityReceipt) -> Result<(), PublishError> {
    let digests = [
        ("checkpoint_sha256", &p.checkpoint_sha256),
        ("tokenizer_sha256", &p.tokenizer_sha256),
        ("config_sha256", &p.config_sha256),
        ("apr_eval_receipt_blake3", &p.apr_eval_receipt_blake3),
        ("gguf_eval_receipt_blake3", &p.gguf_eval_receipt_blake3),
    ];
    for (name, val) in digests {
        if !is_valid_hex_digest(val) {
            return Err(PublishError::DualFormatParityFailed(format!(
                "invalid hex digest for {name}"
            )));
        }
    }
    if p.apr_eval_receipt_blake3 == p.gguf_eval_receipt_blake3 {
        return Err(PublishError::DualFormatParityFailed(
            "apr_eval_receipt_blake3 and gguf_eval_receipt_blake3 must be distinct receipts"
                .to_string(),
        ));
    }
    if p.converter_version.trim().is_empty() || !has_no_control_chars(&p.converter_version) {
        return Err(PublishError::DualFormatParityFailed(
            "invalid converter_version".to_string(),
        ));
    }
    Ok(())
}

fn validate_logit_diff(p: &DualFormatParityReceipt) -> Result<(), PublishError> {
    if !p.max_allowed_logit_diff.is_finite()
        || p.max_allowed_logit_diff <= 0.0
        || p.max_allowed_logit_diff > MAX_DUAL_FORMAT_LOGIT_DIFF_CAP
    {
        return Err(PublishError::DualFormatParityFailed(format!(
            "max_allowed_logit_diff {} out of (0, {MAX_DUAL_FORMAT_LOGIT_DIFF_CAP}]",
            p.max_allowed_logit_diff
        )));
    }
    if !p.max_logit_abs_diff.is_finite()
        || p.max_logit_abs_diff < 0.0
        || p.max_logit_abs_diff > p.max_allowed_logit_diff
    {
        return Err(PublishError::DualFormatParityFailed(format!(
            "max_logit_abs_diff {} exceeds tolerance {}",
            p.max_logit_abs_diff, p.max_allowed_logit_diff
        )));
    }
    Ok(())
}

fn validate_top1_agreement(p: &DualFormatParityReceipt) -> Result<(), PublishError> {
    if !p.min_top1_agreement.is_finite()
        || p.min_top1_agreement < MIN_DUAL_FORMAT_TOP1_FLOOR
        || p.min_top1_agreement > 1.0
    {
        return Err(PublishError::DualFormatParityFailed(format!(
            "min_top1_agreement {} out of [{MIN_DUAL_FORMAT_TOP1_FLOOR}, 1.0]",
            p.min_top1_agreement
        )));
    }
    if !p.top1_agreement.is_finite()
        || p.top1_agreement < p.min_top1_agreement
        || p.top1_agreement > 1.0
    {
        return Err(PublishError::DualFormatParityFailed(format!(
            "top1_agreement {} below minimum {}",
            p.top1_agreement, p.min_top1_agreement
        )));
    }
    Ok(())
}

fn validate_parity_thresholds(p: &DualFormatParityReceipt) -> Result<(), PublishError> {
    if p.nan_or_inf_count > 0 {
        return Err(PublishError::DualFormatParityFailed(format!(
            "detected {} NaN/Inf logit(s)",
            p.nan_or_inf_count
        )));
    }
    validate_logit_diff(p)?;
    validate_top1_agreement(p)
}

/// Enforce deterministic dual-format (`.apr` + `.gguf`) parity on `manifest`.
pub fn validate_dual_format_parity(manifest: &PublishManifest) -> Result<(), PublishError> {
    let has_apr = manifest
        .artifacts
        .iter()
        .any(|a| a.format == ArtifactFormat::AprCanonical);
    let has_gguf = manifest
        .artifacts
        .iter()
        .any(|a| a.format == ArtifactFormat::GgufQuant);
    let dual_model = manifest.repo_kind == HubRepoKind::Model && has_apr && has_gguf;

    let Some(p) = &manifest.dual_format_parity else {
        if dual_model {
            return Err(PublishError::DualFormatParityFailed(
                "model shipping both .apr and .gguf requires dual_format_parity receipt"
                    .to_string(),
            ));
        }
        return Ok(());
    };

    validate_parity_hashes(p)?;
    if !is_safe_rel_path(&p.apr_rel_path)
        || !manifest
            .artifacts
            .iter()
            .any(|a| a.format == ArtifactFormat::AprCanonical && a.rel_path == p.apr_rel_path)
    {
        return Err(PublishError::DualFormatParityFailed(format!(
            "apr_rel_path '{}' not found among AprCanonical artifacts",
            p.apr_rel_path.display()
        )));
    }
    if !is_safe_rel_path(&p.gguf_rel_path)
        || !manifest
            .artifacts
            .iter()
            .any(|a| a.format == ArtifactFormat::GgufQuant && a.rel_path == p.gguf_rel_path)
    {
        return Err(PublishError::DualFormatParityFailed(format!(
            "gguf_rel_path '{}' not found among GgufQuant artifacts",
            p.gguf_rel_path.display()
        )));
    }
    validate_parity_thresholds(p)
}

fn verify_optional_parity_bundle_digest<F>(
    dir: &Path,
    filename: &str,
    expected_sha256: &str,
    hash_sha256: &F,
) -> Result<(), PublishError>
where
    F: Fn(&Path) -> Result<String, PublishError>,
{
    let path = dir.join(filename);
    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => {
            return Err(PublishError::DualFormatParityFailed(format!(
                "failed to inspect {filename}: {e}"
            )));
        }
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(PublishError::DualFormatParityFailed(format!(
            "{filename} must be a regular non-symlink file"
        )));
    }
    let actual = hash_sha256(&path)?;
    if actual != expected_sha256 {
        return Err(PublishError::DualFormatParityFailed(format!(
            "{filename} SHA-256 mismatch: parity receipt expects {expected_sha256}, bundle has {actual}"
        )));
    }
    Ok(())
}

/// Enforce dual-format parity and bind `tokenizer.json` / `config.json` SHA-256 digests when present in `dir`.
pub fn validate_dual_format_parity_in_dir<F>(
    dir: &Path,
    manifest: &PublishManifest,
    hash_sha256: F,
) -> Result<(), PublishError>
where
    F: Fn(&Path) -> Result<String, PublishError>,
{
    validate_dual_format_parity(manifest)?;
    let Some(p) = &manifest.dual_format_parity else {
        return Ok(());
    };
    verify_optional_parity_bundle_digest(dir, "tokenizer.json", &p.tokenizer_sha256, &hash_sha256)?;
    verify_optional_parity_bundle_digest(dir, "config.json", &p.config_sha256, &hash_sha256)?;
    Ok(())
}

fn require_non_empty_regular_file(dir: &Path, name: &str) -> Result<(), PublishError> {
    let path = dir.join(name);
    let meta = fs::symlink_metadata(&path).map_err(|_| {
        PublishError::SpdxPolicyRejected(format!("missing required {name} file in release bundle"))
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(PublishError::SpdxPolicyRejected(format!(
            "{name} must be a regular non-symlink file"
        )));
    }
    if meta.len() == 0 {
        return Err(PublishError::SpdxPolicyRejected(format!(
            "{name} must be non-empty"
        )));
    }
    if meta.len() > MAX_LICENSE_FILE_BYTES {
        return Err(PublishError::SpdxPolicyRejected(format!(
            "{name} exceeds maximum allowed size ({MAX_LICENSE_FILE_BYTES} bytes)"
        )));
    }
    let file = fs::File::open(&path)
        .map_err(|e| PublishError::SpdxPolicyRejected(format!("failed to open {name}: {e}")))?;
    let fmeta = file.metadata().map_err(|e| {
        PublishError::SpdxPolicyRejected(format!("failed to stat opened {name}: {e}"))
    })?;
    if !fmeta.file_type().is_file() {
        return Err(PublishError::SpdxPolicyRejected(format!(
            "{name} must be a regular non-symlink file"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if meta.dev() != fmeta.dev() || meta.ino() != fmeta.ino() {
            return Err(PublishError::SpdxPolicyRejected(format!(
                "{name} changed during inspection"
            )));
        }
    }
    let mut content = String::new();
    file.take(MAX_LICENSE_FILE_BYTES)
        .read_to_string(&mut content)
        .map_err(|e| {
            PublishError::SpdxPolicyRejected(format!("{name} must be valid UTF-8 text: {e}"))
        })?;
    if content.trim().is_empty() {
        return Err(PublishError::SpdxPolicyRejected(format!(
            "{name} must contain non-whitespace license/attribution text"
        )));
    }
    Ok(())
}

fn validate_training_shards(shards: &[TrainingShardLicense]) -> Result<bool, PublishError> {
    let mut needs_notice = false;
    for shard in shards {
        if shard.shard_id.trim().is_empty() || !has_no_control_chars(&shard.shard_id) {
            return Err(PublishError::SpdxPolicyRejected(
                "training shard has invalid shard_id".to_string(),
            ));
        }
        if !is_allowed_spdx_id(&shard.spdx_id) {
            return Err(PublishError::SpdxPolicyRejected(format!(
                "training shard '{}' SPDX '{}' is not on the permissive allowlist",
                shard.shard_id, shard.spdx_id
            )));
        }
        needs_notice |= shard.attribution_required;
    }
    Ok(needs_notice)
}

/// Validate machine-readable SPDX allowlist and `LICENSE`/`NOTICE` files in `dir`.
pub fn validate_spdx_provenance(
    dir: &Path,
    manifest: &PublishManifest,
) -> Result<(), PublishError> {
    let Some(spdx) = &manifest.spdx_provenance else {
        if manifest.base_model.is_some() {
            return Err(PublishError::SpdxPolicyRejected(
                "base_model requires spdx_provenance with base_model_spdx attestation".to_string(),
            ));
        }
        return Ok(());
    };
    if manifest.base_model.is_some() && spdx.base_model_spdx.is_none() {
        return Err(PublishError::SpdxPolicyRejected(
            "base_model requires base_model_spdx attestation".to_string(),
        ));
    }
    if let Some(base_spdx) = &spdx.base_model_spdx {
        if !is_allowed_spdx_id(base_spdx) {
            return Err(PublishError::SpdxPolicyRejected(format!(
                "base_model SPDX '{base_spdx}' is not on the permissive allowlist"
            )));
        }
    }
    let shards_need_notice = validate_training_shards(&spdx.training_shards)?;
    let needs_notice = manifest.base_model.is_some() || shards_need_notice;
    require_non_empty_regular_file(dir, "LICENSE")?;
    if needs_notice {
        require_non_empty_regular_file(dir, "NOTICE")?;
    }
    Ok(())
}

fn is_token_boundary(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || {
        let prev = bytes[idx - 1];
        !(prev.is_ascii_alphanumeric() || prev == b'_')
    }
}

fn has_prefixed_token(
    bytes: &[u8],
    prefix: &[u8],
    min_suffix: usize,
    allow_underscore: bool,
) -> bool {
    if bytes.len() < prefix.len() + min_suffix {
        return false;
    }
    for i in 0..=bytes.len() - prefix.len() - min_suffix {
        if &bytes[i..i + prefix.len()] == prefix && is_token_boundary(bytes, i) {
            let suffix = &bytes[i + prefix.len()..];
            let count = suffix
                .iter()
                .take_while(|&&b| b.is_ascii_alphanumeric() || (allow_underscore && b == b'_'))
                .count();
            if count >= min_suffix {
                return true;
            }
        }
    }
    false
}

fn has_aws_access_key(bytes: &[u8]) -> bool {
    const PREFIXES: &[&[u8]] = &[b"AKIA", b"ASIA"];
    if bytes.len() < 20 {
        return false;
    }
    for i in 0..=bytes.len() - 20 {
        let slice = &bytes[i..i + 4];
        if PREFIXES.contains(&slice) && is_token_boundary(bytes, i) {
            let body = &bytes[i + 4..i + 20];
            let after_ok = i + 20 == bytes.len() || !bytes[i + 20].is_ascii_alphanumeric();
            if after_ok
                && body
                    .iter()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            {
                return true;
            }
        }
    }
    false
}

fn has_private_key_pem(bytes: &[u8]) -> bool {
    let text = String::from_utf8_lossy(bytes);
    text.contains("-----BEGIN ") && text.contains("PRIVATE KEY-----")
}

fn matches_local_prefix_at(bytes: &[u8], idx: usize, prefix: &[u8]) -> bool {
    if &bytes[idx..idx + prefix.len()] != prefix {
        return false;
    }
    let before_ok = idx == 0
        || !(bytes[idx - 1].is_ascii_alphanumeric()
            || bytes[idx - 1] == b'.'
            || bytes[idx - 1] == b'_');
    let next = bytes[idx + prefix.len()];
    before_ok && (next.is_ascii_alphanumeric() || next == b'_' || next == b'-')
}

fn has_local_path_leak(bytes: &[u8]) -> bool {
    const PREFIXES: &[&[u8]] = &[
        b"/home/",
        b"/Users/",
        b"/mnt/",
        br"\/home\/",
        br"\/Users\/",
        br"\/mnt\/",
    ];
    PREFIXES.iter().any(|prefix| {
        bytes.len() > prefix.len()
            && (0..bytes.len() - prefix.len()).any(|i| matches_local_prefix_at(bytes, i, prefix))
    })
}

fn scan_bytes_for_rules(rel_label: &str, bytes: &[u8], findings: &mut BTreeSet<String>) {
    if has_prefixed_token(bytes, b"hf_", 20, false) {
        findings.insert(format!("{rel_label}: SECRET_HF_TOKEN"));
    }
    let gh_prefixes: &[&[u8]] = &[b"ghp_", b"gho_", b"ghs_", b"ghu_", b"ghr_", b"github_pat_"];
    if gh_prefixes
        .iter()
        .any(|p| has_prefixed_token(bytes, p, 16, true))
    {
        findings.insert(format!("{rel_label}: SECRET_GH_TOKEN"));
    }
    if has_aws_access_key(bytes) {
        findings.insert(format!("{rel_label}: SECRET_AWS_KEY"));
    }
    if has_private_key_pem(bytes) {
        findings.insert(format!("{rel_label}: SECRET_PRIVATE_KEY"));
    }
    if has_local_path_leak(bytes) {
        findings.insert(format!("{rel_label}: LEAK_LOCAL_PATH"));
    }
}

fn is_text_hygiene_target(path: &Path) -> bool {
    if path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == ".env" || n.starts_with(".env."))
    {
        return true;
    }
    match path.extension().and_then(|e| e.to_str()) {
        None => true,
        Some(ext) => matches!(
            ext.to_ascii_lowercase().as_str(),
            "json"
                | "jsonl"
                | "md"
                | "txt"
                | "yaml"
                | "yml"
                | "toml"
                | "csv"
                | "tsv"
                | "xml"
                | "html"
                | "css"
                | "js"
                | "cfg"
                | "ini"
                | "jinja"
                | "jinja2"
                | "pem"
                | "key"
                | "sh"
                | "log"
                | "env"
        ),
    }
}

fn scan_reader_streaming<R: io::Read>(
    reader: &mut R,
    rel_label: &str,
    max_bytes: u64,
    findings: &mut Vec<String>,
) -> Result<(), PublishError> {
    let mut window = Vec::with_capacity(HYGIENE_OVERLAP_BYTES + HYGIENE_CHUNK_BYTES);
    let mut chunk = vec![0u8; HYGIENE_CHUNK_BYTES];
    let mut total_read = 0u64;
    let mut file_findings = BTreeSet::new();

    loop {
        let n = reader
            .read(&mut chunk)
            .map_err(|e| PublishError::HubTransport(format!("failed to read {rel_label}: {e}")))?;
        if n == 0 {
            break;
        }
        total_read = total_read.saturating_add(n as u64);
        if total_read > max_bytes {
            file_findings.insert(format!("{rel_label}: FILE_TOO_LARGE_FOR_HYGIENE_SCAN"));
            break;
        }
        window.extend_from_slice(&chunk[..n]);
        scan_bytes_for_rules(rel_label, &window, &mut file_findings);
        if window.len() > HYGIENE_OVERLAP_BYTES {
            let keep_from = window.len() - HYGIENE_OVERLAP_BYTES;
            window.drain(..keep_from);
        }
    }
    findings.extend(file_findings);
    Ok(())
}

fn read_u32_le<R: io::Read>(r: &mut R) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64_le<R: io::Read>(r: &mut R) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_gguf_len<R: io::Read>(r: &mut R, version: u32) -> Option<u64> {
    if version == 1 {
        read_u32_le(r).map(u64::from)
    } else {
        read_u64_le(r)
    }
}

fn skip_gguf_bytes(
    file: &mut fs::File,
    n: u64,
    file_len: u64,
    limit: u64,
) -> Result<Option<()>, ()> {
    let cur = file.stream_position().map_err(|_| ())?;
    let Some(next) = cur.checked_add(n) else {
        return Ok(None);
    };
    if next > file_len {
        return Ok(None);
    }
    if next > limit {
        return Err(());
    }
    file.seek(SeekFrom::Start(next)).map_err(|_| ())?;
    Ok(Some(()))
}

const fn gguf_scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_gguf_array(
    file: &mut fs::File,
    version: u32,
    file_len: u64,
    limit: u64,
    depth: u8,
) -> Result<Option<()>, ()> {
    let Some(elem_type) = read_u32_le(file) else {
        return Ok(None);
    };
    let Some(count) = read_gguf_len(file, version) else {
        return Ok(None);
    };
    if let Some(fixed) = gguf_scalar_size(elem_type) {
        let Some(total) = count.checked_mul(fixed) else {
            return Ok(None);
        };
        return skip_gguf_bytes(file, total, file_len, limit);
    }
    for _ in 0..count {
        if skip_gguf_value(file, version, elem_type, file_len, limit, depth + 1)?.is_none() {
            return Ok(None);
        }
    }
    Ok(Some(()))
}

fn skip_gguf_value(
    file: &mut fs::File,
    version: u32,
    vtype: u32,
    file_len: u64,
    limit: u64,
    depth: u8,
) -> Result<Option<()>, ()> {
    if depth > 4 {
        return Ok(None);
    }
    if let Some(size) = gguf_scalar_size(vtype) {
        return skip_gguf_bytes(file, size, file_len, limit);
    }
    match vtype {
        8 => {
            let Some(len) = read_gguf_len(file, version) else {
                return Ok(None);
            };
            skip_gguf_bytes(file, len, file_len, limit)
        }
        9 => skip_gguf_array(file, version, file_len, limit, depth),
        _ => Ok(None),
    }
}

fn skip_gguf_kv_entry(
    file: &mut fs::File,
    version: u32,
    file_len: u64,
    limit: u64,
) -> Result<Option<()>, ()> {
    let Some(key_len) = read_gguf_len(file, version) else {
        return Ok(None);
    };
    if skip_gguf_bytes(file, key_len, file_len, limit)?.is_none() {
        return Ok(None);
    }
    let Some(vtype) = read_u32_le(file) else {
        return Ok(None);
    };
    skip_gguf_value(file, version, vtype, file_len, limit, 0)
}

/// Parse GGUF v1/v2/v3 header to find exact byte offset of metadata KV end.
/// Returns `Ok(Some(end))` on valid header, `Ok(None)` if unparseable/synthetic,
/// or `Err(())` if header exceeds `limit`.
fn find_gguf_metadata_end(
    file: &mut fs::File,
    file_len: u64,
    limit: u64,
) -> Result<Option<u64>, ()> {
    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_err() || &magic != b"GGUF" {
        return Ok(None);
    }
    let Some(version) = read_u32_le(file).filter(|v| (1..=3).contains(v)) else {
        return Ok(None);
    };
    if read_gguf_len(file, version).is_none() {
        return Ok(None);
    }
    let Some(kv_count) = read_gguf_len(file, version) else {
        return Ok(None);
    };
    for _ in 0..kv_count {
        if skip_gguf_kv_entry(file, version, file_len, limit)?.is_none() {
            return Ok(None);
        }
    }
    let end = file.stream_position().map_err(|_| ())?;
    if end > limit {
        return Err(());
    }
    Ok(Some(end))
}

fn scan_gguf_file(
    path: &Path,
    rel_label: &str,
    findings: &mut Vec<String>,
) -> Result<(), PublishError> {
    let mut file = fs::File::open(path).map_err(|e| {
        PublishError::HubTransport(format!("failed to open {}: {e}", path.display()))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| PublishError::HubTransport(format!("failed to stat {}: {e}", path.display())))?
        .len();
    let scan_len = match find_gguf_metadata_end(&mut file, file_len, MAX_HEADER_HYGIENE_BYTES) {
        Ok(Some(end)) => end,
        Ok(None) if file_len <= MAX_HEADER_HYGIENE_BYTES => file_len,
        Ok(None) => {
            findings.push(format!("{rel_label}: UNPARSEABLE_GGUF_HEADER"));
            return Ok(());
        }
        Err(()) => {
            findings.push(format!("{rel_label}: HEADER_TOO_LARGE_FOR_HYGIENE_SCAN"));
            return Ok(());
        }
    };
    file.seek(SeekFrom::Start(0)).map_err(|e| {
        PublishError::HubTransport(format!("failed to seek {}: {e}", path.display()))
    })?;
    let mut bounded = file.take(scan_len);
    scan_reader_streaming(&mut bounded, rel_label, MAX_HEADER_HYGIENE_BYTES, findings)
}

fn scan_safetensors_file(
    path: &Path,
    rel_label: &str,
    findings: &mut Vec<String>,
) -> Result<(), PublishError> {
    let mut file = fs::File::open(path).map_err(|e| {
        PublishError::HubTransport(format!("failed to open {}: {e}", path.display()))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| PublishError::HubTransport(format!("failed to stat {}: {e}", path.display())))?
        .len();
    if file_len < 8 {
        let mut bounded = file.take(file_len);
        return scan_reader_streaming(&mut bounded, rel_label, MAX_HEADER_HYGIENE_BYTES, findings);
    }
    let Some(header_len) = read_u64_le(&mut file) else {
        findings.push(format!("{rel_label}: INVALID_SAFETENSORS_HEADER"));
        return Ok(());
    };
    if header_len > MAX_HEADER_HYGIENE_BYTES {
        findings.push(format!("{rel_label}: HEADER_TOO_LARGE_FOR_HYGIENE_SCAN"));
        return Ok(());
    }
    if 8u64
        .checked_add(header_len)
        .is_none_or(|end| end > file_len)
    {
        findings.push(format!("{rel_label}: INVALID_SAFETENSORS_HEADER"));
        return Ok(());
    }
    let mut bounded = file.take(header_len);
    scan_reader_streaming(&mut bounded, rel_label, MAX_HEADER_HYGIENE_BYTES, findings)
}

fn scan_apr_file(
    path: &Path,
    rel_label: &str,
    findings: &mut Vec<String>,
) -> Result<(), PublishError> {
    let mut file = fs::File::open(path).map_err(|e| {
        PublishError::HubTransport(format!("failed to open {}: {e}", path.display()))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| PublishError::HubTransport(format!("failed to stat {}: {e}", path.display())))?
        .len();
    if file_len >= HEADER_SIZE_V2 as u64 {
        let mut hdr_buf = [0u8; HEADER_SIZE_V2];
        file.read_exact(&mut hdr_buf).map_err(|e| {
            PublishError::HubTransport(format!("failed to read {}: {e}", path.display()))
        })?;
        if let Ok(header) = AprV2Header::from_bytes(&hdr_buf) {
            let meta_off = header.metadata_offset;
            let meta_len = u64::from(header.metadata_size);
            if meta_len > MAX_HEADER_HYGIENE_BYTES {
                findings.push(format!("{rel_label}: HEADER_TOO_LARGE_FOR_HYGIENE_SCAN"));
                return Ok(());
            }
            if meta_off
                .checked_add(meta_len)
                .is_none_or(|end| end > file_len)
            {
                findings.push(format!("{rel_label}: INVALID_APR_HEADER"));
                return Ok(());
            }
            file.seek(SeekFrom::Start(meta_off)).map_err(|e| {
                PublishError::HubTransport(format!("failed to seek {}: {e}", path.display()))
            })?;
            let mut bounded = file.take(meta_len);
            return scan_reader_streaming(
                &mut bounded,
                rel_label,
                MAX_HEADER_HYGIENE_BYTES,
                findings,
            );
        }
    }
    if file_len > MAX_HEADER_HYGIENE_BYTES {
        findings.push(format!("{rel_label}: UNPARSEABLE_APR_HEADER"));
        return Ok(());
    }
    file.seek(SeekFrom::Start(0)).map_err(|e| {
        PublishError::HubTransport(format!("failed to seek {}: {e}", path.display()))
    })?;
    let mut bounded = file.take(file_len);
    scan_reader_streaming(&mut bounded, rel_label, MAX_HEADER_HYGIENE_BYTES, findings)
}

fn read_sorted_dir_entries(dir: &Path) -> Result<Vec<(PathBuf, fs::FileType)>, PublishError> {
    let entries = fs::read_dir(dir).map_err(|e| {
        PublishError::HubTransport(format!("failed to read {}: {e}", dir.display()))
    })?;
    let mut items = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| {
            PublishError::HubTransport(format!("failed to read entry in {}: {e}", dir.display()))
        })?;
        let ft = entry.file_type().map_err(|e| {
            PublishError::HubTransport(format!("failed to stat {}: {e}", entry.path().display()))
        })?;
        items.push((entry.path(), ft));
    }
    items.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(items)
}

fn scan_regular_file(
    root: &Path,
    path: &Path,
    findings: &mut Vec<String>,
) -> Result<(), PublishError> {
    let rel = path.strip_prefix(root).unwrap_or(path);
    let rel_label = rel.display().to_string();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("gguf") => scan_gguf_file(path, &rel_label, findings),
        Some("safetensors") => scan_safetensors_file(path, &rel_label, findings),
        Some("apr") => scan_apr_file(path, &rel_label, findings),
        _ if is_text_hygiene_target(path) => {
            let mut file = fs::File::open(path).map_err(|e| {
                PublishError::HubTransport(format!("failed to open {}: {e}", path.display()))
            })?;
            scan_reader_streaming(&mut file, &rel_label, MAX_TEXT_HYGIENE_BYTES, findings)
        }
        _ => Ok(()),
    }
}

fn walk_hygiene(root: &Path, dir: &Path, findings: &mut Vec<String>) -> Result<(), PublishError> {
    for (path, ft) in read_sorted_dir_entries(dir)? {
        if ft.is_symlink() {
            return Err(PublishError::InvalidManifest(format!(
                "symlink forbidden in release bundle: {}",
                path.display()
            )));
        }
        if ft.is_dir() {
            walk_hygiene(root, &path, findings)?;
        } else if ft.is_file() {
            scan_regular_file(root, &path, findings)?;
        } else {
            return Err(PublishError::InvalidManifest(format!(
                "non-regular file forbidden in release bundle: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Scan release bundle text, JSON, tokenizer, `.gguf`, `.safetensors`, and `.apr` metadata headers for secrets and path leaks.
pub fn scan_bundle_hygiene(dir: &Path) -> Result<(), PublishError> {
    let root_meta = fs::symlink_metadata(dir).map_err(|e| {
        PublishError::HubTransport(format!("failed to inspect {}: {e}", dir.display()))
    })?;
    if root_meta.file_type().is_symlink() || !root_meta.file_type().is_dir() {
        return Err(PublishError::InvalidManifest(format!(
            "release bundle root must be a non-symlink directory: {}",
            dir.display()
        )));
    }
    let mut findings = Vec::new();
    walk_hygiene(dir, dir, &mut findings)?;
    if !findings.is_empty() {
        return Err(PublishError::HygieneViolation(findings));
    }
    Ok(())
}

fn verify_main_promotion(
    manifest: &PublishManifest,
    receipt: &DownloadBackReceipt,
    promotion_receipt_sha256: &str,
    approval_quote: &str,
) -> Result<(), PublishError> {
    if receipt.main_sha_after != receipt.hf_commit_sha {
        return Err(PublishError::LineageMismatch(
            "main promotion requires main_sha_after to match hf_commit_sha".to_string(),
        ));
    }
    if !is_valid_hex_digest(promotion_receipt_sha256) {
        return Err(PublishError::LineageMismatch(
            "main promotion requires valid 64-hex promotion_receipt_sha256".to_string(),
        ));
    }
    if promotion_receipt_sha256 == receipt.eval_receipt_sha256 {
        return Err(PublishError::LineageMismatch(
            "main promotion promotion_receipt_sha256 must be distinct from eval_receipt_sha256"
                .to_string(),
        ));
    }
    let repo_name = manifest
        .repo_id
        .split('/')
        .nth(1)
        .unwrap_or(&manifest.repo_id);
    let expected_short = format!("YES {repo_name} {}", manifest.crate_version_tag);
    let expected_full = format!("YES {} {}", manifest.repo_id, manifest.crate_version_tag);
    if !has_no_control_chars(approval_quote)
        || (approval_quote != expected_short && approval_quote != expected_full)
    {
        return Err(PublishError::LineageMismatch(format!(
            "main promotion requires explicit approval_quote '{expected_short}' or '{expected_full}'"
        )));
    }
    Ok(())
}

fn verify_download_back_branch(
    manifest: &PublishManifest,
    receipt: &DownloadBackReceipt,
) -> Result<(), PublishError> {
    if !receipt.tags_unchanged {
        return Err(PublishError::LineageMismatch(
            "upload mutated immutable release tags".to_string(),
        ));
    }
    match &receipt.target_branch {
        PublishTargetBranch::Rc => {
            if receipt.main_sha_before != receipt.main_sha_after {
                return Err(PublishError::LineageMismatch(
                    "rc upload mutated main branch SHA".to_string(),
                ));
            }
            Ok(())
        }
        PublishTargetBranch::Main {
            promotion_receipt_sha256,
            approval_quote,
        } => verify_main_promotion(manifest, receipt, promotion_receipt_sha256, approval_quote),
    }
}

fn index_download_back_artifacts(
    receipt: &DownloadBackReceipt,
) -> Result<BTreeMap<&PathBuf, &DownloadBackArtifact>, PublishError> {
    let mut by_path = BTreeMap::new();
    for item in &receipt.artifacts {
        if !is_safe_rel_path(&item.rel_path) {
            return Err(PublishError::LineageMismatch(format!(
                "disallowed download-back artifact path '{}'",
                item.rel_path.display()
            )));
        }
        if !is_valid_hex_digest(&item.sha256) || !is_valid_hex_digest(&item.lfs_oid) {
            return Err(PublishError::LineageMismatch(format!(
                "invalid hex digest in download-back artifact '{}'",
                item.rel_path.display()
            )));
        }
        if by_path.insert(&item.rel_path, item).is_some() {
            return Err(PublishError::LineageMismatch(format!(
                "duplicate download-back artifact entry '{}'",
                item.rel_path.display()
            )));
        }
    }
    Ok(by_path)
}

fn verify_download_back_artifacts(
    manifest: &PublishManifest,
    receipt: &DownloadBackReceipt,
) -> Result<(), PublishError> {
    let mut by_path = index_download_back_artifacts(receipt)?;
    for expected in &manifest.artifacts {
        let Some(actual) = by_path.remove(&expected.rel_path) else {
            return Err(PublishError::LineageMismatch(format!(
                "download-back receipt missing artifact '{}'",
                expected.rel_path.display()
            )));
        };
        if actual.size_bytes != expected.size_bytes {
            return Err(PublishError::LineageMismatch(format!(
                "download-back size mismatch for '{}': expected={} got={}",
                expected.rel_path.display(),
                expected.size_bytes,
                actual.size_bytes
            )));
        }
        if actual.sha256 != expected.sha256 || actual.lfs_oid != expected.sha256 {
            return Err(PublishError::LineageMismatch(format!(
                "download-back SHA-256/LFS OID mismatch for '{}'",
                expected.rel_path.display()
            )));
        }
    }
    if let Some((extra, _)) = by_path.into_iter().next() {
        return Err(PublishError::LineageMismatch(format!(
            "download-back receipt contains unmanifested extra artifact '{}'",
            extra.display()
        )));
    }
    Ok(())
}

/// Verify post-upload download-back hashes, LFS OIDs, and branch-protection invariants.
pub fn verify_download_back(
    manifest: &PublishManifest,
    receipt: &DownloadBackReceipt,
) -> Result<(), PublishError> {
    if !is_valid_git_commit_sha(&receipt.hf_commit_sha)
        || !is_valid_git_commit_sha(&receipt.main_sha_before)
        || !is_valid_git_commit_sha(&receipt.main_sha_after)
    {
        return Err(PublishError::LineageMismatch(
            "download-back receipt contains invalid 40-hex commit SHA".to_string(),
        ));
    }
    if !is_valid_hex_digest(&receipt.eval_receipt_sha256) {
        return Err(PublishError::LineageMismatch(
            "download-back receipt contains invalid eval_receipt_sha256".to_string(),
        ));
    }
    verify_download_back_branch(manifest, receipt)?;
    verify_download_back_artifacts(manifest, receipt)
}

fn is_bundle_meta_json(root: &Path, path: &Path) -> bool {
    path.parent() == Some(root)
        && path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            matches!(
                n,
                "provenance.receipt.json"
                    | "publish-manifest.json"
                    | "publish-ledger.json"
                    | "download-back.receipt.json"
            )
        })
}

fn collect_local_receipt_sha256s<F>(
    root: &Path,
    dir: &Path,
    hash_sha256: &F,
    digests: &mut HashSet<String>,
) -> Result<(), PublishError>
where
    F: Fn(&Path) -> Result<String, PublishError>,
{
    for (path, ft) in read_sorted_dir_entries(dir)? {
        if ft.is_symlink() {
            return Err(PublishError::InvalidManifest(format!(
                "symlink forbidden in release bundle: {}",
                path.display()
            )));
        }
        if ft.is_dir() {
            collect_local_receipt_sha256s(root, &path, hash_sha256, digests)?;
        } else if ft.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
            && !is_bundle_meta_json(root, &path)
        {
            let bytes = fs::read(&path).map_err(|e| {
                PublishError::HubTransport(format!("failed to read {}: {e}", path.display()))
            })?;
            if serde_json::from_slice::<serde_json::Value>(&bytes).is_ok() {
                let digest = hash_sha256(&path)?;
                if is_valid_hex_digest(&digest) {
                    digests.insert(digest);
                }
            }
        }
    }
    Ok(())
}

/// Verify download-back invariants and bind `eval_receipt_sha256` / `promotion_receipt_sha256` to local receipt JSON files in `dir`.
pub fn verify_download_back_in_dir<F>(
    dir: &Path,
    manifest: &PublishManifest,
    receipt: &DownloadBackReceipt,
    hash_sha256: F,
) -> Result<(), PublishError>
where
    F: Fn(&Path) -> Result<String, PublishError>,
{
    verify_download_back(manifest, receipt)?;
    let mut local_digests = HashSet::new();
    collect_local_receipt_sha256s(dir, dir, &hash_sha256, &mut local_digests)?;
    if !local_digests.contains(&receipt.eval_receipt_sha256) {
        return Err(PublishError::LineageMismatch(format!(
            "download-back eval_receipt_sha256 {} does not match any local receipt JSON in {}",
            receipt.eval_receipt_sha256,
            dir.display()
        )));
    }
    if let PublishTargetBranch::Main {
        promotion_receipt_sha256,
        ..
    } = &receipt.target_branch
    {
        if !local_digests.contains(promotion_receipt_sha256) {
            return Err(PublishError::LineageMismatch(format!(
                "download-back promotion_receipt_sha256 {promotion_receipt_sha256} does not match any local receipt JSON in {}",
                dir.display()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "hardening_tests.rs"]
mod tests;
