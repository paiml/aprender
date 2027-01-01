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
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

/// Maximum allowed logit absolute difference for dual-format parity.
pub const MAX_DUAL_FORMAT_LOGIT_DIFF_CAP: f64 = 0.25;

/// Minimum allowed top-1 token agreement for dual-format parity.
pub const MIN_DUAL_FORMAT_TOP1_FLOOR: f64 = 0.90;

/// Maximum bytes inspected in `.gguf` metadata headers during hygiene scanning.
const GGUF_HEADER_SCAN_LIMIT: usize = 262_144;

/// Maximum bytes read per text/config file during hygiene scanning.
const TEXT_SCAN_LIMIT: usize = 4 * 1024 * 1024;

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
pub struct SpdxProvenance {
    /// SPDX identifier of `manifest.base_model` (required whenever `base_model` is `Some`).
    pub base_model_spdx: Option<String>,
    /// Per-shard SPDX attestations for all training data shards.
    pub training_shards: Vec<TrainingShardLicense>,
}

/// Target branch policy enforced by download-back verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PublishTargetBranch {
    /// Release-candidate branch (`rc`): must leave `main` and immutable tags unchanged.
    Rc,
    /// Stable `main` promotion: requires a signed promotion receipt and `YES ...` approval.
    Main {
        /// Lowercase 64-hex SHA-256 of the signed promotion receipt.
        promotion_receipt_sha256: Sha256Hex,
        /// Explicit operator approval quote starting with `"YES "`.
        approval_quote: String,
    },
}

/// Single file verified after downloading back from the Hub revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Deserialize a download-back receipt from JSON text.
    pub fn from_json_str(raw: &str) -> Result<Self, PublishError> {
        serde_json::from_str(raw)
            .map_err(|e| PublishError::HubTransport(format!("invalid download-back JSON: {e}")))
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
    Ok(())
}

/// Validate machine-readable SPDX allowlist and `LICENSE`/`NOTICE` files in `dir`.
pub fn validate_spdx_provenance(
    dir: &Path,
    manifest: &PublishManifest,
) -> Result<(), PublishError> {
    let Some(spdx) = &manifest.spdx_provenance else {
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
    let mut needs_notice = manifest.base_model.is_some();
    for shard in &spdx.training_shards {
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
    const PREFIX: &[u8] = b"AKIA";
    if bytes.len() < 20 {
        return false;
    }
    for i in 0..=bytes.len() - 20 {
        if &bytes[i..i + 4] == PREFIX && is_token_boundary(bytes, i) {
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
    const PREFIXES: &[&[u8]] = &[b"/home/", b"/Users/", b"/mnt/"];
    PREFIXES.iter().any(|prefix| {
        bytes.len() > prefix.len()
            && (0..bytes.len() - prefix.len()).any(|i| matches_local_prefix_at(bytes, i, prefix))
    })
}

fn scan_bytes_for_rules(rel_label: &str, bytes: &[u8], findings: &mut Vec<String>) {
    if has_prefixed_token(bytes, b"hf_", 20, false) {
        findings.push(format!("{rel_label}: SECRET_HF_TOKEN"));
    }
    let gh_prefixes: &[&[u8]] = &[b"ghp_", b"gho_", b"ghs_", b"github_pat_"];
    if gh_prefixes
        .iter()
        .any(|p| has_prefixed_token(bytes, p, 16, true))
    {
        findings.push(format!("{rel_label}: SECRET_GH_TOKEN"));
    }
    if has_aws_access_key(bytes) {
        findings.push(format!("{rel_label}: SECRET_AWS_KEY"));
    }
    if has_private_key_pem(bytes) {
        findings.push(format!("{rel_label}: SECRET_PRIVATE_KEY"));
    }
    if has_local_path_leak(bytes) {
        findings.push(format!("{rel_label}: LEAK_LOCAL_PATH"));
    }
}

fn is_text_hygiene_target(path: &Path) -> bool {
    match path.extension().and_then(|e| e.to_str()) {
        None => true,
        Some(ext) => matches!(
            ext.to_ascii_lowercase().as_str(),
            "json"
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
        ),
    }
}

fn read_prefix(path: &Path, max_bytes: usize) -> Result<Vec<u8>, PublishError> {
    let file = fs::File::open(path).map_err(|e| {
        PublishError::HubTransport(format!("failed to open {}: {e}", path.display()))
    })?;
    let mut buf = Vec::new();
    file.take(max_bytes as u64)
        .read_to_end(&mut buf)
        .map_err(|e| {
            PublishError::HubTransport(format!("failed to read {}: {e}", path.display()))
        })?;
    Ok(buf)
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
    let is_gguf = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf {
        let header = read_prefix(path, GGUF_HEADER_SCAN_LIMIT)?;
        scan_bytes_for_rules(&rel_label, &header, findings);
    } else if is_text_hygiene_target(path) {
        let content = read_prefix(path, TEXT_SCAN_LIMIT)?;
        scan_bytes_for_rules(&rel_label, &content, findings);
    }
    Ok(())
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
        } else {
            scan_regular_file(root, &path, findings)?;
        }
    }
    Ok(())
}

/// Scan release bundle text, JSON, tokenizer, and GGUF metadata headers for secrets and path leaks.
pub fn scan_bundle_hygiene(dir: &Path) -> Result<(), PublishError> {
    let root_meta = fs::symlink_metadata(dir).map_err(|e| {
        PublishError::HubTransport(format!("failed to inspect {}: {e}", dir.display()))
    })?;
    if root_meta.file_type().is_symlink() {
        return Err(PublishError::InvalidManifest(format!(
            "symlink forbidden in release bundle: {}",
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

fn verify_download_back_branch(receipt: &DownloadBackReceipt) -> Result<(), PublishError> {
    match &receipt.target_branch {
        PublishTargetBranch::Rc => {
            if receipt.main_sha_before != receipt.main_sha_after {
                return Err(PublishError::LineageMismatch(
                    "rc upload mutated main branch SHA".to_string(),
                ));
            }
            if !receipt.tags_unchanged {
                return Err(PublishError::LineageMismatch(
                    "rc upload mutated immutable release tags".to_string(),
                ));
            }
            Ok(())
        }
        PublishTargetBranch::Main {
            promotion_receipt_sha256,
            approval_quote,
        } => {
            if !is_valid_hex_digest(promotion_receipt_sha256) {
                return Err(PublishError::LineageMismatch(
                    "main promotion requires valid 64-hex promotion_receipt_sha256".to_string(),
                ));
            }
            if !has_no_control_chars(approval_quote)
                || !approval_quote.starts_with("YES ")
                || approval_quote.trim().len() <= 4
            {
                return Err(PublishError::LineageMismatch(
                    "main promotion requires explicit 'YES <model> <version>' approval_quote"
                        .to_string(),
                ));
            }
            Ok(())
        }
    }
}

fn verify_download_back_artifacts(
    manifest: &PublishManifest,
    receipt: &DownloadBackReceipt,
) -> Result<(), PublishError> {
    let mut by_path = BTreeMap::new();
    for item in &receipt.artifacts {
        if by_path.insert(&item.rel_path, item).is_some() {
            return Err(PublishError::LineageMismatch(format!(
                "duplicate download-back artifact entry '{}'",
                item.rel_path.display()
            )));
        }
    }
    for expected in &manifest.artifacts {
        let Some(actual) = by_path.get(&expected.rel_path) else {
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
    verify_download_back_branch(receipt)?;
    verify_download_back_artifacts(manifest, receipt)
}

#[cfg(test)]
#[path = "hardening_tests.rs"]
mod tests;
