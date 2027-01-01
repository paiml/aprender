//! Immutable lineage pinning (`PV-PUB-004`), publish ledger, and leaderboard packers.

use super::manifest::{is_valid_hex_digest, ArtifactFormat, HubRepoKind, PublishManifest};
use super::receipt_gate::validate_manifest;
use super::PublishError;
use serde::{Deserialize, Serialize};

/// Immutable Hub release pin mirroring `AprenderLean.Core.AprPublish.PV004.HubReleasePin`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubReleasePin {
    pub expected_model_hash: String,
    pub uploaded_apr_hash: String,
    pub receipt_model_hash: String,
    pub tag_immutable: bool,
}

/// Evaluate `PV-PUB-004` lineage consistency (mirrors `LineagePin.lean::lineageConsistent`).
#[must_use]
pub fn lineage_consistent(pin: &HubReleasePin) -> bool {
    is_valid_hex_digest(&pin.expected_model_hash)
        && pin.uploaded_apr_hash == pin.expected_model_hash
        && pin.receipt_model_hash == pin.expected_model_hash
        && pin.tag_immutable
}

/// Verify a [`HubReleasePin`] and return [`PublishError::LineageMismatch`] on failure.
pub fn verify_lineage_pin(pin: &HubReleasePin) -> Result<(), PublishError> {
    if !pin.tag_immutable {
        return Err(PublishError::LineageMismatch(
            "release tag must be immutable".to_string(),
        ));
    }
    if !is_valid_hex_digest(&pin.expected_model_hash) {
        return Err(PublishError::LineageMismatch(
            "expected model hash must be a lowercase 64-hex digest".to_string(),
        ));
    }
    if !lineage_consistent(pin) {
        return Err(PublishError::LineageMismatch(format!(
            "hash mismatch: expected={}, uploaded={}, receipt={}",
            pin.expected_model_hash, pin.uploaded_apr_hash, pin.receipt_model_hash
        )));
    }
    Ok(())
}

/// Enforce `PV-PUB-006` offline-by-default network egress policy.
pub fn enforce_network_policy(allow_network: bool, has_hf_token: bool) -> Result<(), PublishError> {
    if !allow_network {
        return Err(PublishError::NetworkDisallowed);
    }
    if !has_hf_token {
        return Err(PublishError::HubTransport(
            "HF_TOKEN environment variable not set".to_string(),
        ));
    }
    Ok(())
}

/// Local release ledger entry written to `publish-ledger.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublishLedgerRecord {
    pub schema: String,
    pub repo_id: String,
    pub repo_kind: HubRepoKind,
    pub tag: String,
    pub git_sha: String,
    pub hub_commit_sha: String,
    pub dry_run: bool,
    pub artifacts_count: usize,
    pub verified_metrics_count: usize,
}

impl PublishLedgerRecord {
    /// Build a ledger record from a validated [`PublishManifest`].
    #[must_use]
    pub fn from_manifest(
        manifest: &PublishManifest,
        hub_commit_sha: impl Into<String>,
        dry_run: bool,
    ) -> Self {
        Self {
            schema: "apr-publish-ledger/v1".to_string(),
            repo_id: manifest.repo_id.clone(),
            repo_kind: manifest.repo_kind,
            tag: manifest.crate_version_tag.clone(),
            git_sha: manifest.git_sha.clone(),
            hub_commit_sha: hub_commit_sha.into(),
            dry_run,
            artifacts_count: manifest.artifacts.len(),
            verified_metrics_count: manifest.receipts.metrics.len(),
        }
    }

    /// Serialize this ledger record as pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, PublishError> {
        serde_json::to_string_pretty(self)
            .map_err(|e| PublishError::HubTransport(format!("failed to serialize ledger: {e}")))
    }
}

#[derive(Serialize)]
struct OpenAsrMetric<'a> {
    benchmark: &'a str,
    metric: &'a str,
    value: f64,
    receipt_blake3: &'a str,
}

#[derive(Serialize)]
struct LocalLlmQuantRow<'a> {
    file: String,
    size_bytes: u64,
    sha256: &'a str,
    blake3: &'a str,
    min_vram_mib: Option<u32>,
    calibrated_from_bf16: bool,
}

/// Deterministic external leaderboard submission payload packers (APR-PUBLISH-001 §5).
#[derive(Debug, Clone, Copy, Default)]
pub struct LeaderboardSubmissionPacker;

impl LeaderboardSubmissionPacker {
    /// Build a deterministic JSON entry for an HF Open ASR Leaderboard PR diff.
    pub fn pack_open_asr_pr_entry(manifest: &PublishManifest) -> Result<String, PublishError> {
        validate_manifest(manifest)?;
        let metrics: Vec<OpenAsrMetric<'_>> = manifest
            .receipts
            .metrics
            .iter()
            .map(|m| OpenAsrMetric {
                benchmark: &m.benchmark_name,
                metric: &m.metric_name,
                value: if m.value == 0.0 { 0.0 } else { m.value },
                receipt_blake3: &m.receipt_blake3,
            })
            .collect();
        #[derive(Serialize)]
        struct OpenAsrPrPayload<'a> {
            model_id: &'a str,
            revision: &'a str,
            license: &'static str,
            git_sha: &'a str,
            metrics: Vec<OpenAsrMetric<'a>>,
        }
        let payload = OpenAsrPrPayload {
            model_id: &manifest.repo_id,
            revision: &manifest.crate_version_tag,
            license: "apache-2.0",
            git_sha: &manifest.git_sha,
            metrics,
        };
        serde_json::to_string_pretty(&payload)
            .map_err(|e| PublishError::HubTransport(format!("failed to pack Open ASR PR: {e}")))
    }

    /// Build a deterministic JSON quant manifest for the HF Local LLM Leaderboard.
    pub fn pack_local_llm_quant_manifest(
        manifest: &PublishManifest,
    ) -> Result<String, PublishError> {
        validate_manifest(manifest)?;
        let quants: Vec<LocalLlmQuantRow<'_>> = manifest
            .artifacts
            .iter()
            .filter(|a| a.format == ArtifactFormat::GgufQuant)
            .map(|a| LocalLlmQuantRow {
                file: a.rel_path.display().to_string(),
                size_bytes: a.size_bytes,
                sha256: &a.sha256,
                blake3: &a.blake3,
                min_vram_mib: a.min_vram_mib,
                calibrated_from_bf16: a.calibrated_from_bf16,
            })
            .collect();
        if quants.is_empty() {
            return Err(PublishError::InvalidManifest(
                "no GGUF quant artifacts found in manifest".to_string(),
            ));
        }
        #[derive(Serialize)]
        struct LocalLlmManifestPayload<'a> {
            repo_id: &'a str,
            tag: &'a str,
            base_model: Option<&'a str>,
            license: &'static str,
            quants: Vec<LocalLlmQuantRow<'a>>,
        }
        let payload = LocalLlmManifestPayload {
            repo_id: &manifest.repo_id,
            tag: &manifest.crate_version_tag,
            base_model: manifest.base_model.as_deref(),
            license: "apache-2.0",
            quants,
        };
        serde_json::to_string_pretty(&payload).map_err(|e| {
            PublishError::HubTransport(format!("failed to pack Local LLM quant manifest: {e}"))
        })
    }
}
