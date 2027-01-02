//! Sovereign publish manifest schema (`apr-publish/v1`) for APR-PUBLISH-001.

use super::hardening::{DualFormatParityReceipt, SpdxProvenance};
use super::PublishError;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Canonical schema identifier for sovereign publish manifests.
pub const PUBLISH_MANIFEST_SCHEMA: &str = "apr-publish/v1";

/// Lowercase 64-character hexadecimal SHA-256 digest.
pub type Sha256Hex = String;

/// Lowercase 64-character hexadecimal BLAKE3 digest.
pub type Blake3Hex = String;

/// Hugging Face Hub repository category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HubRepoKind {
    /// Model weight repository (`huggingface.co/<org>/<model>`).
    Model,
    /// Parquet dataset repository (`huggingface.co/datasets/<org>/<dataset>`).
    Dataset,
    /// Static HTML + Rust/WASM Space (`huggingface.co/spaces/<org>/<space>`).
    StaticSpace,
}

/// Artifact packaging format tracked in a publish bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArtifactFormat {
    /// Canonical `.apr` model container.
    AprCanonical,
    /// SafeTensors weights for Hub metadata scanning and external harnesses.
    SafeTensors,
    /// BF16-calibrated GGUF quantization for `llama.cpp` / local LLM leaderboards.
    GgufQuant,
    /// Native Parquet dataset shard (zero Python loader scripts).
    ParquetShard,
    /// Static HTML + Rust/WASM bundle for browser Spaces.
    WasmStaticBundle,
    /// Cryptographic provenance receipt JSON.
    ProvenanceReceipt,
}

impl ArtifactFormat {
    /// Short display label for Model Card tables.
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::AprCanonical => "apr",
            Self::SafeTensors => "safetensors",
            Self::GgufQuant => "gguf",
            Self::ParquetShard => "parquet",
            Self::WasmStaticBundle => "wasm-static",
            Self::ProvenanceReceipt => "provenance-receipt",
        }
    }
}

/// License governance policy (`PV-PUB-005`).
///
/// All `paiml`-published repos ship under `Apache20`; derivative fine-tunes of
/// Apache-2.0/MIT open bases are released under `Apache20` while preserving upstream
/// copyright/NOTICE attributions. Standalone non-Apache licenses are rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LicensePolicy {
    /// Uniform Apache-2.0 license required for sovereign Hub drops.
    Apache20,
    /// Standalone MIT license without Apache-2.0 release (rejected by `PV-PUB-005`).
    MitInherited,
    /// Any other non-Apache-2.0 license (rejected).
    Other,
}

/// Single file entry recorded inside a sovereign publish bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactEntry {
    /// Relative path inside the release bundle directory.
    pub rel_path: PathBuf,
    /// Artifact format classification.
    pub format: ArtifactFormat,
    /// Exact file size in bytes.
    pub size_bytes: u64,
    /// Lowercase 64-hex SHA-256 digest.
    pub sha256: Sha256Hex,
    /// Lowercase 64-hex BLAKE3 digest.
    pub blake3: Blake3Hex,
    /// Minimum VRAM footprint in MiB (populated for GGUF/FP8 leaderboard quants).
    pub min_vram_mib: Option<u32>,
    /// True only if calibrated from BF16/FP32 master weights (`PV-PUB-003`).
    pub calibrated_from_bf16: bool,
}

/// Single receipt-backed evaluation metric (`PV-PUB-002`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifiedMetric {
    /// Benchmark suite name (e.g., `APR-CODE-EVAL-001`).
    pub benchmark_name: String,
    /// Hugging Face dataset repository ID backing the benchmark.
    pub dataset_repo_id: String,
    /// Metric identifier (e.g., `pass@1`, `wer`).
    pub metric_name: String,
    /// Measured numeric score.
    pub value: f64,
    /// Lowercase 64-hex BLAKE3 digest of the local JSON receipt file.
    pub receipt_blake3: Blake3Hex,
}

/// Aggregated verification receipts required before publishing (`PV-PUB-001`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptBundle {
    /// Passed `pv` contract IDs.
    pub pv_contracts_passed: Vec<String>,
    /// Failed `pv` contract IDs (must be empty to publish).
    pub pv_contracts_failed: Vec<String>,
    /// Count of skipped ground-truth tests (must be `0` to publish).
    pub skipped_ground_truth_tests: u64,
    /// True iff Lean 4 formal contracts compiled with zero `sorry`.
    pub lean4_zero_sorry_verified: bool,
    /// Count of silence hallucinations (must be `0` for ASR models).
    pub silence_hallucination_count: u64,
    /// Receipt-backed evaluation metrics.
    pub metrics: Vec<VerifiedMetric>,
}

/// Complete manifest describing a sovereign Hugging Face release bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublishManifest {
    /// Must equal [`PUBLISH_MANIFEST_SCHEMA`] (`"apr-publish/v1"`).
    pub schema: String,
    /// Target Hub repository ID (e.g., `paiml/wapr-moonshine-245m-rlvr`).
    pub repo_id: String,
    /// Repository kind (Model, Dataset, or StaticSpace).
    pub repo_kind: HubRepoKind,
    /// License policy (`Apache20` required).
    pub license: LicensePolicy,
    /// Immutable release tag (e.g., `v0.85.0`).
    pub crate_version_tag: String,
    /// Git commit SHA of the build/training code.
    pub git_sha: String,
    /// Optional Hub `pipeline_tag` for Model repos (e.g., `automatic-speech-recognition`).
    #[serde(default)]
    pub pipeline_tag: Option<String>,
    /// Optional upstream `base_model` Hub ID for derivative lineage graphs.
    pub base_model: Option<String>,
    /// Dataset repository IDs used for training or evaluation.
    pub dataset_repos: Vec<String>,
    /// Synchronized release artifacts.
    pub artifacts: Vec<ArtifactEntry>,
    /// Cryptographic verification receipts.
    pub receipts: ReceiptBundle,
    /// Optional dual-format parity receipt (required when shipping both `.apr` and `.gguf`).
    #[serde(default)]
    pub dual_format_parity: Option<DualFormatParityReceipt>,
    /// Optional machine-readable SPDX provenance for base model and training shards.
    #[serde(default)]
    pub spdx_provenance: Option<SpdxProvenance>,
}

impl PublishManifest {
    /// Deserialize a manifest from JSON text.
    pub fn from_json_str(raw: &str) -> Result<Self, PublishError> {
        serde_json::from_str(raw)
            .map_err(|e| PublishError::HubTransport(format!("invalid manifest JSON: {e}")))
    }

    /// Serialize this manifest to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, PublishError> {
        serde_json::to_string_pretty(self)
            .map_err(|e| PublishError::HubTransport(format!("failed to serialize manifest: {e}")))
    }
}

/// Validate that a digest string is 64 lowercase hexadecimal ASCII characters and not all-zero.
#[must_use]
pub fn is_valid_hex_digest(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && digest.bytes().any(|b| b != b'0')
}
