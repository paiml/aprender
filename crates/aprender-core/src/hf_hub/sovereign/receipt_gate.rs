//! Pre-publish Jidoka receipt gates mirroring `PV-PUB-001`, `PV-PUB-003`, and `PV-PUB-005`.

use super::manifest::{
    is_valid_hex_digest, ArtifactFormat, HubRepoKind, LicensePolicy, PublishManifest,
    PUBLISH_MANIFEST_SCHEMA,
};
use super::PublishError;
use serde::{Deserialize, Serialize};

/// Boolean/count gate summary mirroring `AprenderLean.Core.AprPublish.PV001.PublishCheck`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct PublishCheck {
    /// Count of failed `pv` contracts.
    pub failed_pv_count: usize,
    /// Count of skipped ground-truth fixtures.
    pub skipped_ground_truth_count: u64,
    /// True iff Lean 4 zero-`sorry` proof gate passed.
    pub lean_zero_sorry: bool,
    /// True iff the repo contains its required primary artifact (`.apr`, `.parquet`, or WASM).
    pub has_canonical_apr: bool,
    /// True iff every metric carries a valid lowercase 64-hex BLAKE3 digest and finite value.
    pub all_metrics_hashed: bool,
    /// True iff license policy is Apache-2.0.
    pub apache20_compliant: bool,
    /// True iff no quantized/weight artifact violates BF16 calibration.
    pub no_double_quant: bool,
}

/// Binary Jidoka verdict mirroring `AprenderLean.Core.AprPublish.PV001.PublishVerdict`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PublishVerdict {
    /// All pre-publish gates are green; upload may proceed.
    AllowUpload,
    /// At least one gate failed; halt publishing immediately.
    HaltJidoka,
}

/// Evaluate `PV-PUB-001` publish gate (mirrors `PublishGate.lean::evalPublishGate`).
#[must_use]
pub const fn eval_publish_gate(check: &PublishCheck) -> PublishVerdict {
    if check.failed_pv_count == 0
        && check.skipped_ground_truth_count == 0
        && check.lean_zero_sorry
        && check.has_canonical_apr
        && check.all_metrics_hashed
        && check.apache20_compliant
        && check.no_double_quant
    {
        PublishVerdict::AllowUpload
    } else {
        PublishVerdict::HaltJidoka
    }
}

fn has_primary_artifact(manifest: &PublishManifest) -> bool {
    let required = match manifest.repo_kind {
        HubRepoKind::Model => ArtifactFormat::AprCanonical,
        HubRepoKind::Dataset => ArtifactFormat::ParquetShard,
        HubRepoKind::StaticSpace => ArtifactFormat::WasmStaticBundle,
    };
    manifest.artifacts.iter().any(|a| a.format == required)
}

const fn requires_bf16_calibration(format: ArtifactFormat) -> bool {
    matches!(
        format,
        ArtifactFormat::AprCanonical | ArtifactFormat::SafeTensors | ArtifactFormat::GgufQuant
    )
}

/// Compute a [`PublishCheck`] summary directly from a [`PublishManifest`].
#[must_use]
pub fn check_from_manifest(manifest: &PublishManifest) -> PublishCheck {
    let all_metrics_hashed = manifest
        .receipts
        .metrics
        .iter()
        .all(|m| m.value.is_finite() && is_valid_hex_digest(&m.receipt_blake3));

    let no_double_quant = manifest
        .artifacts
        .iter()
        .all(|a| !requires_bf16_calibration(a.format) || a.calibrated_from_bf16);

    PublishCheck {
        failed_pv_count: manifest.receipts.pv_contracts_failed.len(),
        skipped_ground_truth_count: manifest.receipts.skipped_ground_truth_tests,
        lean_zero_sorry: manifest.receipts.lean4_zero_sorry_verified,
        has_canonical_apr: has_primary_artifact(manifest),
        all_metrics_hashed,
        apache20_compliant: manifest.license == LicensePolicy::Apache20,
        no_double_quant,
    }
}

fn validate_receipt_status(manifest: &PublishManifest) -> Result<(), PublishError> {
    if manifest.schema != PUBLISH_MANIFEST_SCHEMA {
        return Err(PublishError::InvalidSchema(manifest.schema.clone()));
    }
    if !manifest.receipts.pv_contracts_failed.is_empty() {
        return Err(PublishError::FailedPvContracts(
            manifest.receipts.pv_contracts_failed.clone(),
        ));
    }
    if manifest.receipts.skipped_ground_truth_tests > 0 {
        return Err(PublishError::SkippedGroundTruthTests(
            manifest.receipts.skipped_ground_truth_tests,
        ));
    }
    if !manifest.receipts.lean4_zero_sorry_verified {
        return Err(PublishError::Lean4ZeroSorryUnverified);
    }
    if manifest.license != LicensePolicy::Apache20 {
        return Err(PublishError::NonApacheLicenseRejected);
    }
    Ok(())
}

fn validate_primary_and_calibration(manifest: &PublishManifest) -> Result<(), PublishError> {
    if !has_primary_artifact(manifest) {
        return match manifest.repo_kind {
            HubRepoKind::Model => Err(PublishError::MissingCanonicalAprArtifact),
            HubRepoKind::Dataset => Err(PublishError::InvalidManifest(
                "dataset repo missing required parquet artifact".to_string(),
            )),
            HubRepoKind::StaticSpace => Err(PublishError::InvalidManifest(
                "static space missing required wasm-static artifact".to_string(),
            )),
        };
    }
    for a in &manifest.artifacts {
        if requires_bf16_calibration(a.format) && !a.calibrated_from_bf16 {
            return Err(PublishError::DoubleQuantizationForbidden(
                a.rel_path.clone(),
            ));
        }
    }
    Ok(())
}

fn validate_metric_digests(manifest: &PublishManifest) -> Result<(), PublishError> {
    for m in &manifest.receipts.metrics {
        if !m.value.is_finite() || !is_valid_hex_digest(&m.receipt_blake3) {
            return Err(PublishError::UnverifiedMetric(m.metric_name.clone()));
        }
    }
    Ok(())
}

/// Enforce core manifest-level Jidoka gates (`PV-PUB-001`, `PV-PUB-002`, `PV-PUB-003`, `PV-PUB-005`).
pub fn validate_manifest(manifest: &PublishManifest) -> Result<PublishCheck, PublishError> {
    validate_receipt_status(manifest)?;
    validate_primary_and_calibration(manifest)?;
    validate_metric_digests(manifest)?;
    let check = check_from_manifest(manifest);
    if eval_publish_gate(&check) != PublishVerdict::AllowUpload {
        return Err(PublishError::HubTransport(
            "publish gate halted unexpectedly".to_string(),
        ));
    }
    Ok(check)
}
