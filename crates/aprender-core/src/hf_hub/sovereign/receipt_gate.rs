//! Pre-publish Jidoka receipt gates mirroring `PV-PUB-001`, `PV-PUB-003`, and `PV-PUB-005`.

use super::hardening::validate_dual_format_parity;
use super::manifest::{
    is_valid_hex_digest, ArtifactFormat, HubRepoKind, LicensePolicy, PublishManifest,
    PUBLISH_MANIFEST_SCHEMA,
};
use super::validators::{validate_artifact_and_metric_fields, validate_manifest_identifiers};
use super::PublishError;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

/// Boolean/count gate summary mirroring `AprenderLean.Core.AprPublish.PV001.PublishCheck`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct PublishCheck {
    /// Count of failed `pv` contracts.
    pub failed_pv_count: usize,
    /// Count of skipped ground-truth fixtures.
    pub skipped_ground_truth_count: u64,
    /// Count of silence hallucinations (must be `0` to publish).
    pub silence_hallucination_count: u64,
    /// True iff Lean 4 zero-`sorry` proof gate passed.
    pub lean_zero_sorry: bool,
    /// True iff the repo contains its required primary artifact (`.apr`, `.parquet`, or WASM).
    pub has_canonical_apr: bool,
    /// True iff every metric carries a valid non-zero lowercase 64-hex BLAKE3 digest and finite value.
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
        && check.silence_hallucination_count == 0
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
        silence_hallucination_count: manifest.receipts.silence_hallucination_count,
        lean_zero_sorry: manifest.receipts.lean4_zero_sorry_verified,
        has_canonical_apr: has_primary_artifact(manifest),
        all_metrics_hashed,
        apache20_compliant: manifest.license == LicensePolicy::Apache20,
        no_double_quant,
    }
}

/// Validate `PV-PUB-001` receipt-gate requirements (schema, zero failed pv, zero skipped GT,
/// zero silence hallucinations, Lean 4 zero-sorry, and required primary artifact).
pub fn validate_pv_pub_001(manifest: &PublishManifest) -> Result<(), PublishError> {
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
    if manifest.receipts.silence_hallucination_count > 0 {
        return Err(PublishError::SilenceHallucinationsDetected(
            manifest.receipts.silence_hallucination_count,
        ));
    }
    if !manifest.receipts.lean4_zero_sorry_verified {
        return Err(PublishError::Lean4ZeroSorryUnverified);
    }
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
    Ok(())
}

/// Validate `PV-PUB-003` BF16 calibration integrity (no double-quantization).
pub fn validate_pv_pub_003(manifest: &PublishManifest) -> Result<(), PublishError> {
    for a in &manifest.artifacts {
        if requires_bf16_calibration(a.format) && !a.calibrated_from_bf16 {
            return Err(PublishError::DoubleQuantizationForbidden(
                a.rel_path.clone(),
            ));
        }
    }
    Ok(())
}

/// Validate `PV-PUB-005` Apache-2.0 license policy.
pub fn validate_pv_pub_005_license(manifest: &PublishManifest) -> Result<(), PublishError> {
    if manifest.license != LicensePolicy::Apache20 {
        return Err(PublishError::NonApacheLicenseRejected);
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
    validate_pv_pub_001(manifest)?;
    validate_pv_pub_005_license(manifest)?;
    validate_manifest_identifiers(manifest)?;
    validate_pv_pub_003(manifest)?;
    validate_dual_format_parity(manifest)?;
    validate_artifact_and_metric_fields(manifest)?;
    validate_metric_digests(manifest)?;
    let check = check_from_manifest(manifest);
    if eval_publish_gate(&check) != PublishVerdict::AllowUpload {
        return Err(PublishError::HubTransport(
            "publish gate halted unexpectedly".to_string(),
        ));
    }
    Ok(check)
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

fn collect_local_receipt_digests<F>(
    root: &Path,
    dir: &Path,
    hash_blake3: &F,
    digests: &mut HashSet<String>,
) -> Result<(), PublishError>
where
    F: Fn(&Path) -> Result<String, PublishError>,
{
    for (path, ft) in read_sorted_entries(dir)? {
        if ft.is_symlink() {
            return Err(PublishError::InvalidManifest(format!(
                "symlink forbidden in release bundle: {}",
                path.display()
            )));
        }
        if ft.is_dir() {
            collect_local_receipt_digests(root, &path, hash_blake3, digests)?;
        } else if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
            && !is_bundle_meta_json(root, &path)
        {
            let bytes = fs::read(&path).map_err(|e| {
                PublishError::HubTransport(format!("failed to read {}: {e}", path.display()))
            })?;
            if serde_json::from_slice::<serde_json::Value>(&bytes).is_ok() {
                let digest = hash_blake3(&path)?;
                if is_valid_hex_digest(&digest) {
                    digests.insert(digest);
                }
            }
        }
    }
    Ok(())
}

/// Verify that every metric in `manifest` is backed by a valid local receipt JSON file in `dir`
/// whose BLAKE3 digest matches `metric.receipt_blake3` exactly (`PV-PUB-002`).
pub fn verify_metric_receipts_in_dir<F>(
    dir: &Path,
    manifest: &PublishManifest,
    hash_blake3: F,
) -> Result<(), PublishError>
where
    F: Fn(&Path) -> Result<String, PublishError>,
{
    validate_metric_digests(manifest)?;
    if manifest.receipts.metrics.is_empty() {
        return Ok(());
    }
    let root_meta = fs::symlink_metadata(dir).map_err(|e| {
        PublishError::HubTransport(format!("failed to inspect {}: {e}", dir.display()))
    })?;
    if root_meta.file_type().is_symlink() {
        return Err(PublishError::InvalidManifest(format!(
            "symlink forbidden in release bundle: {}",
            dir.display()
        )));
    }
    let mut digests = HashSet::new();
    collect_local_receipt_digests(dir, dir, &hash_blake3, &mut digests)?;
    for m in &manifest.receipts.metrics {
        if !digests.contains(&m.receipt_blake3) {
            return Err(PublishError::UnverifiedMetric(format!(
                "{} (no local receipt JSON in {} matches BLAKE3 {})",
                m.metric_name,
                dir.display(),
                m.receipt_blake3
            )));
        }
    }
    Ok(())
}

fn read_sorted_entries(
    dir: &Path,
) -> Result<Vec<(std::path::PathBuf, fs::FileType)>, PublishError> {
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

/// Recursively scan `dir` using `lstat`, rejecting symlinks and `.py` loaders (`PV-PUB-005`).
pub fn check_no_python_loaders(dir: &Path) -> Result<(), PublishError> {
    let root_meta = fs::symlink_metadata(dir).map_err(|e| {
        PublishError::HubTransport(format!("failed to inspect {}: {e}", dir.display()))
    })?;
    if root_meta.file_type().is_symlink() {
        return Err(PublishError::InvalidManifest(format!(
            "symlink forbidden in release bundle: {}",
            dir.display()
        )));
    }
    for (path, ft) in read_sorted_entries(dir)? {
        if ft.is_symlink() {
            return Err(PublishError::InvalidManifest(format!(
                "symlink forbidden in release bundle: {}",
                path.display()
            )));
        }
        if ft.is_dir() {
            check_no_python_loaders(&path)?;
        } else if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("py"))
        {
            return Err(PublishError::PythonLoaderScriptForbidden(path));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "receipt_gate_tests.rs"]
mod tests;
