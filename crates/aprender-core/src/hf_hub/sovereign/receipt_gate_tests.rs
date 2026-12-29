//! Unit tests for sovereign receipt gates and symlink-safe Python loader scanning.

use super::*;
use crate::publish_sovereign::{ArtifactEntry, ReceiptBundle, VerifiedMetric};
use std::path::PathBuf;

const HEX64: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn base_manifest(kind: HubRepoKind, artifacts: Vec<ArtifactEntry>) -> PublishManifest {
    PublishManifest {
        schema: PUBLISH_MANIFEST_SCHEMA.to_string(),
        repo_id: "paiml/test-bundle".to_string(),
        repo_kind: kind,
        license: LicensePolicy::Apache20,
        crate_version_tag: "v0.85.0".to_string(),
        git_sha: "abc1234".to_string(),
        pipeline_tag: Some("automatic-speech-recognition".to_string()),
        base_model: None,
        dataset_repos: vec![],
        artifacts,
        receipts: ReceiptBundle {
            pv_contracts_passed: vec!["PV-PUB-001".to_string()],
            pv_contracts_failed: vec![],
            skipped_ground_truth_tests: 0,
            lean4_zero_sorry_verified: true,
            silence_hallucination_count: 0,
            metrics: vec![VerifiedMetric {
                benchmark_name: "VoiceCodeBench".to_string(),
                dataset_repo_id: "paiml/wapr-speech-eval".to_string(),
                metric_name: "wer".to_string(),
                value: 0.042,
                receipt_blake3: HEX64.to_string(),
            }],
        },
    }
}

#[test]
fn empty_artifacts_rejected_for_dataset_and_static_space() {
    let ds = base_manifest(HubRepoKind::Dataset, vec![]);
    assert_eq!(
        eval_publish_gate(&check_from_manifest(&ds)),
        PublishVerdict::HaltJidoka
    );
    assert!(matches!(
        validate_manifest(&ds),
        Err(PublishError::InvalidManifest(_))
    ));

    let space = base_manifest(HubRepoKind::StaticSpace, vec![]);
    assert_eq!(
        eval_publish_gate(&check_from_manifest(&space)),
        PublishVerdict::HaltJidoka
    );
    assert!(matches!(
        validate_manifest(&space),
        Err(PublishError::InvalidManifest(_))
    ));
}

#[test]
fn invalid_artifact_path_or_uppercase_digest_rejected() {
    let bad_path = base_manifest(
        HubRepoKind::Model,
        vec![ArtifactEntry {
            rel_path: PathBuf::from("../escape.apr"),
            format: ArtifactFormat::AprCanonical,
            size_bytes: 16,
            sha256: HEX64.to_string(),
            blake3: HEX64.to_string(),
            min_vram_mib: None,
            calibrated_from_bf16: true,
        }],
    );
    assert!(matches!(
        validate_manifest(&bad_path),
        Err(PublishError::InvalidManifest(_))
    ));

    let upper_hex = base_manifest(
        HubRepoKind::Model,
        vec![ArtifactEntry {
            rel_path: PathBuf::from("model.apr"),
            format: ArtifactFormat::AprCanonical,
            size_bytes: 16,
            sha256: HEX64.to_uppercase(),
            blake3: HEX64.to_string(),
            min_vram_mib: None,
            calibrated_from_bf16: true,
        }],
    );
    assert!(matches!(
        validate_manifest(&upper_hex),
        Err(PublishError::InvalidManifest(_))
    ));
}

#[cfg(unix)]
#[test]
fn check_no_python_loaders_rejects_symlinks_without_cycle_overflow() {
    let dir = tempfile::tempdir().expect("tempdir");
    let loop_link = dir.path().join("self_loop");
    std::os::unix::fs::symlink(dir.path(), &loop_link).expect("create symlink");
    let err = check_no_python_loaders(dir.path()).expect_err("symlink cycle must be rejected");
    assert!(matches!(err, PublishError::InvalidManifest(_)));
}
