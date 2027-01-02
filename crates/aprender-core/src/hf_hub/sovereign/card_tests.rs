//! Unit tests for deterministic receipt-backed Model Card rendering (`PV-PUB-002`).

use super::*;
use crate::publish_sovereign::{
    ArtifactEntry, ArtifactFormat, LicensePolicy, ReceiptBundle, VerifiedMetric,
    PUBLISH_MANIFEST_SCHEMA,
};
use std::path::PathBuf;

const HEX64: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn sample_asr_manifest() -> PublishManifest {
    PublishManifest {
        schema: PUBLISH_MANIFEST_SCHEMA.to_string(),
        repo_id: "paiml/wapr-moonshine-245m-rlvr".to_string(),
        repo_kind: HubRepoKind::Model,
        license: LicensePolicy::Apache20,
        crate_version_tag: "v0.85.0".to_string(),
        git_sha: "abc1234".to_string(),
        pipeline_tag: Some("automatic-speech-recognition".to_string()),
        base_model: Some("UsefulSensors/moonshine-base".to_string()),
        dataset_repos: vec!["paiml/wapr-speech-eval".to_string()],
        artifacts: vec![ArtifactEntry {
            rel_path: PathBuf::from("model.apr"),
            format: ArtifactFormat::AprCanonical,
            size_bytes: 1024,
            sha256: HEX64.to_string(),
            blake3: HEX64.to_string(),
            min_vram_mib: Some(2048),
            calibrated_from_bf16: true,
        }],
        receipts: ReceiptBundle {
            pv_contracts_passed: vec!["PV-PUB-001".to_string()],
            pv_contracts_failed: vec![],
            skipped_ground_truth_tests: 0,
            lean4_zero_sorry_verified: true,
            silence_hallucination_count: 0,
            metrics: vec![VerifiedMetric {
                benchmark_name: "VoiceCode: #1 | pipe".to_string(),
                dataset_repo_id: "paiml/wapr-speech-eval".to_string(),
                metric_name: "wer".to_string(),
                value: -0.0,
                receipt_blake3: HEX64.to_string(),
            }],
        },
        dual_format_parity: None,
        spdx_provenance: None,
    }
}

#[test]
fn card_uses_manifest_pipeline_tag_quotes_yaml_and_normalizes_neg_zero() {
    let manifest = sample_asr_manifest();
    let card = ModelCardRenderer::render_verified_card(&manifest).expect("render ASR card");
    assert!(card.contains("pipeline_tag: \"automatic-speech-recognition\""));
    assert!(card.contains("type: \"automatic-speech-recognition\""));
    assert!(card.contains("name: \"VoiceCode: #1 | pipe\""));
    assert!(card.contains("value: 0.000000"));
    assert!(!card.contains("-0.000000"));
    assert!(card.contains("VoiceCode: #1 \\| pipe"));
    verify_card_matches(&manifest, &card).expect("card must match itself");
}

#[test]
fn dataset_card_omits_pipeline_tag_and_model_index() {
    let mut manifest = sample_asr_manifest();
    manifest.repo_kind = HubRepoKind::Dataset;
    manifest.artifacts[0].format = ArtifactFormat::ParquetShard;
    manifest.artifacts[0].rel_path = PathBuf::from("train-00000.parquet");
    let card = ModelCardRenderer::render_verified_card(&manifest).expect("render dataset card");
    assert!(!card.contains("pipeline_tag:"));
    assert!(!card.contains("model-index:"));
}
