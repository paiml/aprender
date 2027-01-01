//! Falsification tests for Gate 0 hardening (dual-format parity, SPDX, hygiene, download-back).

use super::*;
use crate::publish_sovereign::{
    ArtifactEntry, ArtifactFormat, HubRepoKind, LicensePolicy, PublishManifest, ReceiptBundle,
    VerifiedMetric, PUBLISH_MANIFEST_SCHEMA,
};
use std::fs;
use std::path::PathBuf;

const HEX64_A: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const HEX64_B: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
const GIT40_A: &str = "1111111111111111111111111111111111111111";
const GIT40_B: &str = "2222222222222222222222222222222222222222";

fn sample_dual_parity() -> DualFormatParityReceipt {
    DualFormatParityReceipt {
        checkpoint_sha256: HEX64_A.to_string(),
        converter_version: "aprender-0.84.0".to_string(),
        tokenizer_sha256: HEX64_A.to_string(),
        config_sha256: HEX64_A.to_string(),
        apr_rel_path: PathBuf::from("model.apr"),
        gguf_rel_path: PathBuf::from("model-q4_k_m.gguf"),
        max_logit_abs_diff: 0.015,
        max_allowed_logit_diff: 0.05,
        top1_agreement: 0.992,
        min_top1_agreement: 0.98,
        nan_or_inf_count: 0,
        apr_eval_receipt_blake3: HEX64_B.to_string(),
        gguf_eval_receipt_blake3: HEX64_B.to_string(),
    }
}

fn dual_manifest() -> PublishManifest {
    PublishManifest {
        schema: PUBLISH_MANIFEST_SCHEMA.to_string(),
        repo_id: "paiml/test-dual-model".to_string(),
        repo_kind: HubRepoKind::Model,
        license: LicensePolicy::Apache20,
        crate_version_tag: "v0.84.0".to_string(),
        git_sha: GIT40_A.to_string(),
        pipeline_tag: Some("text-generation".to_string()),
        base_model: Some("Qwen/Qwen2.5-Coder-7B".to_string()),
        dataset_repos: vec!["paiml/eval-bench".to_string()],
        artifacts: vec![
            ArtifactEntry {
                rel_path: PathBuf::from("model.apr"),
                format: ArtifactFormat::AprCanonical,
                size_bytes: 1024,
                sha256: HEX64_A.to_string(),
                blake3: HEX64_B.to_string(),
                min_vram_mib: Some(4096),
                calibrated_from_bf16: true,
            },
            ArtifactEntry {
                rel_path: PathBuf::from("model-q4_k_m.gguf"),
                format: ArtifactFormat::GgufQuant,
                size_bytes: 512,
                sha256: HEX64_B.to_string(),
                blake3: HEX64_A.to_string(),
                min_vram_mib: Some(4096),
                calibrated_from_bf16: true,
            },
        ],
        receipts: ReceiptBundle {
            pv_contracts_passed: vec!["PV-PUB-001".to_string()],
            pv_contracts_failed: vec![],
            skipped_ground_truth_tests: 0,
            lean4_zero_sorry_verified: true,
            silence_hallucination_count: 0,
            metrics: vec![VerifiedMetric {
                benchmark_name: "EVAL-001".to_string(),
                dataset_repo_id: "paiml/eval-bench".to_string(),
                metric_name: "pass@1".to_string(),
                value: 0.82,
                receipt_blake3: HEX64_B.to_string(),
            }],
        },
        dual_format_parity: Some(sample_dual_parity()),
        spdx_provenance: Some(SpdxProvenance {
            base_model_spdx: Some("Apache-2.0".to_string()),
            training_shards: vec![TrainingShardLicense {
                shard_id: "paiml/shard-a".to_string(),
                spdx_id: "MIT".to_string(),
                attribution_required: true,
            }],
        }),
    }
}

#[test]
fn dual_format_parity_accepts_valid_and_rejects_missing_nan_and_drift() {
    let valid = dual_manifest();
    validate_dual_format_parity(&valid).expect("valid dual-format manifest must pass");

    let mut missing = dual_manifest();
    missing.dual_format_parity = None;
    assert!(matches!(
        validate_dual_format_parity(&missing),
        Err(PublishError::DualFormatParityFailed(_))
    ));

    let mut nan_logits = dual_manifest();
    nan_logits
        .dual_format_parity
        .as_mut()
        .expect("p")
        .nan_or_inf_count = 1;
    assert!(matches!(
        validate_dual_format_parity(&nan_logits),
        Err(PublishError::DualFormatParityFailed(_))
    ));

    let mut drifted = dual_manifest();
    drifted
        .dual_format_parity
        .as_mut()
        .expect("p")
        .max_logit_abs_diff = 0.08;
    assert!(matches!(
        validate_dual_format_parity(&drifted),
        Err(PublishError::DualFormatParityFailed(_))
    ));

    let mut low_top1 = dual_manifest();
    low_top1
        .dual_format_parity
        .as_mut()
        .expect("p")
        .top1_agreement = 0.91;
    assert!(matches!(
        validate_dual_format_parity(&low_top1),
        Err(PublishError::DualFormatParityFailed(_))
    ));
}

#[test]
fn spdx_provenance_enforces_allowlist_and_license_notice_files() {
    let dir = tempfile::tempdir().expect("tempdir");
    let valid = dual_manifest();

    // Missing LICENSE fails closed
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &valid),
        Err(PublishError::SpdxPolicyRejected(_))
    ));
    fs::write(dir.path().join("LICENSE"), "Apache License 2.0\n").expect("license");

    // Missing NOTICE with base_model fails closed
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &valid),
        Err(PublishError::SpdxPolicyRejected(_))
    ));
    fs::write(dir.path().join("NOTICE"), "Upstream attribution\n").expect("notice");
    validate_spdx_provenance(dir.path(), &valid).expect("valid SPDX + LICENSE + NOTICE passes");

    // Copyleft shard rejected
    let mut copyleft = dual_manifest();
    copyleft
        .spdx_provenance
        .as_mut()
        .expect("spdx")
        .training_shards[0]
        .spdx_id = "GPL-3.0-only".to_string();
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &copyleft),
        Err(PublishError::SpdxPolicyRejected(_))
    ));

    // Non-commercial base model rejected
    let mut nc = dual_manifest();
    nc.spdx_provenance.as_mut().expect("spdx").base_model_spdx = Some("CC-BY-NC-4.0".to_string());
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &nc),
        Err(PublishError::SpdxPolicyRejected(_))
    ));
}

#[test]
fn hygiene_scanner_catches_hf_token_in_tokenizer_gguf_and_local_paths() {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"url":"https://example.org/home/docs","vocab":["hello"]}"#,
    )
    .expect("clean tokenizer");
    fs::write(
        dir.path().join("model-q4_k_m.gguf"),
        b"GGUF\x03\x00\x00\x00clean-header",
    )
    .expect("clean gguf");
    scan_bundle_hygiene(dir.path()).expect("clean bundle passes hygiene");

    // Plant HF token in tokenizer JSON (assembled so literal secret scanners ignore test source)
    let fake_hf = format!("{}AbCdEfGhIjKlMnOpQrStUvWx", "hf_");
    fs::write(
        dir.path().join("tokenizer.json"),
        format!(r#"{{"token":"{fake_hf}"}}"#),
    )
    .expect("plant hf token");
    let err = scan_bundle_hygiene(dir.path()).expect_err("must reject HF token");
    let PublishError::HygieneViolation(findings) = err else {
        panic!("expected HygieneViolation");
    };
    assert!(findings.iter().any(|f| f.contains("SECRET_HF_TOKEN")));
    assert!(!findings.iter().any(|f| f.contains(&fake_hf)));

    // Clean tokenizer, plant token in GGUF metadata header + local path in config
    fs::write(dir.path().join("tokenizer.json"), r#"{"ok":true}"#).expect("reset");
    let mut gguf_bytes = b"GGUF\x03\x00\x00\x00metadata.key=".to_vec();
    gguf_bytes.extend_from_slice(fake_hf.as_bytes());
    fs::write(dir.path().join("model-q4_k_m.gguf"), &gguf_bytes).expect("plant gguf");
    fs::write(
        dir.path().join("config.json"),
        r#"{"source_dir":"/home/builder/weights"}"#,
    )
    .expect("plant local path");
    let err2 = scan_bundle_hygiene(dir.path()).expect_err("must reject GGUF + local path");
    let PublishError::HygieneViolation(findings2) = err2 else {
        panic!("expected HygieneViolation");
    };
    assert!(findings2
        .iter()
        .any(|f| f.contains("model-q4_k_m.gguf: SECRET_HF_TOKEN")));
    assert!(findings2
        .iter()
        .any(|f| f.contains("config.json: LEAK_LOCAL_PATH")));
}

#[test]
fn download_back_verifies_rc_main_protection_and_lfs_oids() {
    let manifest = dual_manifest();
    let valid_rc = DownloadBackReceipt {
        hf_commit_sha: GIT40_B.to_string(),
        target_branch: PublishTargetBranch::Rc,
        main_sha_before: GIT40_A.to_string(),
        main_sha_after: GIT40_A.to_string(),
        tags_unchanged: true,
        eval_receipt_sha256: HEX64_A.to_string(),
        artifacts: vec![
            DownloadBackArtifact {
                rel_path: PathBuf::from("model.apr"),
                size_bytes: 1024,
                sha256: HEX64_A.to_string(),
                lfs_oid: HEX64_A.to_string(),
            },
            DownloadBackArtifact {
                rel_path: PathBuf::from("model-q4_k_m.gguf"),
                size_bytes: 512,
                sha256: HEX64_B.to_string(),
                lfs_oid: HEX64_B.to_string(),
            },
        ],
    };
    verify_download_back(&manifest, &valid_rc).expect("valid rc download-back passes");

    // RC upload mutating main SHA fails closed
    let mut rc_mutated_main = valid_rc.clone();
    rc_mutated_main.main_sha_after = GIT40_B.to_string();
    assert!(matches!(
        verify_download_back(&manifest, &rc_mutated_main),
        Err(PublishError::LineageMismatch(_))
    ));

    // Main promotion requires explicit YES approval quote
    let mut bad_main = valid_rc.clone();
    bad_main.target_branch = PublishTargetBranch::Main {
        promotion_receipt_sha256: HEX64_A.to_string(),
        approval_quote: "LGTM ship it".to_string(),
    };
    assert!(matches!(
        verify_download_back(&manifest, &bad_main),
        Err(PublishError::LineageMismatch(_))
    ));

    let mut good_main = valid_rc.clone();
    good_main.target_branch = PublishTargetBranch::Main {
        promotion_receipt_sha256: HEX64_A.to_string(),
        approval_quote: "YES test-dual-model v0.84.0".to_string(),
    };
    verify_download_back(&manifest, &good_main).expect("valid main promotion passes");

    // Mismatched LFS OID fails closed
    let mut bad_lfs = valid_rc;
    bad_lfs.artifacts[0].lfs_oid = HEX64_B.to_string();
    assert!(matches!(
        verify_download_back(&manifest, &bad_lfs),
        Err(PublishError::LineageMismatch(_))
    ));
}
