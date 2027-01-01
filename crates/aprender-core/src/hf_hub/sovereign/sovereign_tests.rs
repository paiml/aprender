//! Exhaustive Popperian falsification tests for APR-PUBLISH-001 (`PV-PUB-001`..`006`).

use super::*;
use std::fs;
use std::path::PathBuf;

const VALID_SHA256: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const VALID_BLAKE3: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

fn valid_model_manifest() -> PublishManifest {
    PublishManifest {
        schema: PUBLISH_MANIFEST_SCHEMA.to_string(),
        repo_id: "paiml/qwen3.5-9b-apr-code-rlvr".to_string(),
        repo_kind: HubRepoKind::Model,
        license: LicensePolicy::Apache20,
        crate_version_tag: "v0.85.0".to_string(),
        git_sha: "abc1234567890def".to_string(),
        pipeline_tag: Some("text-generation".to_string()),
        base_model: Some("Qwen/Qwen3.5-9B".to_string()),
        dataset_repos: vec![
            "paiml/ruchy-corpus".to_string(),
            "paiml/apr-code-eval".to_string(),
        ],
        artifacts: vec![
            ArtifactEntry {
                rel_path: PathBuf::from("model.apr"),
                format: ArtifactFormat::AprCanonical,
                size_bytes: 1_048_576,
                sha256: VALID_SHA256.to_string(),
                blake3: VALID_BLAKE3.to_string(),
                min_vram_mib: Some(8192),
                calibrated_from_bf16: true,
            },
            ArtifactEntry {
                rel_path: PathBuf::from("model-q4_k_m.gguf"),
                format: ArtifactFormat::GgufQuant,
                size_bytes: 524_288,
                sha256: VALID_SHA256.to_string(),
                blake3: VALID_BLAKE3.to_string(),
                min_vram_mib: Some(6144),
                calibrated_from_bf16: true,
            },
        ],
        receipts: ReceiptBundle {
            pv_contracts_passed: vec!["PV-PUB-001".to_string(), "PV-PUB-002".to_string()],
            pv_contracts_failed: vec![],
            skipped_ground_truth_tests: 0,
            lean4_zero_sorry_verified: true,
            silence_hallucination_count: 0,
            metrics: vec![VerifiedMetric {
                benchmark_name: "APR-CODE-EVAL-001".to_string(),
                dataset_repo_id: "paiml/apr-code-eval".to_string(),
                metric_name: "pass@1".to_string(),
                value: 0.7425,
                receipt_blake3: VALID_BLAKE3.to_string(),
            }],
        },
        dual_format_parity: Some(DualFormatParityReceipt {
            checkpoint_sha256: VALID_SHA256.to_string(),
            converter_version: "aprender-0.85.0".to_string(),
            tokenizer_sha256: VALID_SHA256.to_string(),
            config_sha256: VALID_SHA256.to_string(),
            apr_rel_path: PathBuf::from("model.apr"),
            gguf_rel_path: PathBuf::from("model-q4_k_m.gguf"),
            max_logit_abs_diff: 0.01,
            max_allowed_logit_diff: 0.05,
            top1_agreement: 0.995,
            min_top1_agreement: 0.98,
            nan_or_inf_count: 0,
            apr_eval_receipt_blake3: VALID_BLAKE3.to_string(),
            gguf_eval_receipt_blake3: VALID_BLAKE3.to_string(),
        }),
        spdx_provenance: None,
    }
}

#[test]
fn pv_pub_001_valid_manifest_passes_all_gates() {
    let manifest = valid_model_manifest();
    let check = validate_manifest(&manifest).expect("valid manifest must pass");
    assert_eq!(eval_publish_gate(&check), PublishVerdict::AllowUpload);
    assert_eq!(check.failed_pv_count, 0);
    assert_eq!(check.skipped_ground_truth_count, 0);
    assert_eq!(check.silence_hallucination_count, 0);
    assert!(check.lean_zero_sorry);
    assert!(check.has_canonical_apr);
    assert!(check.all_metrics_hashed);
    assert!(check.apache20_compliant);
    assert!(check.no_double_quant);
}

#[test]
fn pv_pub_001_rejects_failed_pv_skipped_tests_and_unverified_lean4() {
    let mut m_pv = valid_model_manifest();
    m_pv.receipts
        .pv_contracts_failed
        .push("PV-CODE-002".to_string());
    assert_eq!(
        validate_manifest(&m_pv),
        Err(PublishError::FailedPvContracts(vec![
            "PV-CODE-002".to_string()
        ]))
    );
    assert_eq!(
        eval_publish_gate(&check_from_manifest(&m_pv)),
        PublishVerdict::HaltJidoka
    );

    let mut m_skip = valid_model_manifest();
    m_skip.receipts.skipped_ground_truth_tests = 3;
    assert_eq!(
        validate_manifest(&m_skip),
        Err(PublishError::SkippedGroundTruthTests(3))
    );

    let mut m_lean = valid_model_manifest();
    m_lean.receipts.lean4_zero_sorry_verified = false;
    assert_eq!(
        validate_manifest(&m_lean),
        Err(PublishError::Lean4ZeroSorryUnverified)
    );

    let mut m_no_apr = valid_model_manifest();
    m_no_apr
        .artifacts
        .retain(|a| a.format != ArtifactFormat::AprCanonical);
    assert_eq!(
        validate_manifest(&m_no_apr),
        Err(PublishError::MissingCanonicalAprArtifact)
    );
}

#[test]
fn pv_pub_002_rejects_unhashed_metric_and_readme_byte_drift() {
    let mut m_unhashed = valid_model_manifest();
    m_unhashed.receipts.metrics[0].receipt_blake3 = "not-a-valid-blake3".to_string();
    assert_eq!(
        validate_manifest(&m_unhashed),
        Err(PublishError::UnverifiedMetric("pass@1".to_string()))
    );

    let mut m_zero_hash = valid_model_manifest();
    m_zero_hash.receipts.metrics[0].receipt_blake3 = "0".repeat(64);
    assert_eq!(
        validate_manifest(&m_zero_hash),
        Err(PublishError::UnverifiedMetric("pass@1".to_string()))
    );

    let mut m_nan = valid_model_manifest();
    m_nan.receipts.metrics[0].value = f64::NAN;
    assert_eq!(
        validate_manifest(&m_nan),
        Err(PublishError::UnverifiedMetric("pass@1".to_string()))
    );

    let manifest = valid_model_manifest();
    let card = ModelCardRenderer::render_verified_card(&manifest).expect("render card");
    assert!(card.contains("license: apache-2.0"));
    assert!(card.contains("value: 0.742500"));
    assert!(card.contains(VALID_BLAKE3));
    verify_card_matches(&manifest, &card).expect("exact card must match");

    let hand_edited = card.replacen("0.742500", "0.992500", 1);
    assert_eq!(
        verify_card_matches(&manifest, &hand_edited),
        Err(PublishError::CardDriftDetected)
    );
}

#[test]
fn pv_pub_003_rejects_double_quantized_gguf_artifact() {
    let mut manifest = valid_model_manifest();
    manifest.artifacts[1].calibrated_from_bf16 = false;
    assert_eq!(
        validate_manifest(&manifest),
        Err(PublishError::DoubleQuantizationForbidden(PathBuf::from(
            "model-q4_k_m.gguf"
        )))
    );
}

#[test]
fn pv_pub_004_rejects_hash_mismatch_and_mutable_tag() {
    let valid_pin = HubReleasePin {
        expected_model_hash: VALID_SHA256.to_string(),
        uploaded_apr_hash: VALID_SHA256.to_string(),
        receipt_model_hash: VALID_SHA256.to_string(),
        tag_immutable: true,
    };
    assert!(lineage_consistent(&valid_pin));
    verify_lineage_pin(&valid_pin).expect("valid pin must pass");

    let placeholder_pin = HubReleasePin {
        expected_model_hash: "placeholder".to_string(),
        uploaded_apr_hash: "placeholder".to_string(),
        receipt_model_hash: "placeholder".to_string(),
        tag_immutable: true,
    };
    assert!(!lineage_consistent(&placeholder_pin));
    assert!(matches!(
        verify_lineage_pin(&placeholder_pin),
        Err(PublishError::LineageMismatch(_))
    ));

    let bad_upload = HubReleasePin {
        uploaded_apr_hash: VALID_BLAKE3.to_string(),
        ..valid_pin.clone()
    };
    assert!(!lineage_consistent(&bad_upload));
    assert!(matches!(
        verify_lineage_pin(&bad_upload),
        Err(PublishError::LineageMismatch(_))
    ));

    let mutable_tag = HubReleasePin {
        tag_immutable: false,
        ..valid_pin
    };
    assert!(!lineage_consistent(&mutable_tag));
    assert!(matches!(
        verify_lineage_pin(&mutable_tag),
        Err(PublishError::LineageMismatch(_))
    ));
}

#[test]
fn pv_pub_005_rejects_non_apache_license_and_python_loader_scripts() {
    let mut manifest = valid_model_manifest();
    manifest.license = LicensePolicy::MitInherited;
    assert_eq!(
        validate_manifest(&manifest),
        Err(PublishError::NonApacheLicenseRejected)
    );
    manifest.license = LicensePolicy::Other;
    assert_eq!(
        validate_manifest(&manifest),
        Err(PublishError::NonApacheLicenseRejected)
    );

    let dir = tempfile::tempdir().expect("tempdir");
    fs::write(dir.path().join("train-00000.parquet"), b"PAR1").expect("write parquet");
    check_no_python_loaders(dir.path()).expect("parquet-only dir must pass");

    let nested = dir.path().join("scripts");
    fs::create_dir_all(&nested).expect("mkdir");
    let py_file = nested.join("dataset_loader.py");
    fs::write(&py_file, b"import datasets\n").expect("write py");
    assert_eq!(
        check_no_python_loaders(dir.path()),
        Err(PublishError::PythonLoaderScriptForbidden(py_file))
    );
}

#[test]
fn pv_pub_006_refuses_network_without_allow_network_flag() {
    assert_eq!(
        enforce_network_policy(false, true),
        Err(PublishError::NetworkDisallowed)
    );
    assert!(matches!(
        enforce_network_policy(true, false),
        Err(PublishError::HubTransport(_))
    ));
    enforce_network_policy(true, true).expect("network + token must succeed");
}

#[test]
fn ledger_and_leaderboard_packers_emit_valid_json_and_reject_empty_quants() {
    let mut manifest = valid_model_manifest();
    let json = manifest.to_json_pretty().expect("manifest json");
    let roundtrip = PublishManifest::from_json_str(&json).expect("manifest roundtrip");
    assert_eq!(roundtrip, manifest);

    let ledger = PublishLedgerRecord::from_manifest(&manifest, "dry-run", true);
    let ledger_json = ledger.to_json_pretty().expect("ledger json");
    assert!(ledger_json.contains("\"apr-publish-ledger/v1\""));
    assert!(ledger_json.contains("\"dry_run\": true"));

    let asr_pr =
        LeaderboardSubmissionPacker::pack_open_asr_pr_entry(&manifest).expect("pack open asr");
    assert!(asr_pr.contains("\"model_id\": \"paiml/qwen3.5-9b-apr-code-rlvr\""));

    let llm_quants = LeaderboardSubmissionPacker::pack_local_llm_quant_manifest(&manifest)
        .expect("pack local llm quants");
    assert!(llm_quants.contains("model-q4_k_m.gguf"));

    manifest
        .artifacts
        .retain(|a| a.format != ArtifactFormat::GgufQuant);
    manifest.dual_format_parity = None;
    assert!(matches!(
        LeaderboardSubmissionPacker::pack_local_llm_quant_manifest(&manifest),
        Err(PublishError::InvalidManifest(_))
    ));
}
