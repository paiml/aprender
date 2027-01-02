//! Falsification tests for Gate 0 hardening (dual-format parity, SPDX, hygiene, download-back).

use super::*;
use crate::format::v2::{AprV2Header, HEADER_SIZE_V2};
use crate::publish_sovereign::{
    ArtifactEntry, ArtifactFormat, HubRepoKind, LicensePolicy, PublishManifest, ReceiptBundle,
    VerifiedMetric, PUBLISH_MANIFEST_SCHEMA,
};
use std::fs;
use std::path::PathBuf;

const HEX64_A: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const HEX64_B: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
const HEX64_C: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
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
        apr_eval_receipt_blake3: HEX64_A.to_string(),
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

    // Distinct apr/gguf eval receipts required
    let mut dup_eval = dual_manifest();
    dup_eval
        .dual_format_parity
        .as_mut()
        .expect("p")
        .gguf_eval_receipt_blake3 = HEX64_A.to_string();
    assert!(matches!(
        validate_dual_format_parity(&dup_eval),
        Err(PublishError::DualFormatParityFailed(_))
    ));
}

#[test]
fn dual_format_parity_rejects_nan_inf_out_of_cap_and_mismatched_bundle_digests() {
    // NaN / Inf / out-of-cap bounds
    for (max_allowed, max_diff, min_top1, top1) in [
        (f64::NAN, 0.01, 0.95, 0.99),
        (f64::INFINITY, 0.01, 0.95, 0.99),
        (0.0, 0.0, 0.95, 0.99),
        (0.30, 0.01, 0.95, 0.99),
        (0.05, f64::NAN, 0.95, 0.99),
        (0.05, -0.01, 0.95, 0.99),
        (0.05, 0.01, f64::NAN, 0.99),
        (0.05, 0.01, 0.85, 0.99),
        (0.05, 0.01, 1.05, 0.99),
        (0.05, 0.01, 0.95, f64::INFINITY),
        (0.05, 0.01, 0.95, 1.01),
    ] {
        let mut m = dual_manifest();
        let p = m.dual_format_parity.as_mut().expect("p");
        p.max_allowed_logit_diff = max_allowed;
        p.max_logit_abs_diff = max_diff;
        p.min_top1_agreement = min_top1;
        p.top1_agreement = top1;
        assert!(
            matches!(
                validate_dual_format_parity(&m),
                Err(PublishError::DualFormatParityFailed(_))
            ),
            "expected failure for ({max_allowed}, {max_diff}, {min_top1}, {top1})"
        );
    }

    // Bind tokenizer.json and config.json SHA-256 when present in bundle dir
    let dir = tempfile::tempdir().expect("tempdir");
    fs::write(dir.path().join("tokenizer.json"), b"{}").expect("tokenizer");
    fs::write(dir.path().join("config.json"), b"{}").expect("config");
    let m = dual_manifest();
    validate_dual_format_parity_in_dir(dir.path(), &m, |_| Ok(HEX64_A.to_string()))
        .expect("matching tokenizer/config SHA-256 passes");
    assert!(matches!(
        validate_dual_format_parity_in_dir(dir.path(), &m, |_| Ok(HEX64_B.to_string())),
        Err(PublishError::DualFormatParityFailed(_))
    ));
}

#[test]
fn spdx_provenance_enforces_allowlist_base_model_requirement_and_license_notice_files() {
    let dir = tempfile::tempdir().expect("tempdir");
    let valid = dual_manifest();

    // base_model: Some(...) with spdx_provenance: None must fail closed
    let mut omitted_spdx = dual_manifest();
    omitted_spdx.spdx_provenance = None;
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &omitted_spdx),
        Err(PublishError::SpdxPolicyRejected(_))
    ));

    // Unknown fields in manifest JSON must be rejected by serde(deny_unknown_fields)
    let raw = valid.to_json_pretty().expect("json");
    let typo = raw.replace("\"spdx_provenance\"", "\"spdx_provenence\"");
    assert!(PublishManifest::from_json_str(&typo).is_err());

    // Missing LICENSE fails closed
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &valid),
        Err(PublishError::SpdxPolicyRejected(_))
    ));

    // 0-byte and whitespace-only LICENSE fail closed
    fs::write(dir.path().join("LICENSE"), "").expect("empty license");
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &valid),
        Err(PublishError::SpdxPolicyRejected(_))
    ));
    fs::write(dir.path().join("LICENSE"), "   \n\t \n").expect("ws license");
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &valid),
        Err(PublishError::SpdxPolicyRejected(_))
    ));
    fs::write(dir.path().join("LICENSE"), "Apache License 2.0\n").expect("license");

    // Missing, 0-byte, and whitespace-only NOTICE fail closed
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &valid),
        Err(PublishError::SpdxPolicyRejected(_))
    ));
    fs::write(dir.path().join("NOTICE"), "").expect("empty notice");
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &valid),
        Err(PublishError::SpdxPolicyRejected(_))
    ));
    fs::write(dir.path().join("NOTICE"), " \t\r\n ").expect("ws notice");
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

#[cfg(unix)]
#[test]
fn spdx_provenance_rejects_symlink_license_and_notice() {
    let dir = tempfile::tempdir().expect("tempdir");
    let valid = dual_manifest();
    let real_file = dir.path().join("real.txt");
    fs::write(&real_file, "Apache License 2.0\n").expect("real");

    std::os::unix::fs::symlink(&real_file, dir.path().join("LICENSE")).expect("symlink license");
    fs::write(dir.path().join("NOTICE"), "Attribution\n").expect("notice");
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &valid),
        Err(PublishError::SpdxPolicyRejected(_))
    ));

    fs::remove_file(dir.path().join("LICENSE")).expect("rm");
    fs::write(dir.path().join("LICENSE"), "Apache License 2.0\n").expect("license");
    fs::remove_file(dir.path().join("NOTICE")).expect("rm");
    std::os::unix::fs::symlink(&real_file, dir.path().join("NOTICE")).expect("symlink notice");
    assert!(matches!(
        validate_spdx_provenance(dir.path(), &valid),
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
fn hygiene_scanner_catches_github_aws_pem_json_escaped_paths_and_extended_formats() {
    // GitHub token prefixes (ghp_, gho_, ghs_, ghu_, ghr_, github_pat_)
    for prefix in ["ghp_", "gho_", "ghs_", "ghu_", "ghr_", "github_pat_"] {
        let dir = tempfile::tempdir().expect("tempdir");
        let tok = format!("{prefix}0123456789abcdef0123");
        fs::write(
            dir.path().join("notes.jsonl"),
            format!(r#"{{"k":"{tok}"}}"#),
        )
        .expect("write");
        let Err(PublishError::HygieneViolation(f)) = scan_bundle_hygiene(dir.path()) else {
            panic!("expected SECRET_GH_TOKEN for {prefix}");
        };
        assert!(f.iter().any(|x| x.contains("SECRET_GH_TOKEN")));
    }

    // AWS AKIA and ASIA keys in .env.local and .sh
    for (fname, prefix) in [(".env.local", "AKIA"), ("deploy.sh", "ASIA")] {
        let dir = tempfile::tempdir().expect("tempdir");
        let key = format!("{prefix}0123456789ABCDEF");
        fs::write(dir.path().join(fname), format!("AWS_KEY={key}\n")).expect("write");
        let Err(PublishError::HygieneViolation(f)) = scan_bundle_hygiene(dir.path()) else {
            panic!("expected SECRET_AWS_KEY for {prefix}");
        };
        assert!(f.iter().any(|x| x.contains("SECRET_AWS_KEY")));
    }

    // PEM private key in .pem / .key
    for fname in ["tls.pem", "signing.key"] {
        let dir = tempfile::tempdir().expect("tempdir");
        let pem = format!(
            "{}RSA {}\nMIIEowIBAAKCAQEA\n",
            "-----BEGIN ", "PRIVATE KEY-----"
        );
        fs::write(dir.path().join(fname), pem).expect("write");
        let Err(PublishError::HygieneViolation(f)) = scan_bundle_hygiene(dir.path()) else {
            panic!("expected SECRET_PRIVATE_KEY for {fname}");
        };
        assert!(f.iter().any(|x| x.contains("SECRET_PRIVATE_KEY")));
    }

    // JSON-escaped local paths (\/home\/, \/Users\/) in .log
    let dir = tempfile::tempdir().expect("tempdir");
    fs::write(
        dir.path().join("train.log"),
        r#"{"path":"\/home\/alice\/model","mac":"\/Users\/bob\/ckpt"}"#,
    )
    .expect("write");
    let Err(PublishError::HygieneViolation(f)) = scan_bundle_hygiene(dir.path()) else {
        panic!("expected LEAK_LOCAL_PATH for JSON-escaped path");
    };
    assert!(f.iter().any(|x| x.contains("LEAK_LOCAL_PATH")));
}

#[test]
fn hygiene_scanner_streams_chunk_boundary_gguf_safetensors_and_apr_headers() {
    let fake_hf = format!("{}AbCdEfGhIjKlMnOpQrStUvWx", "hf_");

    // 1. Secret straddling the 64 KiB chunk boundary in a text file
    let dir = tempfile::tempdir().expect("tempdir");
    let mut big_text = vec![b'a'; HYGIENE_CHUNK_BYTES - 8];
    big_text.push(b' ');
    big_text.extend_from_slice(fake_hf.as_bytes());
    big_text.extend_from_slice(&vec![b'b'; 1024]);
    fs::write(dir.path().join("tokenizer.json"), &big_text).expect("write big text");
    let Err(PublishError::HygieneViolation(f)) = scan_bundle_hygiene(dir.path()) else {
        panic!("expected boundary-straddling SECRET_HF_TOKEN");
    };
    assert!(f.iter().any(|x| x.contains("SECRET_HF_TOKEN")));

    // 2. Structured GGUF v3 header > 256 KiB (past old truncation limit) with secret at tail
    let dir_gguf = tempfile::tempdir().expect("tempdir");
    let mut gguf = Vec::new();
    gguf.extend_from_slice(b"GGUF");
    gguf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    gguf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
    gguf.extend_from_slice(&2u64.to_le_bytes()); // metadata_kv_count = 2
                                                 // KV 0: 300 KiB padding string
    let k0 = b"general.padding";
    gguf.extend_from_slice(&(k0.len() as u64).to_le_bytes());
    gguf.extend_from_slice(k0);
    gguf.extend_from_slice(&8u32.to_le_bytes()); // STRING
    let v0 = vec![b'x'; 300 * 1024];
    gguf.extend_from_slice(&(v0.len() as u64).to_le_bytes());
    gguf.extend_from_slice(&v0);
    // KV 1: secret past 300 KiB
    let k1 = b"general.source";
    gguf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
    gguf.extend_from_slice(k1);
    gguf.extend_from_slice(&8u32.to_le_bytes()); // STRING
    gguf.extend_from_slice(&(fake_hf.len() as u64).to_le_bytes());
    gguf.extend_from_slice(fake_hf.as_bytes());
    fs::write(dir_gguf.path().join("big.gguf"), &gguf).expect("write big gguf");
    let Err(PublishError::HygieneViolation(fg)) = scan_bundle_hygiene(dir_gguf.path()) else {
        panic!("expected GGUF >256KiB header SECRET_HF_TOKEN");
    };
    assert!(fg.iter().any(|x| x.contains("big.gguf: SECRET_HF_TOKEN")));

    // 3. SafeTensors JSON header with local path leak
    let dir_st = tempfile::tempdir().expect("tempdir");
    let st_hdr = br#"{"__metadata__":{"src":"/home/dev/secret"}}"#;
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&(st_hdr.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(st_hdr);
    st_bytes.extend_from_slice(&[0u8; 32]);
    fs::write(dir_st.path().join("model.safetensors"), &st_bytes).expect("write safetensors");
    let Err(PublishError::HygieneViolation(fst)) = scan_bundle_hygiene(dir_st.path()) else {
        panic!("expected safetensors LEAK_LOCAL_PATH");
    };
    assert!(fst
        .iter()
        .any(|x| x.contains("model.safetensors: LEAK_LOCAL_PATH")));

    // 4. APR v2 metadata header with secret token
    let dir_apr = tempfile::tempdir().expect("tempdir");
    let apr_meta = format!(r#"{{"token":"{fake_hf}"}}"#);
    let mut apr_hdr = AprV2Header::new();
    apr_hdr.metadata_offset = HEADER_SIZE_V2 as u64;
    apr_hdr.metadata_size = apr_meta.len() as u32;
    let mut apr_bytes = apr_hdr.to_bytes().to_vec();
    apr_bytes.extend_from_slice(apr_meta.as_bytes());
    fs::write(dir_apr.path().join("model.apr"), &apr_bytes).expect("write apr");
    let Err(PublishError::HygieneViolation(fapr)) = scan_bundle_hygiene(dir_apr.path()) else {
        panic!("expected apr SECRET_HF_TOKEN");
    };
    assert!(fapr
        .iter()
        .any(|x| x.contains("model.apr: SECRET_HF_TOKEN")));
}

#[cfg(unix)]
#[test]
fn hygiene_scanner_rejects_symlinks_in_subdirs_and_non_regular_fifo() {
    // Symlink inside subdirectory
    let dir = tempfile::tempdir().expect("tempdir");
    let sub = dir.path().join("nested");
    fs::create_dir_all(&sub).expect("mkdir");
    let target = dir.path().join("ok.txt");
    fs::write(&target, "clean").expect("write");
    std::os::unix::fs::symlink(&target, sub.join("link.txt")).expect("symlink");
    assert!(matches!(
        scan_bundle_hygiene(dir.path()),
        Err(PublishError::InvalidManifest(_))
    ));

    // Named pipe (FIFO) must be rejected immediately without hanging
    let fifo_dir = tempfile::tempdir().expect("tempdir");
    let fifo_path = fifo_dir.path().join("hang.json");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo_path)
        .status()
        .expect("mkfifo");
    assert!(status.success());
    assert!(matches!(
        scan_bundle_hygiene(fifo_dir.path()),
        Err(PublishError::InvalidManifest(_))
    ));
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

    // tags_unchanged: false fails on RC
    let mut rc_mutated_tags = valid_rc.clone();
    rc_mutated_tags.tags_unchanged = false;
    assert!(matches!(
        verify_download_back(&manifest, &rc_mutated_tags),
        Err(PublishError::LineageMismatch(_))
    ));

    // Main promotion requires main_sha_after == hf_commit_sha
    let mut main_unbound_sha = valid_rc.clone();
    main_unbound_sha.target_branch = PublishTargetBranch::Main {
        promotion_receipt_sha256: HEX64_B.to_string(),
        approval_quote: "YES test-dual-model v0.84.0".to_string(),
    };
    assert!(matches!(
        verify_download_back(&manifest, &main_unbound_sha),
        Err(PublishError::LineageMismatch(_))
    ));

    // Main promotion rejects unbound or replayed approval_quote
    for bad_quote in [
        "LGTM ship it",
        "YES x",
        "YES other-model v0.84.0",
        "YES test-dual-model v0.99.0",
    ] {
        let mut bad_main = valid_rc.clone();
        bad_main.main_sha_after = GIT40_B.to_string();
        bad_main.target_branch = PublishTargetBranch::Main {
            promotion_receipt_sha256: HEX64_B.to_string(),
            approval_quote: bad_quote.to_string(),
        };
        assert!(matches!(
            verify_download_back(&manifest, &bad_main),
            Err(PublishError::LineageMismatch(_))
        ));
    }

    // Valid Main promotion passes with short or full repo_id quote
    let mut good_main = valid_rc.clone();
    good_main.main_sha_after = GIT40_B.to_string();
    good_main.target_branch = PublishTargetBranch::Main {
        promotion_receipt_sha256: HEX64_B.to_string(),
        approval_quote: "YES test-dual-model v0.84.0".to_string(),
    };
    verify_download_back(&manifest, &good_main).expect("valid main promotion passes");

    let mut good_main_full = good_main.clone();
    good_main_full.target_branch = PublishTargetBranch::Main {
        promotion_receipt_sha256: HEX64_B.to_string(),
        approval_quote: "YES paiml/test-dual-model v0.84.0".to_string(),
    };
    verify_download_back(&manifest, &good_main_full).expect("valid full-repo main quote passes");

    // tags_unchanged: false fails on Main as well
    let mut main_mutated_tags = good_main;
    main_mutated_tags.tags_unchanged = false;
    assert!(matches!(
        verify_download_back(&manifest, &main_mutated_tags),
        Err(PublishError::LineageMismatch(_))
    ));

    // Mismatched LFS OID fails closed
    let mut bad_lfs = valid_rc;
    bad_lfs.artifacts[0].lfs_oid = HEX64_B.to_string();
    assert!(matches!(
        verify_download_back(&manifest, &bad_lfs),
        Err(PublishError::LineageMismatch(_))
    ));
}

#[test]
fn download_back_rejects_bad_shas_extra_missing_duplicate_and_size_mismatch_artifacts() {
    let manifest = dual_manifest();
    let base = DownloadBackReceipt {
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

    // Invalid and all-zero commit SHAs
    for bad_sha in ["0".repeat(40), "short".to_string(), "A".repeat(40)] {
        let mut r = base.clone();
        r.hf_commit_sha = bad_sha;
        assert!(matches!(
            verify_download_back(&manifest, &r),
            Err(PublishError::LineageMismatch(_))
        ));
    }

    // Duplicate artifact
    let mut dup = base.clone();
    dup.artifacts.push(base.artifacts[0].clone());
    assert!(matches!(
        verify_download_back(&manifest, &dup),
        Err(PublishError::LineageMismatch(_))
    ));

    // Missing artifact
    let mut missing = base.clone();
    missing.artifacts.pop();
    assert!(matches!(
        verify_download_back(&manifest, &missing),
        Err(PublishError::LineageMismatch(_))
    ));

    // Extra unmanifested artifact
    let mut extra = base.clone();
    extra.artifacts.push(DownloadBackArtifact {
        rel_path: PathBuf::from("rogue.bin"),
        size_bytes: 10,
        sha256: HEX64_C.to_string(),
        lfs_oid: HEX64_C.to_string(),
    });
    assert!(matches!(
        verify_download_back(&manifest, &extra),
        Err(PublishError::LineageMismatch(_))
    ));

    // Size mismatch
    let mut bad_size = base.clone();
    bad_size.artifacts[0].size_bytes = 9999;
    assert!(matches!(
        verify_download_back(&manifest, &bad_size),
        Err(PublishError::LineageMismatch(_))
    ));

    // Parse error preserves PV-PUB-004 prefix
    let parse_err = DownloadBackReceipt::from_json_str("{not json").expect_err("bad json");
    assert!(parse_err.to_string().contains("PV-PUB-004"));

    // verify_download_back_in_dir binds eval_receipt_sha256 to local receipt JSON
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(matches!(
        verify_download_back_in_dir(dir.path(), &manifest, &base, |_| Ok(HEX64_A.to_string())),
        Err(PublishError::LineageMismatch(_))
    ));
    fs::write(dir.path().join("eval.receipt.json"), br#"{"ok":true}"#).expect("eval");
    verify_download_back_in_dir(dir.path(), &manifest, &base, |_| Ok(HEX64_A.to_string()))
        .expect("bound eval receipt passes");
}
