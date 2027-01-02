//! CLI tests for `apr publish {check, card, push, dataset}` (APR-PUBLISH-001).

use super::*;
use aprender::publish_sovereign::{
    ArtifactEntry, ArtifactFormat, HubRepoKind, LicensePolicy, ReceiptBundle, VerifiedMetric,
    PUBLISH_MANIFEST_SCHEMA,
};
use clap::Parser;
use std::path::PathBuf;

fn write_bundle_fixture(dir: &Path, kind: HubRepoKind, repo_id: &str) -> PublishManifest {
    let (filename, format, bytes): (&str, ArtifactFormat, &[u8]) = match kind {
        HubRepoKind::Model => (
            "model.apr",
            ArtifactFormat::AprCanonical,
            b"APR2_PAYLOAD_V1",
        ),
        HubRepoKind::Dataset => (
            "train-00000.parquet",
            ArtifactFormat::ParquetShard,
            b"PAR1_SHARD_DATA",
        ),
        HubRepoKind::StaticSpace => (
            "index.html",
            ArtifactFormat::WasmStaticBundle,
            b"<!doctype html>",
        ),
    };
    let artifact_path = dir.join(filename);
    fs::write(&artifact_path, bytes).expect("write artifact");
    let (size_bytes, sha256, blake3) = hash_file_streaming(&artifact_path).expect("hash artifact");

    let receipt_path = dir.join("eval.receipt.json");
    fs::write(
        &receipt_path,
        br#"{"benchmark":"APR-CODE-EVAL-001","dataset":"paiml/apr-code-eval","metric":"pass@1","value":0.75}"#,
    )
    .expect("write local receipt json");
    let (_, _, receipt_blake3) = hash_file_streaming(&receipt_path).expect("hash local receipt");

    let manifest = PublishManifest {
        schema: PUBLISH_MANIFEST_SCHEMA.to_string(),
        repo_id: repo_id.to_string(),
        repo_kind: kind,
        license: LicensePolicy::Apache20,
        crate_version_tag: "v0.85.0".to_string(),
        git_sha: "deadbeef1234".to_string(),
        pipeline_tag: Some("text-generation".to_string()),
        base_model: None,
        dataset_repos: vec![],
        artifacts: vec![ArtifactEntry {
            rel_path: PathBuf::from(filename),
            format,
            size_bytes,
            sha256,
            blake3,
            min_vram_mib: Some(4096),
            calibrated_from_bf16: true,
        }],
        receipts: ReceiptBundle {
            pv_contracts_passed: vec!["PV-PUB-001".to_string()],
            pv_contracts_failed: vec![],
            skipped_ground_truth_tests: 0,
            lean4_zero_sorry_verified: true,
            silence_hallucination_count: 0,
            metrics: vec![VerifiedMetric {
                benchmark_name: "APR-CODE-EVAL-001".to_string(),
                dataset_repo_id: "paiml/apr-code-eval".to_string(),
                metric_name: "pass@1".to_string(),
                value: 0.75,
                receipt_blake3,
            }],
        },
        dual_format_parity: None,
        spdx_provenance: None,
    };
    fs::write(
        dir.join("provenance.receipt.json"),
        manifest.to_json_pretty().expect("json"),
    )
    .expect("write manifest");
    manifest
}

fn parse_cli(args: Vec<&'static str>) -> Result<crate::Cli, clap::error::Error> {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || crate::Cli::try_parse_from(args))
        .expect("spawn thread")
        .join()
        .expect("join thread")
}

#[test]
fn publish_sovereign_check_card_and_tampered_artifact_detection() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_bundle_fixture(dir.path(), HubRepoKind::Model, "paiml/test-model");

    let readme = dir.path().join("README.md");
    run_card(dir.path(), &readme, false).expect("card generation must succeed");
    assert!(readme.exists());

    run_check(dir.path(), Some("PV-PUB-001"), true).expect("check must pass");
    let bad = run_check(dir.path(), Some("PV-UNKNOWN-999"), false)
        .expect_err("unknown contract must fail loudly");
    assert!(bad.to_string().contains("unknown --contract"));

    // Tamper artifact bytes -> PV-PUB-004 lineage mismatch
    fs::write(dir.path().join("model.apr"), b"TAMPERED_BYTES!").expect("tamper");
    let err = run_check(dir.path(), None, false).expect_err("tampered artifact must fail");
    assert!(err.to_string().contains("PV-PUB-004"));
}

#[test]
fn publish_sovereign_check_honors_contract_filter_and_requires_readme_for_pv_pub_002() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_bundle_fixture(dir.path(), HubRepoKind::Model, "paiml/test-model");

    // Without README.md: full check and PV-PUB-002 MUST fail closed
    let full_err = run_check(dir.path(), None, false)
        .expect_err("full check must fail closed when README.md is missing");
    assert!(full_err.to_string().contains("PV-PUB-002"));

    let pv2_err = run_check(dir.path(), Some("PV-PUB-002"), false)
        .expect_err("PV-PUB-002 must fail closed when README.md is missing");
    assert!(pv2_err.to_string().contains("PV-PUB-002"));

    // Contract filter honored: PV-PUB-001, PV-PUB-003, PV-PUB-004, PV-PUB-005, PV-PUB-006 pass
    for c in [
        "PV-PUB-001",
        "PV-PUB-003",
        "PV-PUB-004",
        "PV-PUB-005",
        "PV-PUB-006",
    ] {
        run_check(dir.path(), Some(c), false)
            .unwrap_or_else(|e| panic!("contract {c} should pass without README.md: {e}"));
    }

    // Generate verified README.md -> full check and PV-PUB-002 now pass
    run_card(dir.path(), &dir.path().join("README.md"), false).expect("render card");
    run_check(dir.path(), Some("PV-PUB-002"), false).expect("PV-PUB-002 passes with README");
    run_check(dir.path(), None, false).expect("full check passes with README");

    // Add Python loader -> PV-PUB-005 fails, while PV-PUB-003 still passes (filter honored)
    fs::write(dir.path().join("hack.py"), b"print(1)\n").expect("write py");
    let pv5_err =
        run_check(dir.path(), Some("PV-PUB-005"), false).expect_err("PV-PUB-005 must reject .py");
    assert!(pv5_err.to_string().contains("PV-PUB-005"));
    run_check(dir.path(), Some("PV-PUB-003"), false)
        .expect("PV-PUB-003 filter must ignore unrelated .py file");
}

#[test]
fn publish_sovereign_pv_pub_002_rejects_unbacked_and_zero_receipt_digests() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut manifest = write_bundle_fixture(dir.path(), HubRepoKind::Model, "paiml/test-model");
    run_card(dir.path(), &dir.path().join("README.md"), false).expect("render card");

    // Remove the local receipt JSON file -> PV-PUB-002 must reject the unbacked 64-hex digest
    fs::remove_file(dir.path().join("eval.receipt.json")).expect("remove local receipt");
    let unbacked_err = run_check(dir.path(), Some("PV-PUB-002"), false)
        .expect_err("unbacked 64-hex digest must fail PV-PUB-002");
    assert!(unbacked_err.to_string().contains("PV-PUB-002"));

    // Restore receipt JSON with tampered bytes -> BLAKE3 mismatch halts PV-PUB-002
    fs::write(
        dir.path().join("eval.receipt.json"),
        br#"{"benchmark":"APR-CODE-EVAL-001","metric":"pass@1","value":0.99}"#,
    )
    .expect("write tampered receipt");
    let mismatch_err = run_check(dir.path(), Some("PV-PUB-002"), false)
        .expect_err("tampered local receipt JSON must fail PV-PUB-002");
    assert!(mismatch_err.to_string().contains("PV-PUB-002"));

    // All-zero 64-hex digest (0x64) must fail PV-PUB-002 on card & check
    manifest.receipts.metrics[0].receipt_blake3 = "0".repeat(64);
    fs::write(
        dir.path().join("provenance.receipt.json"),
        manifest.to_json_pretty().expect("json"),
    )
    .expect("write zero-digest manifest");
    let zero_err = run_card(dir.path(), &dir.path().join("README.md"), false)
        .expect_err("all-zero 64-hex digest must be rejected");
    assert!(zero_err.to_string().contains("PV-PUB-002"));
}

#[test]
fn publish_sovereign_silence_hallucination_count_halts_pv_pub_001() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut manifest = write_bundle_fixture(dir.path(), HubRepoKind::Model, "paiml/test-model");
    manifest.receipts.silence_hallucination_count = 1;
    fs::write(
        dir.path().join("provenance.receipt.json"),
        manifest.to_json_pretty().expect("json"),
    )
    .expect("write manifest");

    let err = run_check(dir.path(), Some("PV-PUB-001"), false)
        .expect_err("non-zero silence_hallucination_count must halt PV-PUB-001");
    assert!(err.to_string().contains("silence hallucination"));
}

#[test]
fn publish_sovereign_push_enforces_readme_repo_kind_and_fail_closed_network() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_bundle_fixture(dir.path(), HubRepoKind::Model, "paiml/test-model");

    // Missing README.md must halt PV-PUB-002
    let no_readme = run_push(dir.path(), "paiml/test-model", "v0.85.0", false, false)
        .expect_err("missing README must fail");
    assert!(no_readme.to_string().contains("PV-PUB-002"));

    // Invalid repo IDs must be rejected
    for bad_repo in ["/", "org/", "/repo", "../a", "org/bad repo"] {
        assert!(run_push(dir.path(), bad_repo, "v0.85.0", false, false).is_err());
    }

    // Generate verified README.md -> offline dry-run succeeds
    run_card(dir.path(), &dir.path().join("README.md"), false).expect("render card");
    run_push(dir.path(), "paiml/test-model", "v0.85.0", false, true)
        .expect("offline dry-run push must succeed");
    let ledger = fs::read_to_string(dir.path().join("publish-ledger.json")).expect("read ledger");
    assert!(ledger.contains("\"dry_run\": true"));

    // --allow-network must fail closed (never forge dry_run: false ledger)
    fs::remove_file(dir.path().join("publish-ledger.json")).expect("remove ledger");
    let net_err = run_push(dir.path(), "paiml/test-model", "v0.85.0", true, false)
        .expect_err("allow-network must fail closed in Track 0");
    assert!(!dir.path().join("publish-ledger.json").exists());
    assert!(net_err.to_string().contains("hub transport error"));

    // Dataset manifest must be rejected by run_push
    let ds_dir = tempfile::tempdir().expect("tempdir");
    write_bundle_fixture(ds_dir.path(), HubRepoKind::Dataset, "paiml/test-ds");
    run_card(ds_dir.path(), &ds_dir.path().join("README.md"), false).expect("render ds card");
    let kind_err = run_push(ds_dir.path(), "paiml/test-ds", "v0.85.0", false, false)
        .expect_err("Dataset manifest must be rejected by push");
    assert!(kind_err.to_string().contains("apr publish dataset"));
}

#[test]
fn publish_sovereign_dataset_enforces_readme_and_rejects_python_loader() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_bundle_fixture(dir.path(), HubRepoKind::Dataset, "paiml/test-dataset");

    // Missing README.md must halt PV-PUB-002
    assert!(run_dataset(dir.path(), "paiml/test-dataset", "v0.85.0", false, false).is_err());

    run_card(dir.path(), &dir.path().join("README.md"), false).expect("render ds card");
    run_dataset(dir.path(), "paiml/test-dataset", "v0.85.0", false, false)
        .expect("clean dataset must pass");

    fs::write(dir.path().join("loader.py"), b"print('nope')\n").expect("write py");
    let err = run_dataset(dir.path(), "paiml/test-dataset", "v0.85.0", false, false)
        .expect_err("python loader must be rejected");
    assert!(err.to_string().contains("PV-PUB-005"));
}

#[test]
fn publish_sovereign_cli_parse_subcommands_and_rejects_legacy_flag_mix() {
    let legacy = parse_cli(vec!["apr", "publish", "./models", "org/repo", "--dry-run"])
        .expect("legacy publish must parse");
    assert!(matches!(
        *legacy.command,
        crate::Commands::Extended(crate::ExtendedCommands::Tools(
            crate::ToolCommands::Publish {
                action: None,
                directory: Some(_),
                repo_id: Some(_),
                dry_run: true,
                ..
            }
        ))
    ));

    let check = parse_cli(vec![
        "apr",
        "publish",
        "check",
        "--dir",
        "./bundle",
        "--contract",
        "PV-PUB-001",
    ])
    .expect("publish check must parse");
    assert!(matches!(
        *check.command,
        crate::Commands::Extended(crate::ExtendedCommands::Tools(
            crate::ToolCommands::Publish {
                action: Some(crate::PublishSovereignCommands::Check { .. }),
                ..
            }
        ))
    ));

    let card = parse_cli(vec![
        "apr",
        "publish",
        "card",
        "--dir",
        "./bundle",
        "--out",
        "README.md",
    ])
    .expect("publish card must parse");
    assert!(matches!(
        *card.command,
        crate::Commands::Extended(crate::ExtendedCommands::Tools(
            crate::ToolCommands::Publish {
                action: Some(crate::PublishSovereignCommands::Card { .. }),
                ..
            }
        ))
    ));

    let push = parse_cli(vec![
        "apr",
        "publish",
        "push",
        "--dir",
        "./bundle",
        "--repo",
        "paiml/test",
        "--tag",
        "v0.85.0",
    ])
    .expect("publish push must parse");
    assert!(matches!(
        *push.command,
        crate::Commands::Extended(crate::ExtendedCommands::Tools(
            crate::ToolCommands::Publish {
                action: Some(crate::PublishSovereignCommands::Push {
                    allow_network: false,
                    ..
                }),
                ..
            }
        ))
    ));

    let dataset = parse_cli(vec![
        "apr", "publish", "dataset", "--dir", "./ds", "--repo", "paiml/ds", "--tag", "v0.85.0",
    ])
    .expect("publish dataset must parse");
    assert!(matches!(
        *dataset.command,
        crate::Commands::Extended(crate::ExtendedCommands::Tools(
            crate::ToolCommands::Publish {
                action: Some(crate::PublishSovereignCommands::Dataset {
                    allow_network: false,
                    ..
                }),
                ..
            }
        ))
    ));

    let conflict = parse_cli(vec![
        "apr",
        "publish",
        "--dry-run",
        "push",
        "--dir",
        "./bundle",
        "--repo",
        "paiml/test",
        "--tag",
        "v0.85.0",
        "--allow-network",
    ]);
    assert!(
        conflict.is_err(),
        "mixing legacy --dry-run with sovereign subcommand must be rejected"
    );
}

#[test]
fn publish_sovereign_gate0_hardening_rejects_hygiene_spdx_and_bad_download_back() {
    use aprender::publish_sovereign::{
        DownloadBackArtifact, DownloadBackReceipt, PublishTargetBranch, SpdxProvenance,
        TrainingShardLicense,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let mut manifest = write_bundle_fixture(dir.path(), HubRepoKind::Model, "paiml/hardened");
    manifest.base_model = Some("Qwen/Qwen2.5-Coder-7B".to_string());
    manifest.spdx_provenance = Some(SpdxProvenance {
        base_model_spdx: Some("Apache-2.0".to_string()),
        training_shards: vec![TrainingShardLicense {
            shard_id: "paiml/shard-1".to_string(),
            spdx_id: "MIT".to_string(),
            attribution_required: true,
        }],
    });
    fs::write(
        dir.path().join("provenance.receipt.json"),
        manifest.to_json_pretty().expect("json"),
    )
    .expect("rewrite manifest");
    run_card(dir.path(), &dir.path().join("README.md"), false).expect("card");

    // Missing LICENSE/NOTICE fails PV-PUB-005
    let spdx_err = run_check(dir.path(), Some("PV-PUB-005"), false)
        .expect_err("missing LICENSE/NOTICE must fail");
    assert!(spdx_err.to_string().contains("PV-PUB-005"));

    fs::write(dir.path().join("LICENSE"), "Apache-2.0\n").expect("license");
    fs::write(dir.path().join("NOTICE"), "Attribution\n").expect("notice");
    run_check(dir.path(), None, false).expect("full check passes with LICENSE + NOTICE");

    // Plant secret token in tokenizer.json -> PV-PUB-005 hygiene halt
    let fake_tok = format!("{}AbCdEfGhIjKlMnOpQrStUvWx", "hf_");
    fs::write(
        dir.path().join("tokenizer.json"),
        format!(r#"{{"secret":"{fake_tok}"}}"#),
    )
    .expect("plant secret");
    let hyg_err =
        run_check(dir.path(), Some("PV-PUB-005"), false).expect_err("secret leak must fail");
    assert!(hyg_err.to_string().contains("SECRET_HF_TOKEN"));
    fs::remove_file(dir.path().join("tokenizer.json")).expect("clean secret");

    // Plant bad download-back receipt (rc mutating main) -> PV-PUB-004 halt
    let eval_sha256 = hash_file_sha256(&dir.path().join("eval.receipt.json")).expect("eval sha256");
    let bad_dl = DownloadBackReceipt {
        hf_commit_sha: "2222222222222222222222222222222222222222".to_string(),
        target_branch: PublishTargetBranch::Rc,
        main_sha_before: "1111111111111111111111111111111111111111".to_string(),
        main_sha_after: "2222222222222222222222222222222222222222".to_string(),
        tags_unchanged: true,
        eval_receipt_sha256: eval_sha256,
        artifacts: vec![DownloadBackArtifact {
            rel_path: PathBuf::from("model.apr"),
            size_bytes: manifest.artifacts[0].size_bytes,
            sha256: manifest.artifacts[0].sha256.clone(),
            lfs_oid: manifest.artifacts[0].sha256.clone(),
        }],
    };
    fs::write(
        dir.path().join("download-back.receipt.json"),
        serde_json::to_string_pretty(&bad_dl).expect("dl json"),
    )
    .expect("write bad download-back");
    let dl_err = run_check(dir.path(), Some("PV-PUB-004"), false)
        .expect_err("rc mutating main must fail PV-PUB-004");
    assert!(dl_err.to_string().contains("PV-PUB-004"));

    // Malformed download-back JSON preserves PV-PUB-004 prefix
    fs::write(dir.path().join("download-back.receipt.json"), "{bad json").expect("bad json");
    let bad_json_err = run_check(dir.path(), Some("PV-PUB-004"), false)
        .expect_err("malformed download-back JSON must fail PV-PUB-004");
    assert!(bad_json_err.to_string().contains("PV-PUB-004"));

    // Directory in place of download-back.receipt.json fails closed
    fs::remove_file(dir.path().join("download-back.receipt.json")).expect("rm");
    fs::create_dir(dir.path().join("download-back.receipt.json")).expect("mkdir");
    let dir_err = run_check(dir.path(), Some("PV-PUB-004"), false)
        .expect_err("directory download-back.receipt.json must fail closed");
    assert!(dir_err.to_string().contains("PV-PUB-004"));
    fs::remove_dir(dir.path().join("download-back.receipt.json")).expect("rmdir");

    // Fix download-back receipt -> full check PASS
    let mut good_dl = bad_dl;
    good_dl.main_sha_after = good_dl.main_sha_before.clone();
    fs::write(
        dir.path().join("download-back.receipt.json"),
        serde_json::to_string_pretty(&good_dl).expect("dl json"),
    )
    .expect("write good download-back");
    run_check(dir.path(), None, false).expect("full check with valid download-back passes");
}

#[test]
fn publish_sovereign_push_and_dataset_enforce_gate0_spdx_hygiene_and_download_back() {
    use aprender::publish_sovereign::{
        DownloadBackArtifact, DownloadBackReceipt, PublishTargetBranch, SpdxProvenance,
        TrainingShardLicense,
    };

    // run_push enforces SPDX, hygiene, and download-back
    let dir = tempfile::tempdir().expect("tempdir");
    let mut manifest = write_bundle_fixture(dir.path(), HubRepoKind::Model, "paiml/push-hardened");
    manifest.base_model = Some("Qwen/Qwen2.5-Coder-7B".to_string());
    manifest.spdx_provenance = Some(SpdxProvenance {
        base_model_spdx: Some("Apache-2.0".to_string()),
        training_shards: vec![TrainingShardLicense {
            shard_id: "paiml/shard-1".to_string(),
            spdx_id: "MIT".to_string(),
            attribution_required: true,
        }],
    });
    fs::write(
        dir.path().join("provenance.receipt.json"),
        manifest.to_json_pretty().expect("json"),
    )
    .expect("rewrite manifest");
    run_card(dir.path(), &dir.path().join("README.md"), false).expect("card");

    // Missing LICENSE/NOTICE halts run_push
    assert!(run_push(dir.path(), "paiml/push-hardened", "v0.85.0", false, false).is_err());
    fs::write(dir.path().join("LICENSE"), "Apache-2.0\n").expect("license");
    fs::write(dir.path().join("NOTICE"), "Attribution\n").expect("notice");

    // Hygiene secret leak halts run_push
    let fake_tok = format!("{}AbCdEfGhIjKlMnOpQrStUvWx", "hf_");
    fs::write(
        dir.path().join(".env.prod"),
        format!("HF_TOKEN={fake_tok}\n"),
    )
    .expect("secret");
    assert!(run_push(dir.path(), "paiml/push-hardened", "v0.85.0", false, false).is_err());
    fs::remove_file(dir.path().join(".env.prod")).expect("rm secret");

    // Unbound eval_receipt_sha256 in download-back halts run_push
    let bad_dl = DownloadBackReceipt {
        hf_commit_sha: "2222222222222222222222222222222222222222".to_string(),
        target_branch: PublishTargetBranch::Rc,
        main_sha_before: "1111111111111111111111111111111111111111".to_string(),
        main_sha_after: "1111111111111111111111111111111111111111".to_string(),
        tags_unchanged: true,
        eval_receipt_sha256: "f".repeat(64),
        artifacts: vec![DownloadBackArtifact {
            rel_path: PathBuf::from("model.apr"),
            size_bytes: manifest.artifacts[0].size_bytes,
            sha256: manifest.artifacts[0].sha256.clone(),
            lfs_oid: manifest.artifacts[0].sha256.clone(),
        }],
    };
    fs::write(
        dir.path().join("download-back.receipt.json"),
        serde_json::to_string_pretty(&bad_dl).expect("dl json"),
    )
    .expect("write bad dl");
    assert!(run_push(dir.path(), "paiml/push-hardened", "v0.85.0", false, false).is_err());
    fs::remove_file(dir.path().join("download-back.receipt.json")).expect("rm dl");
    run_push(dir.path(), "paiml/push-hardened", "v0.85.0", false, false)
        .expect("clean run_push succeeds");

    // run_dataset enforces hygiene and SPDX
    let ds_dir = tempfile::tempdir().expect("tempdir");
    write_bundle_fixture(ds_dir.path(), HubRepoKind::Dataset, "paiml/ds-hardened");
    run_card(ds_dir.path(), &ds_dir.path().join("README.md"), false).expect("ds card");
    fs::write(
        ds_dir.path().join("notes.log"),
        r#"{"src":"\/home\/builder\/data"}"#,
    )
    .expect("leak");
    let ds_err = run_dataset(ds_dir.path(), "paiml/ds-hardened", "v0.85.0", false, false)
        .expect_err("hygiene leak must halt run_dataset");
    assert!(ds_err.to_string().contains("LEAK_LOCAL_PATH"));
    fs::remove_file(ds_dir.path().join("notes.log")).expect("clean");
    run_dataset(ds_dir.path(), "paiml/ds-hardened", "v0.85.0", false, false)
        .expect("clean run_dataset succeeds");
}

#[cfg(unix)]
#[test]
fn publish_sovereign_rejects_symlink_download_back_receipt() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_bundle_fixture(dir.path(), HubRepoKind::Model, "paiml/sym-dl");
    run_card(dir.path(), &dir.path().join("README.md"), false).expect("card");
    let target = dir.path().join("other.json");
    fs::write(&target, "{}").expect("write");
    std::os::unix::fs::symlink(&target, dir.path().join("download-back.receipt.json"))
        .expect("symlink");
    let err = run_check(dir.path(), Some("PV-PUB-004"), false)
        .expect_err("symlink download-back.receipt.json must fail PV-PUB-004");
    assert!(err.to_string().contains("PV-PUB-004"));
}
