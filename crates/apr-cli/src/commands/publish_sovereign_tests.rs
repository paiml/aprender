//! CLI tests for `apr publish {check, card, push, dataset}` (APR-PUBLISH-001).

use super::*;
use aprender::publish_sovereign::{
    ArtifactEntry, ArtifactFormat, HubRepoKind, LicensePolicy, ReceiptBundle, VerifiedMetric,
    PUBLISH_MANIFEST_SCHEMA,
};
use clap::Parser;
use std::path::PathBuf;

const RECEIPT_HEX64: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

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
                receipt_blake3: RECEIPT_HEX64.to_string(),
            }],
        },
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

    let conflict = parse_cli(vec![
        "apr",
        "publish",
        "--dry-run",
        "check",
        "--dir",
        "./bundle",
    ]);
    assert!(
        conflict.is_err(),
        "mixing legacy --dry-run with sovereign subcommand must be rejected"
    );
}
