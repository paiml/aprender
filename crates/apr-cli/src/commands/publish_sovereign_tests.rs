//! CLI integration tests for `apr publish {check, card, push, dataset}` (APR-PUBLISH-001).

use super::*;
use aprender::publish_sovereign::{
    ArtifactEntry, ArtifactFormat, LicensePolicy, ReceiptBundle, VerifiedMetric,
    PUBLISH_MANIFEST_SCHEMA,
};
use clap::Parser;
use std::path::PathBuf;

const HEX64: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn sample_manifest(kind: HubRepoKind, repo_id: &str) -> PublishManifest {
    let artifact = match kind {
        HubRepoKind::Model => ArtifactEntry {
            rel_path: PathBuf::from("model.apr"),
            format: ArtifactFormat::AprCanonical,
            size_bytes: 1024,
            sha256: HEX64.to_string(),
            blake3: HEX64.to_string(),
            min_vram_mib: Some(4096),
            calibrated_from_bf16: true,
        },
        HubRepoKind::Dataset | HubRepoKind::StaticSpace => ArtifactEntry {
            rel_path: PathBuf::from("train-00000.parquet"),
            format: ArtifactFormat::ParquetShard,
            size_bytes: 512,
            sha256: HEX64.to_string(),
            blake3: HEX64.to_string(),
            min_vram_mib: None,
            calibrated_from_bf16: true,
        },
    };
    PublishManifest {
        schema: PUBLISH_MANIFEST_SCHEMA.to_string(),
        repo_id: repo_id.to_string(),
        repo_kind: kind,
        license: LicensePolicy::Apache20,
        crate_version_tag: "v0.85.0".to_string(),
        git_sha: "deadbeef1234".to_string(),
        base_model: None,
        dataset_repos: vec![],
        artifacts: vec![artifact],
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
                receipt_blake3: HEX64.to_string(),
            }],
        },
    }
}

#[test]
fn publish_sovereign_check_card_and_offline_push_roundtrip() {
    let dir = tempfile::tempdir().expect("tempdir");
    let manifest = sample_manifest(HubRepoKind::Model, "paiml/test-model");
    fs::write(
        dir.path().join("provenance.receipt.json"),
        manifest.to_json_pretty().expect("json"),
    )
    .expect("write manifest");

    let readme = dir.path().join("README.md");
    run_card(dir.path(), &readme, false).expect("card generation must succeed");
    assert!(readme.exists());

    run_check(dir.path(), Some("PV-PUB-001"), true).expect("check must pass");

    run_push(dir.path(), "paiml/test-model", "v0.85.0", false, true)
        .expect("offline dry-run push must succeed");
    let ledger = fs::read_to_string(dir.path().join("publish-ledger.json")).expect("read ledger");
    assert!(ledger.contains("\"dry_run\": true"));
    assert!(ledger.contains("\"paiml/test-model\""));
}

#[test]
fn publish_sovereign_dataset_rejects_python_loader() {
    let dir = tempfile::tempdir().expect("tempdir");
    let manifest = sample_manifest(HubRepoKind::Dataset, "paiml/test-dataset");
    fs::write(
        dir.path().join("provenance.receipt.json"),
        manifest.to_json_pretty().expect("json"),
    )
    .expect("write manifest");

    run_dataset(dir.path(), "paiml/test-dataset", "v0.85.0", false, false)
        .expect("clean dataset must pass");

    fs::write(dir.path().join("loader.py"), b"print('nope')\n").expect("write py");
    let err = run_dataset(dir.path(), "paiml/test-dataset", "v0.85.0", false, false)
        .expect_err("python loader must be rejected");
    assert!(err.to_string().contains("PV-PUB-005"));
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
fn publish_sovereign_cli_parse_subcommands_and_legacy_positionals() {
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
}
