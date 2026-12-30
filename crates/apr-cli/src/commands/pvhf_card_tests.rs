//! Unit & regression tests for deterministic model_card.nt, README.md, and repro.sh (#10101).

use super::*;
use crate::commands::pvhf_parity::{evaluate_parity, ParityPrecision, ParitySample};

fn good_spec() -> ModelCardSpec {
    let parity = evaluate_parity(
        &[ParitySample {
            prompt_id: "p0".to_string(),
            ref_logits: vec![0.1, 2.5],
            apr_logits: vec![0.1001, 2.4999],
        }],
        ParityPrecision::Bf16,
    );
    ModelCardSpec {
        repo_id: "paiml/qwen-demo".to_string(),
        model_name: "Qwen Demo".to_string(),
        base_model: "Qwen/Qwen2.5-0.5B".to_string(),
        license: "apache-2.0".to_string(),
        apr_filename: "model.apr".to_string(),
        apr_sha256: "a".repeat(64),
        safetensors_sha256: "b".repeat(64),
        parity,
        eval_dataset: "humaneval-v1".to_string(),
        eval_score: 0.742,
        verify_command: "apr check model.apr".to_string(),
    }
}

#[test]
fn model_card_nt_is_sorted_and_byte_deterministic() {
    let spec = good_spec();
    let a = render_model_card_nt(&spec);
    let b = render_model_card_nt(&spec);
    assert_eq!(a, b);
    let lines: Vec<&str> = a.lines().collect();
    let mut sorted = lines.clone();
    sorted.sort_unstable();
    assert_eq!(lines, sorted, "model_card.nt must be sorted");
    assert!(!a.contains("_:"), "no blank nodes allowed in model_card.nt");
    assert!(a.contains("parityPassed> \"true\"^^<http://www.w3.org/2001/XMLSchema#boolean>"));
}

#[test]
fn repro_sh_is_valid_posix_shell() {
    let spec = good_spec();
    let sh = render_repro_sh(&spec);
    assert!(sh.starts_with("#!/bin/sh\n"));
    assert!(sh.contains("set -eu\n"));
    let dir = tempfile::tempdir().expect("tempdir");
    let p = dir.path().join("repro.sh");
    std::fs::write(&p, &sh).expect("write repro.sh");
    let status = std::process::Command::new("sh")
        .arg("-n")
        .arg(&p)
        .status()
        .expect("sh -n");
    assert!(status.success(), "repro.sh must pass POSIX sh -n");
}

#[test]
fn write_publish_bundle_refuses_failed_parity() {
    let mut spec = good_spec();
    spec.parity.passed = false;
    spec.parity.failures.push("delta too high".to_string());
    let dir = tempfile::tempdir().expect("tempdir");
    let err = write_publish_bundle(dir.path(), &spec).expect_err("must refuse failed parity");
    assert!(err.to_string().contains("parity gate failed"));
}

#[test]
fn write_publish_bundle_emits_all_three_files() {
    let spec = good_spec();
    let dir = tempfile::tempdir().expect("tempdir");
    let paths = write_publish_bundle(dir.path(), &spec).expect("bundle written");
    assert!(paths.model_card_nt.exists());
    assert!(paths.readme_md.exists());
    assert!(paths.repro_sh.exists());
    let readme = std::fs::read_to_string(&paths.readme_md).expect("read readme");
    assert!(readme.contains("model_card.nt"));
    assert!(readme.contains("sh repro.sh"));
}
