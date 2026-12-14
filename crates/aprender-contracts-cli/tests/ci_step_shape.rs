//! `pv shape-validate` against the CI-step shape: one conforming graph exits 0, and each rejecting
//! fixture (one missing predicate per rule) exits 1. Driven through the BUILT binary.

use std::path::PathBuf;
use std::process::Command;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/ont/ci-step-shape")
        .join(name)
}

fn validate(data: &str) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .arg("shape-validate")
        .arg(fixture(data))
        .arg("--shapes")
        .arg(fixture("shapes.yaml"))
        .output()
        .expect("pv runs");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code().unwrap_or(-1), text)
}

#[test]
fn a_complete_ci_step_exits_0() {
    let (code, text) = validate("valid.nt");
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("0 violation(s)"), "{text}");
}

#[test]
fn a_step_without_a_workflow_exits_1() {
    let (code, text) = validate("reject-no-workflow.nt");
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("ci/workflow"), "{text}");
}

#[test]
fn a_step_without_a_job_exits_1() {
    let (code, text) = validate("reject-no-job.nt");
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("ci/job"), "{text}");
}

#[test]
fn a_step_without_a_step_id_exits_1() {
    let (code, text) = validate("reject-no-stepid.nt");
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("ci/stepId"), "{text}");
}

#[test]
fn a_step_without_a_step_class_exits_1() {
    let (code, text) = validate("reject-no-stepclass.nt");
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("ci/stepClass"), "{text}");
}
