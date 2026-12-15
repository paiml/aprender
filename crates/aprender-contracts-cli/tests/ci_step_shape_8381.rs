//! Integration tests for `ci-step-shape-v1` (enforced + pilot severity + empty-graph refusal)
//! and `pv extract --gate-graph` CLI (`paiml/aprender#8380`, `paiml/aprender#8381`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn pv_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pv")
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("tests/fixtures/ont/ci-step-shape-v1")
}

fn run_validate(data: &Path, shapes: &Path) -> Output {
    Command::new(pv_bin())
        .args(["shape-validate"])
        .arg(data)
        .arg("--shapes")
        .arg(shapes)
        .output()
        .expect("run pv shape-validate")
}

const REJECTS: &[(&str, &str)] = &[
    ("reject-step-class-none.nt", "stepClass"),
    ("reject-missing-step-class.nt", "stepClass"),
    ("reject-two-step-classes.nt", "stepClass"),
    ("reject-missing-workflow.nt", "workflow"),
    ("reject-bad-workflow-pattern.nt", "workflow"),
    ("reject-missing-job.nt", "job"),
    ("reject-empty-job.nt", "job"),
    ("reject-missing-step-id.nt", "stepId"),
    ("reject-missing-calls.nt", "calls"),
    ("reject-empty-calls.nt", "calls"),
    ("reject-closed-extra.nt", "unexpected"),
];

#[test]
fn valid_fixture_conforms_under_enforced_and_pilot_shapes() {
    let dir = fixture_dir();
    for shape in ["ci-step-shape-v1.yaml", "ci-step-shape-pilot-v1.yaml"] {
        let out = run_validate(&dir.join("valid.nt"), &dir.join(shape));
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{shape} refused valid.nt:\nstdout={stdout}\nstderr={stderr}"
        );
        assert!(stdout.contains("0 violation(s), 0 warning(s)"), "{stdout}");
    }
}

#[test]
fn every_reject_fixture_on_disk_is_tested_and_refused_with_expected_constraint() {
    let dir = fixture_dir();
    let shapes = dir.join("ci-step-shape-v1.yaml");

    let on_disk: BTreeSet<String> = std::fs::read_dir(&dir)
        .expect("read fixture dir")
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("reject-") && n.ends_with(".nt"))
        .collect();
    let listed: BTreeSet<String> = REJECTS.iter().map(|(f, _)| (*f).to_string()).collect();
    assert_eq!(
        on_disk, listed,
        "every reject-*.nt file on disk must be registered in REJECTS"
    );

    for (file, expected_needle) in REJECTS {
        let out = run_validate(&dir.join(file), &shapes);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{file} must exit 1, got {:?}\nstdout={stdout}",
            out.status.code()
        );
        assert!(
            stdout.contains("Violation") && stdout.contains(expected_needle),
            "{file} must report Violation naming `{expected_needle}`, got:\n{stdout}"
        );
    }
}

#[test]
fn pilot_shape_warns_instead_of_violating_on_step_class_none() {
    let dir = fixture_dir();
    let out = run_validate(
        &dir.join("reject-step-class-none.nt"),
        &dir.join("ci-step-shape-pilot-v1.yaml"),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(0),
        "pilot shape must exit 0 on warning-only:\nstdout={stdout}\nstderr={stderr}"
    );
    assert!(
        stdout.contains("Warning") && stdout.contains("0 violation(s), 1 warning(s)"),
        "expected 1 warning and 0 violations, got:\n{stdout}"
    );
}

#[test]
fn empty_graph_is_refused_by_vacuous_pass_guard() {
    let dir = fixture_dir();
    let out = run_validate(&dir.join("empty.nt"), &dir.join("ci-step-shape-v1.yaml"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(3),
        "empty graph must exit 3 (nothing judged), got {:?}, stderr={stderr}",
        out.status.code()
    );
    assert!(stderr.contains("nothing judged"), "{stderr}");
}

#[test]
fn pv_extract_gate_graph_cli_exits_2_on_empty_non_git_dir() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let out = Command::new(pv_bin())
        .args(["extract", "--gate-graph"])
        .arg(tmp.path())
        .output()
        .expect("run pv extract --gate-graph");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "must exit 2 on UNMEASURED, got {:?}, stderr={stderr}",
        out.status.code()
    );
    assert!(stderr.contains("UNMEASURED:"), "{stderr}");
}

#[test]
fn pv_extract_gate_graph_refuses_incompatible_check_flag() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let out = Command::new(pv_bin())
        .args(["extract", "--gate-graph", "--check"])
        .arg(tmp.path())
        .output()
        .expect("run pv extract --gate-graph --check");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(3),
        "must exit 3 (ReleaseArgsRefused) on incompatible --check, got {:?}, stderr={stderr}",
        out.status.code()
    );
    assert!(stderr.contains("--gate-graph"), "{stderr}");
}
