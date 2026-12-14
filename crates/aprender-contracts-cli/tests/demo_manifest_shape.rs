//! Demo manifest shape, driven through the BUILT `pv shape-validate`. The shape and every case graph live under
//! `tests/fixtures/ont/demo-manifest/`. Exit 0 conforms, 1 violations. Count equality between declared and actual
//! targets is not expressible in SHACL without SPARQL, so it is not checked here.

use std::path::{Path, PathBuf};
use std::process::Command;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ont/demo-manifest")
}

/// Judge one case graph against the shared shape; returns (exit code, combined output).
fn judge(case: &str) -> (i32, String) {
    let dir = fixtures();
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .current_dir(&dir)
        .args([
            "shape-validate",
            &format!("{case}/data.nt"),
            "--shapes",
            "shapes.yaml",
        ])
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
fn a_complete_manifest_conforms_exit_0() {
    let (code, text) = judge("ok");
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("0 violation(s)"), "{text}");
}

/// Number of `Violation` lines in the report; a rejecting case must break exactly one constraint.
fn violations(text: &str) -> usize {
    text.lines().filter(|l| l.starts_with("Violation ")).count()
}

#[test]
fn each_rule_violation_exits_1_and_names_the_rule() {
    // One case per constraint in shapes.yaml (14), each breaking exactly that one constraint.
    for (case, want) in [
        ("missing-sha", "pinnedCommit"),
        ("pinned-two-commits", "pinnedCommit"),
        ("short-sha", "pinnedCommit"),
        ("missing-target-count", "declaredTargetCount"),
        ("target-count-two", "declaredTargetCount"),
        ("target-count-not-integer", "declaredTargetCount"),
        ("no-bundle", "#bundle"),
        ("bundle-no-path", "#path"),
        ("bundle-two-paths", "#path"),
        ("bundle-no-sha256", "sha256"),
        ("bundle-two-sha256", "sha256"),
        ("bundle-short-sha256", "sha256"),
        ("target-no-manifest", "ofManifest"),
        ("target-two-manifests", "ofManifest"),
    ] {
        let (code, text) = judge(case);
        assert_eq!(code, 1, "{case}: {text}");
        assert_eq!(
            violations(&text),
            1,
            "{case} must break exactly one constraint: {text}"
        );
        assert!(text.contains(want), "{case}: {text}");
    }
}
