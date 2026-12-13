//! CLI integration tests for `pv grade` (GH-8690).

use std::path::{Path, PathBuf};
use std::process::Command;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../pv-grade/fixtures")
        .join(name)
}

fn run_grade(contract: &Path, evidence: &Path, extra: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .arg("grade")
        .arg(contract)
        .arg(evidence)
        .args(extra)
        .output()
        .expect("spawn pv grade");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn grade_pass_exits_0() {
    let (rc, out, err) = run_grade(
        &fixture("grading_contract.yaml"),
        &fixture("evidence_pass.nt"),
        &[],
    );
    assert_eq!(rc, 0, "stderr={err}");
    assert!(
        out.starts_with("PASS lab=lab-01 score=1.0000 (100/100)"),
        "{out}"
    );
}

#[test]
fn grade_fail_and_hostile_exit_1() {
    let (rc, out, err) = run_grade(
        &fixture("grading_contract.yaml"),
        &fixture("evidence_fail.nt"),
        &[],
    );
    assert_eq!(rc, 1, "stderr={err}");
    assert!(out.starts_with("FAIL lab=lab-01"), "{out}");
    assert!(out.contains("unit tests failed"), "{out}");

    let (rc_h, out_h, err_h) = run_grade(
        &fixture("grading_contract.yaml"),
        &fixture("evidence_hostile.nt"),
        &[],
    );
    assert_eq!(rc_h, 1, "stderr={err_h}");
    assert!(out_h.starts_with("FAIL lab=lab-01"), "{out_h}");
}

#[test]
fn grade_malformed_and_bad_format_exit_2() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bad_yaml = dir.path().join("bad.yaml");
    let bad_nt = dir.path().join("bad.nt");
    std::fs::write(&bad_yaml, ": [\n").expect("write yaml");
    std::fs::write(&bad_nt, "<a> <b> .\n").expect("write nt");

    let (rc_yaml, _, _) = run_grade(&bad_yaml, &fixture("evidence_pass.nt"), &[]);
    assert_eq!(rc_yaml, 2);

    let (rc_nt, _, _) = run_grade(&fixture("grading_contract.yaml"), &bad_nt, &[]);
    assert_eq!(rc_nt, 2);

    let (rc_fmt, _, err_fmt) = run_grade(
        &fixture("grading_contract.yaml"),
        &fixture("evidence_pass.nt"),
        &["--format", "xml"],
    );
    assert_eq!(rc_fmt, 2);
    assert!(err_fmt.contains("unsupported format"), "{err_fmt}");
}

#[test]
fn grade_empty_sha_mismatch_and_unsupported_clause_exit_3() {
    let (rc_empty, _, _) = run_grade(
        &fixture("grading_contract.yaml"),
        &fixture("evidence_empty.nt"),
        &[],
    );
    assert_eq!(rc_empty, 3);

    let (rc_sha, _, _) = run_grade(
        &fixture("grading_contract.yaml"),
        &fixture("evidence_sha_mismatch.nt"),
        &[],
    );
    assert_eq!(rc_sha, 3);

    let dir = tempfile::tempdir().expect("tempdir");
    let unsupported = dir.path().join("unsupported.yaml");
    std::fs::write(
        &unsupported,
        "lab_id: lab-01\ntier: graded\nclauses:\n  - {id: g_u, behaviour_clause_id: c1, points: 100, required: true, visibility: public, message: \"m\", kind: \"sparql\"}\n",
    )
    .expect("write");
    let (rc_unsup, _, err_unsup) = run_grade(&unsupported, &fixture("evidence_empty.nt"), &[]);
    assert_eq!(rc_unsup, 3);
    assert!(err_unsup.contains("g_u"), "{err_unsup}");
}

#[test]
fn grade_behaviour_orphan_exits_1() {
    let behaviour = fixture("behaviour_contract.yaml");
    let (rc, _, err) = run_grade(
        &fixture("grading_contract_orphan.yaml"),
        &fixture("evidence_empty.nt"),
        &["--behaviour", behaviour.to_str().expect("utf8")],
    );
    assert_eq!(rc, 1);
    assert!(err.contains("c999"), "{err}");
}

#[test]
fn grade_formats_and_public_only_practice_mode() {
    let gc = fixture("grading_contract.yaml");
    let ev = fixture("evidence_fail.nt");
    for fmt in ["text", "json", "coursera", "edx"] {
        let (rc, out, err) = run_grade(&gc, &ev, &["--public-only", "--format", fmt]);
        assert_eq!(rc, 1, "fmt={fmt} stderr={err}");
        assert!(out.contains("PRACTICE"), "fmt={fmt} out={out}");
        for secret in ["g3", "c3", "edge cases failed"] {
            assert!(!out.contains(secret), "fmt={fmt} leaked {secret}: {out}");
        }
    }

    let (rc_c1, out_c1, _) = run_grade(&gc, &ev, &["--format", "coursera"]);
    let (rc_c2, out_c2, _) = run_grade(&gc, &ev, &["--format", "coursera"]);
    assert_eq!((rc_c1, rc_c2), (1, 1));
    assert_eq!(out_c1, out_c2);
    let cr: serde_json::Value = serde_json::from_str(&out_c1).expect("coursera json");
    assert_eq!(cr["passed"], false);
    assert!((cr["fractionalScore"].as_f64().expect("fs") - 0.4).abs() < 1e-12);

    let (rc_e, out_e, _) = run_grade(&gc, &ev, &["--format", "edx"]);
    assert_eq!(rc_e, 1);
    let ex: serde_json::Value = serde_json::from_str(&out_e).expect("edx json");
    assert_eq!(ex["correct"], false);
    assert!((ex["score"].as_f64().expect("s") - 0.4).abs() < 1e-12);
}

#[test]
fn grade_selftest_passes_deterministically_and_catches_tampered_lab() {
    let lab = fixture("selftest_lab");
    for fmt in ["text", "json"] {
        let mut outs = Vec::new();
        for _ in 0..2 {
            let out = Command::new(env!("CARGO_BIN_EXE_pv"))
                .args(["grade", "selftest"])
                .arg(&lab)
                .args(["--format", fmt])
                .output()
                .expect("spawn pv grade selftest");
            assert_eq!(
                out.status.code(),
                Some(0),
                "fmt={fmt} stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
            outs.push(String::from_utf8_lossy(&out.stdout).into_owned());
        }
        assert_eq!(outs[0], outs[1], "fmt={fmt} nondeterministic");
        if fmt == "json" {
            let v: serde_json::Value = serde_json::from_str(&outs[0]).expect("selftest json");
            assert_eq!(
                (v["passed"].clone(), v["planted_count"].clone()),
                (serde_json::json!(true), serde_json::json!(5))
            );
            assert_eq!(v["invariants"].as_array().expect("inv").len(), 6);
        } else {
            assert!(outs[0].starts_with("SELFTEST PASS lab=selftest-lab planted=5"));
        }
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    for entry in std::fs::read_dir(&lab).expect("readdir") {
        let entry = entry.expect("entry");
        let dst = tmp.path().join(entry.file_name());
        if entry.path().is_dir() {
            std::fs::create_dir_all(&dst).expect("mkdir");
            for sub in std::fs::read_dir(entry.path()).expect("sub") {
                let sub = sub.expect("subentry");
                std::fs::copy(sub.path(), dst.join(sub.file_name())).expect("copy sub");
            }
        } else {
            std::fs::copy(entry.path(), dst).expect("copy");
        }
    }
    std::fs::copy(
        tmp.path().join("evidence_solution.nt"),
        tmp.path().join("evidence_starter.nt"),
    )
    .expect("tamper starter");
    let bad = Command::new(env!("CARGO_BIN_EXE_pv"))
        .args(["grade", "selftest"])
        .arg(tmp.path())
        .output()
        .expect("spawn tampered selftest");
    assert_eq!(bad.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad.stdout).contains("FAIL G1"));
}
