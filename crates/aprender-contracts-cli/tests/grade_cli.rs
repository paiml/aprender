//! CLI integration tests for `pv grade` (#8690).

use std::path::{Path, PathBuf};
use std::process::Command;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .join("pv-grade/fixtures")
        .join(name)
}

fn pv_grade(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .arg("grade")
        .args(args)
        .output()
        .expect("spawn pv grade");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn run_grade(contract: &Path, evidence: &Path, extra: &[&str]) -> (i32, String, String) {
    let mut args = vec![
        contract.to_str().expect("utf8 contract"),
        evidence.to_str().expect("utf8 evidence"),
    ];
    args.extend_from_slice(extra);
    pv_grade(&args)
}

fn copy_dir(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).expect("mkdir");
    for entry in std::fs::read_dir(src).expect("readdir") {
        let entry = entry.expect("entry");
        let dst_path = dst.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &dst_path);
        } else {
            std::fs::copy(entry.path(), &dst_path).expect("copy");
        }
    }
}

#[test]
fn grade_pass_positional_and_flagged_exit_0() {
    let gc = fixture("grading_contract.yaml");
    let ev = fixture("evidence_pass.nt");
    let (rc_pos, out_pos, err_pos) = run_grade(&gc, &ev, &[]);
    assert_eq!(rc_pos, 0, "stderr={err_pos}");
    assert!(out_pos.contains("verdict: PASS"), "{out_pos}");
    assert!(out_pos.contains("score: 100/100 (100.0%)"), "{out_pos}");

    let (rc_flag, out_flag, err_flag) = pv_grade(&[
        "--contract",
        gc.to_str().expect("utf8"),
        "--evidence",
        ev.to_str().expect("utf8"),
    ]);
    assert_eq!(rc_flag, 0, "stderr={err_flag}");
    assert_eq!(out_pos, out_flag);

    let (rc_mix, out_mix, err_mix) = pv_grade(&[
        "--contract",
        gc.to_str().expect("utf8"),
        ev.to_str().expect("utf8"),
    ]);
    assert_eq!(rc_mix, 0, "stderr={err_mix}");
    assert_eq!(out_pos, out_mix);
}

#[test]
fn grade_fail_and_hostile_exit_1() {
    let gc = fixture("grading_contract.yaml");
    let (rc, out, err) = run_grade(&gc, &fixture("evidence_fail.nt"), &[]);
    assert_eq!(rc, 1, "stderr={err}");
    assert!(out.contains("verdict: FAIL"), "{out}");
    assert!(out.contains("unit tests failed"), "{out}");

    let (rc_h, out_h, err_h) = run_grade(&gc, &fixture("evidence_hostile.nt"), &[]);
    assert_eq!(rc_h, 1, "stderr={err_h}");
    assert!(out_h.contains("verdict: FAIL"), "{out_h}");
}

#[test]
fn grade_missing_malformed_and_bad_usage_exit_2() {
    let dir = tempfile::tempdir().expect("tempdir");
    let bad_yaml = dir.path().join("bad.yaml");
    let bad_nt = dir.path().join("bad.nt");
    std::fs::write(&bad_yaml, ": [\n").expect("write yaml");
    std::fs::write(&bad_nt, "<a> <b> .\n").expect("write nt");

    let gc = fixture("grading_contract.yaml");
    let ev = fixture("evidence_pass.nt");
    assert_eq!(run_grade(&bad_yaml, &ev, &[]).0, 2);
    assert_eq!(run_grade(&gc, &bad_nt, &[]).0, 2);
    assert_eq!(run_grade(&dir.path().join("missing.yaml"), &ev, &[]).0, 2);
    assert_eq!(pv_grade(&[]).0, 2);
    assert_eq!(
        pv_grade(&[
            "--contract",
            gc.to_str().expect("utf8"),
            gc.to_str().expect("utf8"),
            ev.to_str().expect("utf8"),
        ])
        .0,
        2
    );
}

#[test]
fn grade_empty_sha_mismatch_and_unsupported_exit_3() {
    let gc = fixture("grading_contract.yaml");
    let ev_empty = fixture("evidence_empty.nt");
    assert_eq!(run_grade(&gc, &ev_empty, &[]).0, 3);
    assert_eq!(
        run_grade(&gc, &fixture("evidence_sha_mismatch.nt"), &[]).0,
        3
    );

    let (rc_fmt, _, err_fmt) = run_grade(&gc, &fixture("evidence_pass.nt"), &["--format", "xml"]);
    assert_eq!(rc_fmt, 3);
    assert!(err_fmt.contains("unsupported"), "{err_fmt}");

    let dir = tempfile::tempdir().expect("tempdir");
    let unsupported = dir.path().join("unsupported.yaml");
    std::fs::write(
        &unsupported,
        "lab_id: lab-01\ntier: bogus\npass_mark: 0.8\nclauses:\n  - {id: g1, behaviour_clause_id: c1, points: 100, required: true, visibility: public, message: \"m\"}\n",
    )
    .expect("write");
    let (rc_tier, _, err_tier) = run_grade(&unsupported, &ev_empty, &[]);
    assert_eq!(rc_tier, 3);
    assert!(err_tier.contains("bogus"), "{err_tier}");
}

#[test]
fn grade_behaviour_clean_and_orphan_clause() {
    let beh = fixture("behaviour_contract.yaml");
    let beh_arg = beh.to_str().expect("utf8");
    let (rc_ok, _, err_ok) = run_grade(
        &fixture("grading_contract.yaml"),
        &fixture("evidence_pass.nt"),
        &["--behaviour", beh_arg],
    );
    assert_eq!(rc_ok, 0, "stderr={err_ok}");

    let (rc_orphan, _, err_orphan) = run_grade(
        &fixture("grading_contract_orphan.yaml"),
        &fixture("evidence_empty.nt"),
        &["--behaviour", beh_arg],
    );
    assert_eq!(rc_orphan, 1);
    assert!(err_orphan.contains("c999"), "{err_orphan}");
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

    let (rc_j, out_j, _) = run_grade(&gc, &ev, &["--format", "json"]);
    assert_eq!(rc_j, 1);
    let jv: serde_json::Value = serde_json::from_str(&out_j).expect("json verdict");
    assert_eq!(jv["passed"], false);
    assert!((jv["score"].as_f64().expect("score") - 0.4).abs() < 1e-12);

    let (rc_c1, out_c1, _) = run_grade(&gc, &ev, &["--format", "coursera"]);
    let (rc_c2, out_c2, _) = run_grade(&gc, &ev, &["--format", "coursera"]);
    assert_eq!((rc_c1, rc_c2), (1, 1));
    assert_eq!(out_c1, out_c2);
    let cr: serde_json::Value = serde_json::from_str(&out_c1).expect("coursera json");
    assert_eq!(cr["isCorrect"], false);
    assert!((cr["fractionalScore"].as_f64().expect("fs") - 0.4).abs() < 1e-12);

    let (rc_e, out_e, _) = run_grade(&gc, &ev, &["--format", "edx"]);
    assert_eq!(rc_e, 1);
    let ex: serde_json::Value = serde_json::from_str(&out_e).expect("edx json");
    assert_eq!(ex["correct"], false);
    assert!((ex["score"].as_f64().expect("s") - 0.4).abs() < 1e-12);
}

#[test]
fn grade_selftest_deterministic_and_catches_tampered_starter() {
    let lab = fixture("selftest_lab");
    let lab_arg = lab.to_str().expect("utf8");
    for fmt in ["text", "json"] {
        let (rc1, out1, err1) = pv_grade(&["selftest", lab_arg, "--format", fmt]);
        let (rc2, out2, _) = pv_grade(&["selftest", lab_arg, "--format", fmt]);
        assert_eq!((rc1, rc2), (0, 0), "fmt={fmt} stderr={err1}");
        assert_eq!(out1, out2, "fmt={fmt} nondeterministic");
        if fmt == "json" {
            let v: serde_json::Value = serde_json::from_str(&out1).expect("selftest json");
            assert_eq!(v["passed"], true);
            assert_eq!(v["planted_count"], 5);
            assert_eq!(v["invariants"].as_array().expect("inv").len(), 6);
        } else {
            assert!(out1.starts_with("SELFTEST PASS lab=selftest-lab planted=5"));
        }
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    copy_dir(&lab, tmp.path());
    std::fs::copy(
        tmp.path().join("evidence_solution.nt"),
        tmp.path().join("evidence_starter.nt"),
    )
    .expect("tamper starter");
    let (rc_bad, out_bad, _) = pv_grade(&["selftest", tmp.path().to_str().expect("utf8")]);
    assert_eq!(rc_bad, 1);
    assert!(out_bad.contains("FAIL G1"), "{out_bad}");
}

#[test]
fn grade_help_labels_evidence_format_as_draft() {
    let (rc, out, err) = pv_grade(&["--help"]);
    assert_eq!(rc, 0, "stderr={err}");
    assert!(out.contains("DRAFT format"), "{out}");
}
