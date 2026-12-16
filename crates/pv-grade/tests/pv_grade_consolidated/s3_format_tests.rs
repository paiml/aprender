use std::collections::BTreeMap;
use std::str::FromStr;

use pv_grade::{
    contract_sha256, format_verdict, judge_contract_with_options, judge_facts_with_options,
    parse_grading_contract, GradeError, GradeOptions, VerdictFormat,
};
use serde_json::Value;

const GC: &str = include_str!("../../fixtures/grading_contract.yaml");
const EV_PASS: &str = include_str!("../../fixtures/evidence_pass.nt");
const EV_FAIL: &str = include_str!("../../fixtures/evidence_fail.nt");

#[test]
fn p6_public_only_excludes_private_clauses_and_marks_practice_in_all_formats() {
    let v = judge_contract_with_options(GC, EV_PASS, GradeOptions { public_only: true })
        .expect("public_only run succeeds on contract with public clauses");
    assert!(v.public_only);
    assert_eq!(v.mode(), "PRACTICE");
    assert!(v.passed);
    assert_eq!(v.earned_points, 80);
    assert_eq!(v.total_points, 80);
    assert!((v.score - 1.0).abs() < 1e-12);
    assert_eq!(v.clauses.len(), 2);
    assert!(v.clauses.iter().all(|c| c.id != "g3"));

    for fmt in [
        VerdictFormat::Text,
        VerdictFormat::Json,
        VerdictFormat::Coursera,
        VerdictFormat::Edx,
    ] {
        let out = format_verdict(&v, fmt).expect("format verdict");
        assert!(
            out.contains("PRACTICE"),
            "format {:?} must mark PRACTICE: {out}",
            fmt
        );
        assert!(
            !out.contains("g3") && !out.contains("edge cases failed") && !out.contains("c3"),
            "format {:?} leaked private clause: {out}",
            fmt
        );
        if fmt != VerdictFormat::Text {
            let parsed: Value = serde_json::from_str(&out).expect("valid json");
            assert_eq!(parsed["mode"], "PRACTICE");
        }
    }
}

#[test]
fn p6_public_only_with_zero_public_clauses_exits_3_nothing_judged() {
    let priv_gc = GC.replace("visibility: public", "visibility: private");
    let sha = contract_sha256(&priv_gc);
    let ev = EV_PASS.replace(
        "be7384273ce7f944c987a7076f47c8ac29a5f75d73e144208dd7bfef6cb2efef",
        &sha,
    );
    let err = judge_contract_with_options(&priv_gc, &ev, GradeOptions { public_only: true })
        .expect_err("private-only contract must fail closed under --public-only");
    assert_eq!(err.exit_code(), 3);
    assert!(matches!(err, GradeError::Unsupported(_)));
    let msg = err.to_string();
    assert!(!msg.contains("build failed"));
    assert!(!msg.contains("edge cases failed"));
}

#[test]
fn p7_all_formats_share_score_parity_and_are_deterministic() {
    let low_mark_gc = GC.replace("pass_mark: 0.8", "pass_mark: 0.4");
    let sha = contract_sha256(&low_mark_gc);
    let ev = EV_FAIL.replace(
        "be7384273ce7f944c987a7076f47c8ac29a5f75d73e144208dd7bfef6cb2efef",
        &sha,
    );
    let v = judge_contract_with_options(&low_mark_gc, &ev, GradeOptions { public_only: false })
        .expect("graded partial fail");
    assert_eq!(v.mode(), "GRADED");
    assert!(!v.passed);
    assert!(!v.required_floor_passed);
    assert!((v.score - 0.4).abs() < 1e-12);

    let j1 = format_verdict(&v, VerdictFormat::Json).expect("json 1");
    let j2 = format_verdict(&v, VerdictFormat::Json).expect("json 2");
    assert_eq!(j1, j2);
    let jv: Value = serde_json::from_str(&j1).expect("parse json verdict");
    assert_eq!(jv["schema"], "pv-grade/verdict/v1");
    assert_eq!(jv["mode"], "GRADED");
    assert_eq!(jv["lab_id"], "lab-01");
    assert_eq!(jv["tier"], "graded");
    assert_eq!(jv["passed"], false);
    assert_eq!(jv["exit_code"], 1);
    assert_eq!(jv["earned_points"], 40);
    assert_eq!(jv["total_points"], 100);
    assert_eq!(jv["required_floor_passed"], false);
    assert_eq!(jv["contract_sha256"], sha);
    assert_eq!(jv["submission_sha256"], "a".repeat(64));
    assert_eq!(jv["evidence_sha256"], contract_sha256(&ev));
    let jscore = jv["score"].as_f64().expect("json score");
    assert!((jscore - v.score).abs() < 1e-12);
    let clauses = jv["clauses"].as_array().expect("clauses array");
    assert_eq!(clauses.len(), 3);
    assert_eq!(clauses[0]["id"], "g1");
    assert_eq!(clauses[0]["status"], "PASS");
    assert_eq!(clauses[0]["points"], 40);
    assert_eq!(clauses[1]["status"], "FAIL");
    assert_eq!(clauses[2]["status"], "NOT_RUN");

    let c1 = format_verdict(&v, VerdictFormat::Coursera).expect("coursera 1");
    let c2 = format_verdict(&v, VerdictFormat::Coursera).expect("coursera 2");
    assert_eq!(c1, c2);
    let cv: Value = serde_json::from_str(&c1).expect("parse coursera json");
    let cscore = cv["fractionalScore"].as_f64().expect("fractionalScore");
    assert!((cscore - v.score).abs() < 1e-12);
    assert_eq!(cv["isCorrect"], false);
    assert_eq!(cv["mode"], "GRADED");
    let feedback = cv["feedback"].as_str().expect("feedback str");
    assert!(feedback.contains("required_floor=FAIL"));
    assert!(feedback.contains("g1"));

    let e1 = format_verdict(&v, VerdictFormat::Edx).expect("edx 1");
    let e2 = format_verdict(&v, VerdictFormat::Edx).expect("edx 2");
    assert_eq!(e1, e2);
    let ev_json: Value = serde_json::from_str(&e1).expect("parse edx json");
    let escore = ev_json["score"].as_f64().expect("edx score");
    assert!((escore - v.score).abs() < 1e-12);
    assert_eq!(ev_json["correct"], false);
    assert_eq!(ev_json["mode"], "GRADED");
    let msg = ev_json["msg"].as_str().expect("edx msg");
    assert!(msg.contains("required_floor=FAIL"));
    assert!(msg.contains("g1"));
}

#[test]
fn format_from_str_and_html_escaping_in_edx() {
    assert_eq!(VerdictFormat::from_str("text"), Ok(VerdictFormat::Text));
    assert_eq!(VerdictFormat::from_str("json"), Ok(VerdictFormat::Json));
    assert_eq!(
        VerdictFormat::from_str("coursera"),
        Ok(VerdictFormat::Coursera)
    );
    assert_eq!(VerdictFormat::from_str("edx"), Ok(VerdictFormat::Edx));
    assert_eq!(VerdictFormat::Coursera.as_str(), "coursera");
    let err = VerdictFormat::from_str("xml").expect_err("unsupported format");
    assert_eq!(err.exit_code(), 3);

    let xss_gc = GC.replace("build failed", r#"build <failed> & \"bad\""#);
    let c = parse_grading_contract(&xss_gc).expect("parse xss gc");
    let mut facts = BTreeMap::new();
    facts.insert("c1".into(), true);
    facts.insert("c2".into(), true);
    let v = judge_facts_with_options(
        &c,
        &contract_sha256(&xss_gc),
        &"b".repeat(64),
        &"c".repeat(64),
        &facts,
        GradeOptions { public_only: true },
    )
    .expect("judge facts");
    let edx = v.format(VerdictFormat::Edx).expect("edx output");
    let ev: Value = serde_json::from_str(&edx).expect("valid edx json");
    let msg = ev["msg"].as_str().expect("msg str");
    assert!(msg.contains("PRACTICE"));
    assert!(msg.contains("&lt;failed&gt; &amp;"));
    assert!(!msg.contains("<failed>"));

    let prac_gc = GC
        .replace("tier: graded", "tier: practice")
        .replace("visibility: private", "visibility: public");
    let pc = parse_grading_contract(&prac_gc).expect("parse practice gc");
    let pv = judge_facts_with_options(
        &pc,
        &contract_sha256(&prac_gc),
        &"b".repeat(64),
        &"c".repeat(64),
        &facts,
        GradeOptions { public_only: false },
    )
    .expect("judge practice tier");
    assert_eq!(pv.mode(), "PRACTICE");
    assert!(pv
        .format(VerdictFormat::Text)
        .expect("text")
        .contains("PRACTICE"));
}
