use std::collections::BTreeMap;

use pv_grade::{
    contract_sha256, judge_contract, judge_facts, parse_grading_contract, ClauseStatus, GradeError,
};

const GC: &str = include_str!("../../fixtures/grading_contract.yaml");
const EV_PASS: &str = include_str!("../../fixtures/evidence_pass.nt");
const EV_FAIL: &str = include_str!("../../fixtures/evidence_fail.nt");
const EV_EMPTY: &str = include_str!("../../fixtures/evidence_empty.nt");
const EV_HOSTILE: &str = include_str!("../../fixtures/evidence_hostile.nt");
const EV_SHA_MISMATCH: &str = include_str!("../../fixtures/evidence_sha_mismatch.nt");

#[test]
fn p1_empty_evidence_exits_3_nothing_judged() {
    let err = judge_contract(GC, EV_EMPTY).expect_err("empty evidence must fail closed");
    assert_eq!(err.exit_code(), 3);
    assert_eq!(err, GradeError::EmptyEvidence);
}

#[test]
fn p2_contract_sha_mismatch_exits_3_nothing_judged() {
    let err = judge_contract(GC, EV_SHA_MISMATCH).expect_err("sha mismatch must fail closed");
    assert_eq!(err.exit_code(), 3);
    assert!(matches!(err, GradeError::ContractShaMismatch(_, _)));
}

#[test]
fn p3_hostile_literal_pass_never_passes_any_clause() {
    let v = judge_contract(GC, EV_HOSTILE).expect("hostile graph parses and is judged fail");
    assert_eq!(v.exit_code(), 1);
    assert!(!v.passed);
    assert_eq!(v.earned_points, 0);
    assert_eq!(v.total_points, 100);
    assert!(!v.required_floor_passed);
    assert!(v
        .clauses
        .iter()
        .all(|c| c.status == ClauseStatus::NotRun && c.earned_points == 0));

    let poisoned = format!(
        "{EV_FAIL}<https://ont.paiml.dev/v1alpha1/grade/ev/fail> <https://ont.paiml.dev/v1alpha1/grade/claim> \"PASS\" .\n"
    );
    let vp = judge_contract(GC, &poisoned).expect("poisoned fail graph");
    let vf = judge_contract(GC, EV_FAIL).expect("baseline fail graph");
    assert_eq!(vp.clauses, vf.clauses);
    assert_eq!(vp.exit_code(), 1);
}

#[test]
fn p4_failed_required_clause_exits_1_even_above_pass_mark() {
    let low_mark_gc = GC.replace("pass_mark: 0.8", "pass_mark: 0.4");
    let sha = contract_sha256(&low_mark_gc);
    let ev = EV_FAIL.replace(
        "be7384273ce7f944c987a7076f47c8ac29a5f75d73e144208dd7bfef6cb2efef",
        &sha,
    );
    let v = judge_contract(&low_mark_gc, &ev).expect("graded fail");
    assert_eq!(v.earned_points, 40);
    assert_eq!(v.total_points, 100);
    assert!((v.score - 0.4).abs() < 1e-12);
    assert!(v.score >= v.pass_mark);
    assert!(!v.required_floor_passed);
    assert!(!v.passed);
    assert_eq!(v.exit_code(), 1);

    let text = v.format_text();
    assert!(text.contains("[PASS] g1"));
    assert!(text.contains("[FAIL] g2"));
    assert!(text.contains("[NOT_RUN] g3"));
    assert!(text.contains("required_floor: FAIL"));
}

#[test]
fn p8_unsupported_tier_visibility_or_zero_clauses_exits_3_naming_target() {
    let bad_tier = GC.replace("tier: graded", "tier: adaptive");
    let e_tier = judge_contract(&bad_tier, EV_PASS).expect_err("unsupported tier");
    assert_eq!(e_tier.exit_code(), 3);
    assert!(matches!(e_tier, GradeError::Unsupported(_)));
    assert!(e_tier.to_string().contains("adaptive"));

    let bad_vis = GC.replace("visibility: private", "visibility: secret");
    let e_vis = judge_contract(&bad_vis, EV_PASS).expect_err("unsupported visibility");
    assert_eq!(e_vis.exit_code(), 3);
    assert!(matches!(e_vis, GradeError::Unsupported(_)));
    let msg = e_vis.to_string();
    assert!(msg.contains("g3") && msg.contains("secret"));

    let prac_priv = GC.replace("tier: graded", "tier: practice");
    let e_pp = judge_contract(&prac_priv, EV_PASS).expect_err("private in practice");
    assert_eq!(e_pp.exit_code(), 3);
    assert!(e_pp.to_string().contains("g3"));

    let mut c = parse_grading_contract(GC).expect("parse gc");
    c.clauses.clear();
    let e_zero = judge_facts(
        &c,
        &contract_sha256(GC),
        &"a".repeat(64),
        &contract_sha256(EV_PASS),
        &BTreeMap::new(),
    )
    .expect_err("zero graded clauses");
    assert_eq!(e_zero.exit_code(), 3);
}

#[test]
fn evidence_pass_exits_0_with_deterministic_text_verdict() {
    let v1 = judge_contract(GC, EV_PASS).expect("passing evidence");
    let v2 = judge_contract(GC, EV_PASS).expect("deterministic re-run");
    assert_eq!(v1, v2);
    assert_eq!(v1.exit_code(), 0);
    assert!(v1.passed);
    assert!(v1.required_floor_passed);
    assert_eq!(v1.earned_points, 100);
    assert_eq!(v1.total_points, 100);

    let t1 = v1.format_text();
    let t2 = v2.format_text();
    assert_eq!(t1, t2);
    assert!(t1.contains("PASS"));
    assert!(t1.contains("40/40"));
    assert!(t1.contains("20/20"));
    assert!(t1.contains("100/100"));
    assert!(t1.contains("80.0%"));
    assert!(t1.contains("required_floor: PASS"));
    assert!(t1.contains("build failed"));
    assert!(t1.contains("run cargo check"));
    assert!(t1.contains(&contract_sha256(GC)));
    assert!(t1.contains(&"a".repeat(64)));
    assert!(t1.contains(&contract_sha256(EV_PASS)));
}

#[test]
fn passing_required_and_pass_mark_with_optional_fail_exits_0() {
    let mut facts = BTreeMap::new();
    facts.insert("c1".into(), true);
    facts.insert("c2".into(), true);
    facts.insert("c3".into(), false);
    let c = parse_grading_contract(GC).expect("parse gc");
    let v = judge_facts(
        &c,
        &contract_sha256(GC),
        &"b".repeat(64),
        &"c".repeat(64),
        &facts,
    )
    .expect("judged pass");
    assert_eq!(v.earned_points, 80);
    assert_eq!(v.exit_code(), 0);
    assert!(v.passed);
    assert!(v.required_floor_passed);
    assert_eq!(v.clauses[2].status, ClauseStatus::Fail);
}

#[test]
fn below_pass_mark_with_required_passing_and_malformed_inputs() {
    let high_mark_gc = GC.replace("pass_mark: 0.8", "pass_mark: 0.9");
    let c = parse_grading_contract(&high_mark_gc).expect("parse high mark gc");
    let mut facts = BTreeMap::new();
    facts.insert("c1".into(), true);
    facts.insert("c2".into(), true);
    facts.insert("c3".into(), false);
    let v = judge_facts(
        &c,
        &contract_sha256(&high_mark_gc),
        &"b".repeat(64),
        &"c".repeat(64),
        &facts,
    )
    .expect("judged below pass mark");
    assert!(v.required_floor_passed);
    assert!(!v.passed);
    assert_eq!(v.exit_code(), 1);

    let e_yaml = judge_contract("not: [valid", EV_PASS).expect_err("malformed yaml");
    assert_eq!(e_yaml.exit_code(), 2);
    let e_nt = judge_contract(GC, "<unclosed> <pred> \"val\"").expect_err("malformed nt");
    assert_eq!(e_nt.exit_code(), 2);
    assert_eq!(GradeError::Unsupported("x".into()).exit_code(), 3);
}
