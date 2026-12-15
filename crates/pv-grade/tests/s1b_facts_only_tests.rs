use pv_grade::{
    contract_sha256, judge_contract, CaseStatus, ClauseStatus, EvidenceBuilder, GradeError,
};

const CONTRACT: &str = r#"
lab_id: lab-facts
tier: graded
pass_mark: 0.5
clauses:
  - id: c1
    behaviour_clause_id: b1
    points: 50
    required: true
    visibility: public
    message: b1 must pass
  - id: c2
    behaviour_clause_id: b2
    points: 50
    required: false
    visibility: private
    message: b2 optional
"#;

#[test]
fn judge_alone_decides_pass_and_fail_from_facts_only_evidence() {
    let csha = contract_sha256(CONTRACT);
    let ssha = contract_sha256("sub-1");
    let mut b = EvidenceBuilder::new("rust-runner", "0.78.0", "lab-facts", &csha, &ssha, true)
        .expect("builder");
    b.record_case("b1", CaseStatus::Ran, 0, "ok")
        .expect("b1")
        .record_case("b2", CaseStatus::TimedOut, 0, "timeout")
        .expect("b2");

    let nt = b.to_ntriples().expect("nt");
    let v = judge_contract(CONTRACT, &nt).expect("judge facts-only");
    assert!(
        v.passed,
        "b1 passed (50/100 == 0.5 pass_mark, required satisfied)"
    );
    assert_eq!(v.clauses[0].status, ClauseStatus::Pass);
    assert_eq!(v.clauses[1].status, ClauseStatus::Fail);

    // Non-zero exit code with CaseStatus::Ran must fail
    let mut b_fail = EvidenceBuilder::new("rust-runner", "0.78.0", "lab-facts", &csha, &ssha, true)
        .expect("builder");
    b_fail
        .record_case("b1", CaseStatus::Ran, 1, "boom")
        .expect("b1");
    let v_fail = judge_contract(CONTRACT, &b_fail.to_ntriples().expect("nt")).expect("judge");
    assert!(!v_fail.passed);
    assert_eq!(v_fail.clauses[0].status, ClauseStatus::Fail);
}

#[test]
fn judge_rejects_runner_supplied_verdict_predicate_and_mixed_facts() {
    let csha = contract_sha256(CONTRACT);
    let ssha = contract_sha256("sub-2");
    let mut b = EvidenceBuilder::new("rust-runner", "0.78.0", "lab-facts", &csha, &ssha, true)
        .expect("builder");
    b.record_case("b1", CaseStatus::Ran, 0, "ok").expect("b1");
    let nt = b.to_ntriples().expect("nt");

    let with_verdict = format!(
        "{nt}<https://ont.paiml.dev/v1alpha1/grade/fact/lab-facts/b1> <https://ont.paiml.dev/v1alpha1/grade/verdict> \"PASS\" .\n"
    );
    assert!(matches!(
        judge_contract(CONTRACT, &with_verdict),
        Err(GradeError::ShapeViolation(_))
    ));

    let with_both = format!(
        "{nt}<https://ont.paiml.dev/v1alpha1/grade/fact/lab-facts/b1> <https://ont.paiml.dev/v1alpha1/grade/passed> \"true\"^^<http://www.w3.org/2001/XMLSchema#boolean> .\n"
    );
    assert!(matches!(
        judge_contract(CONTRACT, &with_both),
        Err(GradeError::ShapeViolation(_))
    ));
}
