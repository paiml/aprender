use pv_grade::{contract_sha256, find_dead_clauses, starter_compiles, CaseStatus, EvidenceBuilder};

const CONTRACT: &str = r#"
lab_id: lab-ds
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
    message: b2 must fail in at least one planted fault
"#;

#[test]
fn find_dead_clauses_identifies_never_failing_clauses() {
    let csha = contract_sha256(CONTRACT);
    let ssha = contract_sha256("s1");
    let mut b = EvidenceBuilder::new("r", "0.78.0", "lab-ds", &csha, &ssha, true).expect("b");
    b.record_case("b1", CaseStatus::Ran, 1, "fail")
        .expect("b1")
        .record_case("b2", CaseStatus::Ran, 0, "always passes")
        .expect("b2");
    let nt = b.to_ntriples().expect("nt");

    let dead = find_dead_clauses(CONTRACT, &[nt.as_str()]).expect("dead");
    assert_eq!(dead, vec!["b2".to_string()]);

    let mut b2 = EvidenceBuilder::new("r", "0.78.0", "lab-ds", &csha, &ssha, true).expect("b2");
    b2.record_case("b1", CaseStatus::Ran, 0, "ok")
        .expect("b1")
        .record_case("b2", CaseStatus::Ran, 1, "fails now")
        .expect("b2");
    let nt2 = b2.to_ntriples().expect("nt2");
    let dead_none = find_dead_clauses(CONTRACT, &[nt.as_str(), nt2.as_str()]).expect("none");
    assert!(dead_none.is_empty());
}

#[test]
fn starter_compiles_rejects_compile_failed_starter_evidence() {
    let csha = contract_sha256(CONTRACT);
    let ssha = contract_sha256("starter");

    let mut ok_b = EvidenceBuilder::new("r", "0.78.0", "lab-ds", &csha, &ssha, true).expect("b");
    ok_b.record_case("b1", CaseStatus::Ran, 1, "test fail")
        .expect("b1");
    assert!(starter_compiles(&ok_b.to_ntriples().expect("nt")).expect("ok"));

    let mut bad_b = EvidenceBuilder::new("r", "0.78.0", "lab-ds", &csha, &ssha, true).expect("b");
    bad_b
        .record_case("b1", CaseStatus::CompileFailed, 101, "error[E0425]")
        .expect("b1");
    assert!(!starter_compiles(&bad_b.to_ntriples().expect("nt")).expect("compile fail"));
}
