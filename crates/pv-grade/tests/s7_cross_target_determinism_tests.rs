use pv_grade::{
    contract_sha256, format_verdict, judge_contract, CaseStatus, EvidenceBuilder, VerdictFormat,
};

const CONTRACT: &str = r#"
lab_id: lab-det
tier: graded
pass_mark: 0.75
clauses:
  - id: c1
    behaviour_clause_id: b1
    points: 75
    required: true
    visibility: public
    message: b1 required
  - id: c2
    behaviour_clause_id: b2
    points: 25
    required: false
    visibility: private
    message: b2 optional
"#;

#[test]
fn cross_target_verdict_formatting_is_byte_identical_across_repeated_runs() {
    let csha = contract_sha256(CONTRACT);
    let ssha = contract_sha256("deterministic-submission");

    let run = || {
        let mut b = EvidenceBuilder::new("rust-runner", "0.78.0", "lab-det", &csha, &ssha, true)
            .expect("builder");
        b.record_case("b2", CaseStatus::Ran, 1, "mismatch")
            .expect("b2")
            .record_case("b1", CaseStatus::Ran, 0, "ok")
            .expect("b1");
        let nt = b.to_ntriples().expect("nt");
        let v = judge_contract(CONTRACT, &nt).expect("verdict");
        (
            nt,
            format_verdict(&v, VerdictFormat::Json).expect("json"),
            format_verdict(&v, VerdictFormat::Text).expect("text"),
        )
    };

    let (nt1, j1, t1) = run();
    let (nt2, j2, t2) = run();
    assert_eq!(nt1, nt2);
    assert_eq!(j1, j2);
    assert_eq!(t1, t2);
    assert_eq!(contract_sha256(&j1), contract_sha256(&j2));
    assert_eq!(contract_sha256(&t1), contract_sha256(&t2));
}
