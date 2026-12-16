use pv_grade::{contract_sha256, parse_evidence_ntriples, CaseStatus, EvidenceBuilder, GradeError};

fn hex(seed: &str) -> String {
    contract_sha256(seed)
}

#[test]
fn evidence_builder_emits_deterministic_facts_without_verdict_strings() {
    let csha = hex("contract");
    let ssha = hex("submission");
    let mut b1 = EvidenceBuilder::new("rust-runner", "0.78.0", "lab-01", &csha, &ssha, true)
        .expect("valid builder");
    b1.record_case("b2", CaseStatus::Ran, 1, "assertion failed")
        .expect("b2")
        .record_case("b1", CaseStatus::Ran, 0, "ok")
        .expect("b1");

    let mut b2 = EvidenceBuilder::new("rust-runner", "0.78.0", "lab-01", &csha, &ssha, true)
        .expect("valid builder");
    b2.record_case("b1", CaseStatus::Ran, 0, "ok")
        .expect("b1")
        .record_case("b2", CaseStatus::Ran, 1, "assertion failed")
        .expect("b2");

    let nt1 = b1.to_ntriples().expect("emit nt1");
    let nt2 = b2.to_ntriples().expect("emit nt2");
    assert_eq!(
        nt1, nt2,
        "insertion order must not change canonical N-Triples"
    );
    assert!(
        !nt1.contains("\"PASS\""),
        "runner must never emit PASS verdict string"
    );
    assert!(
        !nt1.contains("\"FAIL\""),
        "runner must never emit FAIL verdict string"
    );
    assert!(
        !nt1.contains("grade/passed"),
        "facts-only emitter must not emit grade:passed"
    );
    assert!(nt1.contains(&contract_sha256("ok")));
    assert!(nt1.contains("runStatus"));
    assert!(nt1.contains("exitCodeSigned"));

    let g = parse_evidence_ntriples(&nt1).expect("parse emitted N-Triples");
    assert!(!g.is_empty());
}

#[test]
fn evidence_builder_rejects_invalid_metadata_and_empty_facts() {
    let csha = hex("c");
    let ssha = hex("s");
    assert!(matches!(
        EvidenceBuilder::new("", "0.78.0", "lab", &csha, &ssha, true),
        Err(GradeError::Malformed(_))
    ));
    assert!(matches!(
        EvidenceBuilder::new("r", "0.78.0", "lab", "short", &ssha, true),
        Err(GradeError::Malformed(_))
    ));
    assert!(matches!(
        EvidenceBuilder::new("r", "0.78.0", "lab", &csha, "UPPER".repeat(16), true),
        Err(GradeError::Malformed(_))
    ));
    let mut b = EvidenceBuilder::new("r", "0.78.0", "lab", &csha, &ssha, true).expect("ok");
    assert_eq!(b.to_ntriples(), Err(GradeError::EmptyEvidence));
    assert!(matches!(
        b.record_case("  ", CaseStatus::Ran, 0, ""),
        Err(GradeError::Malformed(_))
    ));
}

#[test]
fn evidence_builder_refuses_duplicate_clause_id_so_timed_out_cannot_be_masked() {
    let csha = hex("c");
    let ssha = hex("s");
    let mut b = EvidenceBuilder::new("r", "0.78.0", "lab", &csha, &ssha, true).expect("ok");
    b.record_case("C1", CaseStatus::TimedOut, 124, "timeout")
        .expect("first fact accepted");
    let err = b
        .record_case("C1", CaseStatus::Ran, 0, "later pass")
        .expect_err("duplicate clause_id must be refused");
    assert!(
        matches!(&err, GradeError::Malformed(m) if m.contains("duplicate clause_id")),
        "expected duplicate clause_id error, got: {err:?}"
    );
    let nt = b
        .to_ntriples()
        .expect("graph still preserves original fact");
    assert!(
        nt.contains("\"timed_out\""),
        "original TimedOut must remain"
    );
    assert!(!nt.contains("\"ran\""), "duplicate Ran must not overwrite");
}

#[test]
fn case_status_canonical_strings_cover_all_variants() {
    assert_eq!(CaseStatus::Ran.as_str(), "ran");
    assert_eq!(CaseStatus::TimedOut.as_str(), "timed_out");
    assert_eq!(CaseStatus::OutputCapped.as_str(), "output_capped");
    assert_eq!(CaseStatus::CompileFailed.as_str(), "compile_failed");
    assert_eq!(CaseStatus::NetworkBlocked.as_str(), "network_blocked");
}
