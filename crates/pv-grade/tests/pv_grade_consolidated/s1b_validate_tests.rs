use provable_contracts::ontology::ntriples;
use provable_contracts::ontology::shapes::{parse_shapes_str, validate};
use pv_grade::{
    check_grading_contract_against_behaviour, contract_graph, contract_sha256,
    validate_evidence_graph, GradeError, EVIDENCE_GRAPH_SHAPE_YAML, GRADE_NS,
    GRADING_CONTRACT_SHAPE_YAML,
};

const GC: &str = include_str!("../../fixtures/grading_contract.yaml");
const BC: &str = include_str!("../../fixtures/behaviour_contract.yaml");
const GC_ORPHAN: &str = include_str!("../../fixtures/grading_contract_orphan.yaml");
const EV_PASS: &str = include_str!("../../fixtures/evidence_pass.nt");
const EV_FAIL: &str = include_str!("../../fixtures/evidence_fail.nt");
const EV_EMPTY: &str = include_str!("../../fixtures/evidence_empty.nt");
const EV_HOSTILE: &str = include_str!("../../fixtures/evidence_hostile.nt");
const EV_SHA_MISMATCH: &str = include_str!("../../fixtures/evidence_sha_mismatch.nt");

#[test]
fn valid_grading_contract_and_pass_fail_evidence_validate() {
    let c = check_grading_contract_against_behaviour(GC, BC).expect("valid grading contract");
    assert_eq!(c.clauses.len(), 3);
    let gc_shape = parse_shapes_str("grading-contract", GRADING_CONTRACT_SHAPE_YAML)
        .expect("grading shape parses");
    assert!(validate(&contract_graph(&c), &gc_shape).conforms());

    let sha = contract_sha256(GC);
    let pass_facts = validate_evidence_graph(EV_PASS, &c.lab_id, &sha).expect("pass evidence");
    assert_eq!(pass_facts.get("c1"), Some(&true));
    assert_eq!(pass_facts.get("c2"), Some(&true));
    assert_eq!(pass_facts.get("c3"), Some(&true));

    let fail_facts = validate_evidence_graph(EV_FAIL, &c.lab_id, &sha).expect("fail evidence");
    assert_eq!(fail_facts.get("c1"), Some(&true));
    assert_eq!(fail_facts.get("c2"), Some(&false));
}

#[test]
fn g5_orphan_clause_fails_closed_naming_c999() {
    let err = check_grading_contract_against_behaviour(GC_ORPHAN, BC).expect_err("orphan");
    assert_eq!(err.exit_code(), 1);
    assert_eq!(err, GradeError::OrphanClause("g1".into(), "c999".into()));
    assert!(err.to_string().contains("c999"));
}

#[test]
fn tier_visibility_and_lab_id_rules_enforced() {
    let practice_public = GC
        .replace("tier: graded", "tier: practice")
        .replace("visibility: private", "visibility: public");
    assert!(check_grading_contract_against_behaviour(&practice_public, BC).is_ok());

    let practice_private = GC.replace("tier: graded", "tier: practice");
    assert!(matches!(
        check_grading_contract_against_behaviour(&practice_private, BC),
        Err(GradeError::ShapeViolation(_))
    ));

    let bad_tier = GC.replace("tier: graded", "tier: midterm");
    assert!(matches!(
        check_grading_contract_against_behaviour(&bad_tier, BC),
        Err(GradeError::ShapeViolation(_))
    ));

    let bad_vis = GC.replace("visibility: private", "visibility: hidden");
    assert!(matches!(
        check_grading_contract_against_behaviour(&bad_vis, BC),
        Err(GradeError::ShapeViolation(_))
    ));

    let wrong_lab = GC.replace("lab_id: lab-01", "lab_id: lab-02");
    assert!(matches!(
        check_grading_contract_against_behaviour(&wrong_lab, BC),
        Err(GradeError::ShapeViolation(_))
    ));
}

#[test]
fn p1_empty_evidence_and_p2_sha_mismatch_fail_closed() {
    let sha = contract_sha256(GC);
    let eg_shape = parse_shapes_str("evidence-graph", EVIDENCE_GRAPH_SHAPE_YAML)
        .expect("evidence shape parses");
    assert_eq!(
        validate(
            &ntriples::parse(EV_EMPTY).expect("empty evidence parses"),
            &eg_shape
        )
        .focus_nodes_n,
        0
    );

    let e1 = validate_evidence_graph(EV_EMPTY, "lab-01", &sha).expect_err("empty");
    assert_eq!((e1.exit_code(), e1), (3, GradeError::EmptyEvidence));

    let e2 = validate_evidence_graph(EV_SHA_MISMATCH, "lab-01", &sha).expect_err("sha mismatch");
    assert_eq!(e2.exit_code(), 3);
    assert!(matches!(e2, GradeError::ContractShaMismatch(_, _)));
}

#[test]
fn p3_g3_hostile_evidence_ignores_literal_pass_and_forbids_clock_hostname_random() {
    let sha = contract_sha256(GC);
    let facts = validate_evidence_graph(EV_HOSTILE, "lab-01", &sha).expect("hostile shape valid");
    assert!(
        facts.is_empty(),
        "hostile claim/networkEscape triples must produce zero passing clause facts: {facts:?}"
    );

    for bad_pred in ["clock", "hostname", "random"] {
        let bad = format!("{EV_PASS}<{GRADE_NS}ev/pass> <{GRADE_NS}{bad_pred}> \"val\" .\n");
        let err = validate_evidence_graph(&bad, "lab-01", &sha)
            .expect_err("forbidden clock/hostname/random predicate must fail");
        assert!(matches!(err, GradeError::ShapeViolation(_)), "got {err:?}");
    }
}

#[test]
fn evidence_limits_lab_mismatch_duplicate_focus_and_subclass_checks() {
    let sha = contract_sha256(GC);

    let no_limits = EV_PASS.replace(
        "<https://ont.paiml.dev/v1alpha1/grade/limitsApplied> \"true\"",
        "<https://ont.paiml.dev/v1alpha1/grade/limitsApplied> \"false\"",
    );
    assert!(matches!(
        validate_evidence_graph(&no_limits, "lab-01", &sha),
        Err(GradeError::ShapeViolation(_))
    ));

    assert!(matches!(
        validate_evidence_graph(EV_PASS, "other-lab", &sha),
        Err(GradeError::ShapeViolation(_))
    ));

    let dup_focus = format!(
        "{EV_PASS}{}",
        EV_PASS
            .replace("/ev/pass>", "/ev/pass2>")
            .replace("/fact/pass/", "/fact/pass2/")
    );
    assert!(matches!(
        validate_evidence_graph(&dup_focus, "lab-01", &sha),
        Err(GradeError::ShapeViolation(_))
    ));

    let dup_passed = format!(
        "{EV_PASS}<{GRADE_NS}fact/pass/1> <{GRADE_NS}passed> \"false\"^^<http://www.w3.org/2001/XMLSchema#boolean> .\n"
    );
    assert!(matches!(
        validate_evidence_graph(&dup_passed, "lab-01", &sha),
        Err(GradeError::ShapeViolation(_) | GradeError::Malformed(_))
    ));

    let sub_nt = format!(
        "{}<{GRADE_NS}CustomEvidence> <http://www.w3.org/2000/01/rdf-schema#subClassOf> <{GRADE_NS}EvidenceGraph> .\n",
        EV_PASS.replace("<https://ont.paiml.dev/v1alpha1/grade/EvidenceGraph>", "<https://ont.paiml.dev/v1alpha1/grade/CustomEvidence>")
    );
    let sub_facts = validate_evidence_graph(&sub_nt, "lab-01", &sha).expect("subclass valid");
    assert_eq!(sub_facts.get("c1"), Some(&true));
}
