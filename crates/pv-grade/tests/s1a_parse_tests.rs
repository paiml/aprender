use provable_contracts::ontology::rdf::Term;
use provable_contracts::ontology::shapes::parse_shapes_str;
use pv_grade::{
    contract_sha256, parse_behaviour_contract, parse_evidence_ntriples, parse_grading_contract,
    GradeError, EVIDENCE_GRAPH_SHAPE_YAML, GRADE_NS, GRADING_CONTRACT_SHAPE_YAML,
};

const BEHAVIOUR_YAML: &str = "\
lab_id: lab-01
clauses:
  - {id: c1, description: builds cleanly}
  - {id: c2, description: unit tests pass}
  - {id: c3}
";

const GRADING_YAML: &str = "\
lab_id: lab-01
tier: graded
pass_mark: 0.8
clauses:
  - {id: g1, behaviour_clause_id: c1, points: 40, required: true, visibility: public, message: \"build failed\", hint: \"run cargo check\"}
  - {id: g2, behaviour_clause_id: c2, points: 40, required: true, visibility: public, message: \"unit tests failed\"}
  - {id: g3, behaviour_clause_id: c3, points: 20, required: false, visibility: private, message: \"edge cases failed\"}
";

const EVIDENCE_NT: &str = "\
<https://ont.paiml.dev/v1alpha1/grade/ev/pass> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://ont.paiml.dev/v1alpha1/grade/EvidenceGraph> .
<https://ont.paiml.dev/v1alpha1/grade/ev/pass> <https://ont.paiml.dev/v1alpha1/grade/runnerName> \"pv-runner\" .
<https://ont.paiml.dev/v1alpha1/grade/ev/pass> <https://ont.paiml.dev/v1alpha1/grade/runnerVersion> \"0.1.0\" .
<https://ont.paiml.dev/v1alpha1/grade/ev/pass> <https://ont.paiml.dev/v1alpha1/grade/labId> \"lab-01\" .
<https://ont.paiml.dev/v1alpha1/grade/ev/pass> <https://ont.paiml.dev/v1alpha1/grade/contractSha> \"be7384273ce7f944c987a7076f47c8ac29a5f75d73e144208dd7bfef6cb2efef\" .
<https://ont.paiml.dev/v1alpha1/grade/ev/pass> <https://ont.paiml.dev/v1alpha1/grade/submissionSha> \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\" .
<https://ont.paiml.dev/v1alpha1/grade/ev/pass> <https://ont.paiml.dev/v1alpha1/grade/limitsApplied> \"true\"^^<http://www.w3.org/2001/XMLSchema#boolean> .
<https://ont.paiml.dev/v1alpha1/grade/ev/pass> <https://ont.paiml.dev/v1alpha1/grade/fact> <https://ont.paiml.dev/v1alpha1/grade/fact/pass/1> .
<https://ont.paiml.dev/v1alpha1/grade/fact/pass/1> <https://ont.paiml.dev/v1alpha1/grade/clauseId> \"c1\" .
<https://ont.paiml.dev/v1alpha1/grade/fact/pass/1> <https://ont.paiml.dev/v1alpha1/grade/passed> \"true\"^^<http://www.w3.org/2001/XMLSchema#boolean> .
";

#[test]
fn embedded_shapes_parse_cleanly() {
    let g_shapes = parse_shapes_str("grading-contract", GRADING_CONTRACT_SHAPE_YAML)
        .expect("grading shape parses");
    assert!(!g_shapes.is_empty());
    let e_shapes = parse_shapes_str("evidence-graph", EVIDENCE_GRAPH_SHAPE_YAML)
        .expect("evidence shape parses");
    assert!(!e_shapes.is_empty());
}

#[test]
fn contract_sha256_is_deterministic_and_sensitive() {
    let h1 = contract_sha256(GRADING_YAML);
    let h2 = contract_sha256(GRADING_YAML);
    assert_eq!(h1.len(), 64);
    assert!(h1.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(h1, h2);
    assert_ne!(h1, contract_sha256(&format!("{GRADING_YAML}\n")));
}

#[test]
fn error_exit_codes_match_contract() {
    assert_eq!(GradeError::Malformed("bad".into()).exit_code(), 2);
    assert_eq!(GradeError::EmptyEvidence.exit_code(), 3);
    assert_eq!(
        GradeError::ContractShaMismatch("a".into(), "b".into()).exit_code(),
        3
    );
    assert_eq!(GradeError::ShapeViolation("v".into()).exit_code(), 1);
    assert_eq!(
        GradeError::OrphanClause("g1".into(), "c9".into()).exit_code(),
        1
    );
}

#[test]
fn parse_behaviour_contract_valid_and_invalid() {
    let b = parse_behaviour_contract(BEHAVIOUR_YAML).expect("valid behaviour yaml");
    assert_eq!(b.lab_id, "lab-01");
    assert_eq!(b.clauses.len(), 3);
    assert_eq!(b.clauses[0].description.as_deref(), Some("builds cleanly"));
    assert_eq!(b.clauses[2].description, None);

    assert!(matches!(
        parse_behaviour_contract(""),
        Err(GradeError::Malformed(_))
    ));
    assert!(matches!(
        parse_behaviour_contract("lab_id: \"   \"\nclauses: [{id: c1}]\n"),
        Err(GradeError::Malformed(_))
    ));
    assert!(matches!(
        parse_behaviour_contract("lab_id: lab-01\nclauses: []\n"),
        Err(GradeError::Malformed(_))
    ));
    assert!(matches!(
        parse_behaviour_contract("lab_id: lab-01\nclauses: [{id: c1}, {id: c1}]\n"),
        Err(GradeError::Malformed(_))
    ));
    assert!(matches!(
        parse_behaviour_contract("lab_id: lab-01\nextra: 1\nclauses: [{id: c1}]\n"),
        Err(GradeError::Malformed(_))
    ));
}

#[test]
fn parse_grading_contract_valid_and_refusals() {
    let g = parse_grading_contract(GRADING_YAML).expect("valid grading yaml");
    assert_eq!(g.lab_id, "lab-01");
    assert_eq!(g.tier, "graded");
    assert!((g.pass_mark - 0.8).abs() < f64::EPSILON);
    assert_eq!(g.clauses.len(), 3);
    assert_eq!(g.clauses[0].hint.as_deref(), Some("run cargo check"));
    assert_eq!(g.clauses[2].hint, None);

    for bad in [
        "not: [valid",
        "lab_id: \"\"\ntier: graded\npass_mark: 0.8\nclauses: []\n",
        "lab_id: lab-01\ntier: graded\npass_mark: 1.5\nclauses: []\n",
        "lab_id: lab-01\ntier: graded\npass_mark: .nan\nclauses: []\n",
        "lab_id: lab-01\ntier: graded\npass_mark: 0.5\nunknown: true\nclauses: []\n",
        "lab_id: lab-01\ntier: graded\npass_mark: 0.5\nclauses:\n  - {id: g1, behaviour_clause_id: c1, points: 0, required: true, visibility: public, message: m}\n",
        "lab_id: lab-01\ntier: graded\npass_mark: 0.5\nclauses:\n  - {id: g1, behaviour_clause_id: c1, points: 50, required: true, visibility: public, message: m}\n  - {id: g1, behaviour_clause_id: c2, points: 50, required: true, visibility: public, message: m}\n",
        "lab_id: lab-01\ntier: graded\npass_mark: 0.5\nclauses:\n  - {id: g1, behaviour_clause_id: c1, points: 50, required: true, visibility: public, message: m}\n  - {id: g2, behaviour_clause_id: c1, points: 50, required: true, visibility: public, message: m}\n",
    ] {
        assert!(
            matches!(parse_grading_contract(bad), Err(GradeError::Malformed(_))),
            "expected Malformed for {bad:?}"
        );
    }
}

#[test]
fn parse_evidence_ntriples_valid_empty_and_malformed() {
    let g = parse_evidence_ntriples(EVIDENCE_NT).expect("valid evidence ntriples");
    assert_eq!(g.len(), 10);
    let instances = g.instances_of(&format!("{GRADE_NS}EvidenceGraph"));
    assert_eq!(instances.len(), 1);
    let subj = format!("{GRADE_NS}ev/pass");
    assert_eq!(
        g.objects(&subj, &format!("{GRADE_NS}labId")),
        vec![&Term::string("lab-01")]
    );

    assert!(matches!(
        parse_evidence_ntriples("# empty evidence graph\n   \n"),
        Err(GradeError::EmptyEvidence)
    ));
    assert!(matches!(
        parse_evidence_ntriples("<unclosed> <pred> \"val\""),
        Err(GradeError::Malformed(_))
    ));
}
