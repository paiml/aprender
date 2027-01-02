//! Popperian integration tests for PVSHACL-002 Phase 1 PR-2:
//! - Constraint-synthesized isolated positive & negative controls (incl. `maxCount: 0`,
//!   `minCount`, value constraints, `closed: true`, and `sh:sparql` companion fixtures)
//! - Focus-count shrink alerts for armed shapes
//! - Per-constraint evaluation counters (`evaluated`, `value_nodes`, `violations`) + vacuity detection
//! - Fingerprint-locked soft-arming (existing pass, burn-down pass, new/swapped violation fail)
//! - Wave-1 arming candidate selection (`pr`-scoped, 0 violations, 0 warnings, focus >= 1)
//! - Deterministic SARIF 2.1.0 report serialization (`ValidationReport::to_sarif`)

use std::collections::{BTreeMap, BTreeSet};

use provable_contracts::ontology::arming::ArmedShapes;
use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::rdf::{BlankAllocator, Graph, Term, RDF_TYPE};
use provable_contracts::ontology::shacl_controls::{
    detect_focus_shrink, run_shape_controls, synthesize_negative_control,
    synthesize_positive_control, verify_sparql_control_fixture, ControlStrategy,
    SparqlControlFixture,
};
use provable_contracts::ontology::shacl_known::SH_NS;
use provable_contracts::ontology::shacl_parse_rdf::parse_rdf_shapes;
use provable_contracts::ontology::shacl_ratchet::{
    check_soft_armed, wave1_arming_candidates, ShapeScope, SoftArmedBaseline, ViolationFingerprint,
    ViolationRecord,
};
use provable_contracts::ontology::shacl_report::{Severity, ValidationReport, ValidationResult};
use provable_contracts::ontology::shapes;
use provable_contracts::ontology::stats::collect_stats;
use provable_contracts::ontology::turtle_parse::{self, Source, Texts};

fn parse_ttl(src: &str) -> Graph {
    let mut blanks = BlankAllocator::new();
    turtle_parse::read(
        src,
        "test.ttl",
        Source::Turtle(None),
        Texts::Any,
        &mut blanks,
    )
    .expect("valid turtle")
}

#[test]
fn max_count_zero_shape_synthesizes_firing_positive_and_conforming_negative_controls() {
    let doc: serde_yaml::Value = serde_yaml::from_str(
        r#"
shapes:
  - id: ladder-green
    targetClass: ont:Rung
    properties:
      - path: ont:notRunCell
        maxCount: 0
"#,
    )
    .expect("yaml");
    let parsed = shapes::parse_shapes("ladder-green", &doc).expect("valid shape");
    let (pos_graph, strategy) = synthesize_positive_control(&parsed[0]);
    assert_eq!(strategy, ControlStrategy::MaxCountOverflow);
    let pos_report = shapes::validate(&pos_graph, &parsed);
    assert!(
        !pos_report.conforms(),
        "isolated maxCount: 0 positive control must fire"
    );

    let neg_graph = synthesize_negative_control(&parsed[0]);
    let neg_report = shapes::validate(&neg_graph, &parsed);
    assert!(
        neg_report.conforms(),
        "isolated maxCount: 0 negative control must conform: {:?}",
        neg_report.results
    );

    let results = run_shape_controls(&parsed);
    assert_eq!(results.len(), 1);
    assert!(results[0].positive_control_fired);
    assert!(results[0].negative_control_conformed);
}

#[test]
fn min_count_and_value_constraint_shapes_synthesize_isolated_controls() {
    let doc: serde_yaml::Value = serde_yaml::from_str(
        r#"
shapes:
  - id: contract-core
    targetClass: ont:Contract
    properties:
      - path: ont:id
        minCount: 1
        datatype: xsd:string
      - path: ont:status
        minCount: 1
        in: ["active", "deprecated"]
  - id: closed-only
    targetClass: ont:ClosedEntity
    closed: true
    properties:
      - path: ont:label
        datatype: xsd:string
"#,
    )
    .expect("yaml");
    let parsed = shapes::parse_shapes("suite", &doc).expect("valid shapes");
    let results = run_shape_controls(&parsed);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].strategy, ControlStrategy::MinCountOmission);
    assert!(results[0].positive_control_fired);
    assert!(results[0].negative_control_conformed);
    assert_eq!(
        results[1].strategy,
        ControlStrategy::ValueConstraintViolation
    );
    assert!(results[1].positive_control_fired);
    assert!(results[1].negative_control_conformed);
}

#[test]
fn sparql_companion_fixture_verifies_positive_and_negative_controls_isolated() {
    let shapes_ttl = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:NoSelfLoop a sh:NodeShape ;
    sh:targetClass ex:Node ;
    sh:sparql [
        sh:message "self-loop forbidden" ;
        sh:select """
            PREFIX ex: <http://example.org/>
            SELECT $this WHERE { $this ex:edge $this . }
        """ ;
    ] .
"#;
    let shapes_idx = TripleIndex::from_graph(&parse_ttl(shapes_ttl));

    let mut pos_graph = Graph::new();
    pos_graph.insert(
        "http://example.org/n1",
        RDF_TYPE,
        Term::iri("http://example.org/Node"),
    );
    pos_graph.insert(
        "http://example.org/n1",
        "http://example.org/edge",
        Term::iri("http://example.org/n1"),
    );

    let mut neg_graph = Graph::new();
    neg_graph.insert(
        "http://example.org/n1",
        RDF_TYPE,
        Term::iri("http://example.org/Node"),
    );
    neg_graph.insert(
        "http://example.org/n1",
        "http://example.org/edge",
        Term::iri("http://example.org/n2"),
    );

    let fixture = SparqlControlFixture {
        shape_iri: "http://example.org/NoSelfLoop".to_owned(),
        positive_graph: pos_graph,
        negative_graph: neg_graph,
    };
    let outcome = verify_sparql_control_fixture(&shapes_idx, &fixture).expect("sparql fixture");
    assert_eq!(outcome.strategy, ControlStrategy::SparqlCompanionFixture);
    assert!(outcome.positive_control_fired);
    assert!(outcome.negative_control_conformed);
}

#[test]
fn focus_shrink_alerts_flag_armed_shrinks_and_ignore_unarmed_or_growth() {
    let baseline = BTreeMap::from([
        ("shape-a".to_owned(), 10usize),
        ("shape-b".to_owned(), 5usize),
        ("shape-unarmed".to_owned(), 20usize),
    ]);
    let current = BTreeMap::from([
        ("shape-a".to_owned(), 8usize),
        ("shape-b".to_owned(), 7usize),
        ("shape-unarmed".to_owned(), 1usize),
    ]);
    let arming = ArmedShapes::Listed(vec!["shape-a".to_owned(), "shape-b".to_owned()]);
    let alerts = detect_focus_shrink(&baseline, &current, &arming);
    assert_eq!(alerts.len(), 1);
    assert_eq!(alerts[0].shape_id, "shape-a");
    assert_eq!(alerts[0].baseline_focus, 10);
    assert_eq!(alerts[0].current_focus, 8);
}

#[test]
fn constraint_counters_track_evaluated_value_nodes_and_vacuity() {
    let shapes_ttl = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:ActiveShape a sh:NodeShape ;
    sh:targetClass ex:Item ;
    sh:property [
        sh:path ex:label ;
        sh:minCount 1 ;
        sh:datatype xsd:string ;
    ] .

ex:EmptyShape a sh:NodeShape ;
    sh:targetClass ex:Missing ;
    sh:property [
        sh:path ex:code ;
        sh:minCount 1 ;
    ] .
"#;
    let data_ttl = r#"
@prefix ex: <http://example.org/> .

ex:i1 a ex:Item ; ex:label "alpha" .
ex:i2 a ex:Item ; ex:label "beta", "gamma" .
"#;
    let shapes_idx = TripleIndex::from_graph(&parse_ttl(shapes_ttl));
    let parsed = parse_rdf_shapes(&shapes_idx).expect("parse shapes");
    let data_idx = TripleIndex::from_graph(&parse_ttl(data_ttl));

    let stats = collect_stats(&data_idx, &parsed, &ValidationReport::default(), 7);
    assert!(
        !stats.constraint_counters.is_empty(),
        "constraint_counters must be populated"
    );
    let min_count = stats
        .constraint_counters
        .iter()
        .find(|c| c.component == "sh:MinCountConstraintComponent" && c.evaluated == 2)
        .expect("active shape minCount counter");
    assert_eq!(
        min_count.value_nodes, 3,
        "two items carry three ex:label values"
    );
    assert_eq!(min_count.violations, 0);

    let vacuous = stats.vacuous_constraints();
    assert!(
        vacuous
            .iter()
            .any(|v| v.contains("sh:MinCountConstraintComponent")),
        "EmptyShape must be surfaced in vacuous_constraints: {vacuous:?}"
    );
}

#[test]
fn soft_armed_fingerprints_allow_burndown_and_reject_new_or_swapped_violations() {
    let v1 = ViolationRecord {
        shape_iri: "urn:pv:shape:debt".to_owned(),
        focus: "urn:pv:node:1".to_owned(),
        path: Some("urn:pv:prop:p".to_owned()),
        value: Some("\"bad1\"".to_owned()),
        component: format!("{SH_NS}PatternConstraintComponent"),
        severity: Severity::Violation,
    };
    let v2 = ViolationRecord {
        shape_iri: "urn:pv:shape:debt".to_owned(),
        focus: "urn:pv:node:2".to_owned(),
        path: Some("urn:pv:prop:p".to_owned()),
        value: Some("\"bad2\"".to_owned()),
        component: format!("{SH_NS}PatternConstraintComponent"),
        severity: Severity::Violation,
    };
    let v3 = ViolationRecord {
        shape_iri: "urn:pv:shape:debt".to_owned(),
        focus: "urn:pv:node:3".to_owned(),
        path: Some("urn:pv:prop:p".to_owned()),
        value: Some("\"bad3\"".to_owned()),
        component: format!("{SH_NS}PatternConstraintComponent"),
        severity: Severity::Violation,
    };

    assert_ne!(
        ViolationFingerprint::compute(&v1),
        ViolationFingerprint::compute(&v2)
    );
    let baseline = SoftArmedBaseline::from_records(&[v1.clone(), v2.clone()]);

    // Exact match passes with 0 burn-down.
    let same = check_soft_armed(&baseline, &[v1.clone(), v2.clone()]);
    assert!(same.is_ok());
    assert!(same.burned_down.is_empty());

    // Burn-down (v2 fixed) passes and records burned_down = 1.
    let burned = check_soft_armed(&baseline, &[v1.clone()]);
    assert!(burned.is_ok());
    assert_eq!(burned.burned_down.get("urn:pv:shape:debt"), Some(&1));

    // Adding a new violation v3 FAILS closed.
    let added = check_soft_armed(&baseline, &[v1.clone(), v2.clone(), v3.clone()]);
    assert!(!added.is_ok());
    assert_eq!(added.new_violations.len(), 1);

    // Swapping v2 -> v3 (same total count!) still FAILS closed.
    let swapped = check_soft_armed(&baseline, &[v1, v3]);
    assert!(!swapped.is_ok());
    assert_eq!(swapped.new_violations.len(), 1);

    // JSON round-trip via SoftArmedBaseline::from_baseline_json.
    let fp_json = serde_json::json!({
        "armed_shapes": ["ont-shapes-v1"],
        "soft_armed_fingerprints": {
            "urn:pv:shape:debt": baseline.shape_fingerprints["urn:pv:shape:debt"]
                .iter()
                .cloned()
                .collect::<Vec<_>>()
        }
    })
    .to_string();
    let parsed = SoftArmedBaseline::from_baseline_json(Some(&fp_json)).expect("valid json");
    assert_eq!(parsed, baseline);
    assert_eq!(
        SoftArmedBaseline::from_baseline_json(Some(r#"{"armed_shapes":[]}"#)).expect("absent ok"),
        SoftArmedBaseline::default()
    );
}

#[test]
fn wave1_arming_candidates_requires_pr_scope_zero_violations_zero_warnings_and_focus_ge_1() {
    let focus = BTreeMap::from([
        ("clean-pr".to_owned(), 12usize),
        ("default-pr".to_owned(), 3usize),
        ("zero-focus".to_owned(), 0usize),
        ("has-violation".to_owned(), 5usize),
        ("has-warning".to_owned(), 5usize),
        ("release-only".to_owned(), 8usize),
        ("manual-only".to_owned(), 4usize),
    ]);
    let violations = BTreeMap::from([("has-violation".to_owned(), 1usize)]);
    let warnings = BTreeMap::from([("has-warning".to_owned(), 2usize)]);
    let scopes = BTreeMap::from([
        ("clean-pr".to_owned(), ShapeScope::Pr),
        ("release-only".to_owned(), ShapeScope::Release),
        ("manual-only".to_owned(), ShapeScope::Manual),
    ]);

    let candidates = wave1_arming_candidates(&focus, &violations, &warnings, &scopes);
    assert_eq!(
        candidates,
        vec!["clean-pr".to_owned(), "default-pr".to_owned()]
    );
}

#[test]
fn validation_report_to_sarif_is_valid_deterministic_2_1_0() {
    let report = ValidationReport {
        results: vec![
            ValidationResult {
                focus_node: Term::iri("http://example.org/n1"),
                result_path: Some(Term::iri("http://example.org/name")),
                value: Some(Term::string("bad")),
                source_shape: Term::iri("http://example.org/S1"),
                source_constraint_component: format!("{SH_NS}PatternConstraintComponent"),
                severity: Severity::Violation,
                message: Some("pattern mismatch".to_owned()),
            },
            ValidationResult {
                focus_node: Term::iri("http://example.org/n2"),
                result_path: None,
                value: None,
                source_shape: Term::iri("http://example.org/S2"),
                source_constraint_component: format!("{SH_NS}MinCountConstraintComponent"),
                severity: Severity::Warning,
                message: None,
            },
            ValidationResult {
                focus_node: Term::iri("http://example.org/n3"),
                result_path: None,
                value: None,
                source_shape: Term::iri("http://example.org/S3"),
                source_constraint_component: format!("{SH_NS}InfoConstraintComponent"),
                severity: Severity::Info,
                message: Some("advisory".to_owned()),
            },
        ],
    };

    let sarif_a = report.to_sarif();
    let sarif_b = report.to_sarif();
    assert_eq!(
        sarif_a, sarif_b,
        "SARIF serialization must be deterministic"
    );

    let doc: serde_json::Value = serde_json::from_str(&sarif_a).expect("valid JSON");
    assert_eq!(doc["version"], "2.1.0");
    assert_eq!(doc["runs"][0]["tool"]["driver"]["name"], "pv");
    let results = doc["runs"][0]["results"].as_array().expect("results array");
    assert_eq!(results.len(), 3);
    let levels: BTreeSet<&str> = results.iter().filter_map(|r| r["level"].as_str()).collect();
    assert_eq!(levels, BTreeSet::from(["error", "warning", "note"]));
}
