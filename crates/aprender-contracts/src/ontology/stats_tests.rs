use super::*;
use crate::ontology::rdf::{BlankAllocator, Graph, Term};
use crate::ontology::shacl_parse_rdf::parse_rdf_shapes;
use crate::ontology::shacl_report::{Severity, ValidationReport, ValidationResult};
use crate::ontology::turtle_parse::{self, Source, Texts};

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

const SHAPES_TTL: &str = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:PersonShape a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:property [
        sh:path ex:name ;
        sh:minCount 1 ;
        sh:datatype xsd:string ;
    ] .
"#;

const DATA_TTL: &str = r#"
@prefix ex: <http://example.org/> .

ex:alice a ex:Person ;
    ex:name "Alice" .
ex:bob a ex:Person .
"#;

#[test]
fn collect_stats_counts_graph_shapes_and_severities() {
    let data = TripleIndex::from_graph(&parse_ttl(DATA_TTL));
    let shapes_idx = TripleIndex::from_graph(&parse_ttl(SHAPES_TTL));
    let shapes = parse_rdf_shapes(&shapes_idx).expect("parse shapes");

    let report = ValidationReport {
        results: vec![
            ValidationResult {
                focus_node: Term::iri("http://example.org/bob"),
                result_path: Some(Term::iri("http://example.org/name")),
                value: None,
                source_shape: Term::iri("http://example.org/PersonShape"),
                source_constraint_component: format!("{SH_NS}MinCountConstraintComponent"),
                severity: Severity::Violation,
                message: Some("missing name".into()),
                details: Vec::new(),
            },
            ValidationResult {
                focus_node: Term::iri("http://example.org/alice"),
                result_path: None,
                value: None,
                source_shape: Term::iri("http://example.org/PersonShape"),
                source_constraint_component: format!("{SH_NS}InfoConstraintComponent"),
                severity: Severity::Info,
                message: None,
                details: Vec::new(),
            },
            ValidationResult {
                focus_node: Term::iri("http://example.org/alice"),
                result_path: None,
                value: None,
                source_shape: Term::iri("http://example.org/PersonShape"),
                source_constraint_component: format!("{SH_NS}WarningConstraintComponent"),
                severity: Severity::Warning,
                message: None,
                details: Vec::new(),
            },
        ],
    };

    let stats = collect_stats(&data, &shapes, &report, 42);
    assert_eq!(stats.triple_count, 3);
    assert_eq!(stats.unique_predicates, 2);
    assert_eq!(stats.shape_count, 2);
    assert_eq!(
        stats
            .focus_nodes_by_shape
            .get("<http://example.org/PersonShape>"),
        Some(&2)
    );
    assert_eq!(
        stats
            .evaluations_by_component
            .get("sh:MinCountConstraintComponent"),
        Some(&2)
    );
    assert_eq!(
        stats
            .evaluations_by_component
            .get("sh:DatatypeConstraintComponent"),
        Some(&2)
    );
    assert_eq!(stats.violation_count, 1);
    assert_eq!(stats.warning_count, 1);
    assert_eq!(stats.info_count, 1);
    assert!(!stats.conforms);
    assert_eq!(stats.elapsed_us, 42);
}

#[test]
fn deterministic_json_bytes_with_fixed_elapsed_us() {
    let data = TripleIndex::from_graph(&parse_ttl(DATA_TTL));
    let shapes_idx = TripleIndex::from_graph(&parse_ttl(SHAPES_TTL));
    let shapes = parse_rdf_shapes(&shapes_idx).expect("parse shapes");
    let report = ValidationReport::default();

    let s1 = collect_stats(&data, &shapes, &report, 1000);
    let s2 = collect_stats(&data, &shapes, &report, 1000);
    let j1 = s1.to_json();
    let j2 = s2.to_json();
    assert_eq!(j1.as_bytes(), j2.as_bytes());
    assert!(s1.conforms);

    let roundtrip: ValidationStats = serde_json::from_str(&j1).expect("valid JSON");
    assert_eq!(roundtrip, s1);
}
