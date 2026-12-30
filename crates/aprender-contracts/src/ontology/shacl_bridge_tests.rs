use super::*;
use crate::ontology::rdf::BlankAllocator;
use crate::ontology::turtle_parse;

#[test]
fn validate_rdf_shapes_evaluates_node_level_and_property_constraints() {
    let ttl = r#"
@prefix ex: <http://example.org/> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:NodeShape
  a sh:NodeShape ;
  sh:targetNode ex:Valid, ex:Bad, "literal" ;
  sh:nodeKind sh:IRI ;
  sh:property [
    sh:path ex:age ;
    sh:datatype xsd:integer ;
    sh:minInclusive 0 ;
  ] .

ex:Valid ex:age 21 .
ex:Bad ex:age -5 .
"#;
    let mut alloc = BlankAllocator::default();
    let graph = turtle_parse::parse(ttl, "test.ttl", Some("http://example.org/"), &mut alloc)
        .expect("parse");
    let idx = TripleIndex::from_graph(&graph);
    let report = validate_rdf_shapes(&idx, &idx).expect("validate");
    assert!(!report.conforms());
    assert_eq!(report.results.len(), 2);
    let comps: Vec<&str> = report
        .results
        .iter()
        .map(|r| r.source_constraint_component.as_str())
        .collect();
    assert!(comps.contains(&"http://www.w3.org/ns/shacl#NodeKindConstraintComponent"));
    assert!(comps.contains(&"http://www.w3.org/ns/shacl#MinInclusiveConstraintComponent"));
}

#[test]
fn validate_rdf_shapes_wires_qualified_value_shapes_disjoint_siblings() {
    let ttl = r#"
@prefix ex: <http://example.org/> .
@prefix sh: <http://www.w3.org/ns/shacl#> .

ex:HandShape
  a sh:NodeShape ;
  sh:targetNode ex:GoodHand, ex:BadHand ;
  sh:property [
    sh:path ex:digit ;
    sh:qualifiedValueShape [ sh:class ex:Thumb ] ;
    sh:qualifiedValueShapesDisjoint true ;
    sh:qualifiedMinCount 1 ;
    sh:qualifiedMaxCount 1 ;
  ] ;
  sh:property [
    sh:path ex:digit ;
    sh:qualifiedValueShape [ sh:class ex:Finger ] ;
    sh:qualifiedValueShapesDisjoint true ;
    sh:qualifiedMinCount 1 ;
  ] .

ex:t a ex:Thumb, ex:Finger .
ex:f a ex:Finger .
ex:GoodHand ex:digit ex:t, ex:f .
ex:BadHand ex:digit ex:t .
"#;
    let mut alloc = BlankAllocator::default();
    let graph = turtle_parse::parse(ttl, "test.ttl", Some("http://example.org/"), &mut alloc)
        .expect("parse");
    let idx = TripleIndex::from_graph(&graph);
    let report = validate_rdf_shapes(&idx, &idx).expect("validate");
    assert!(!report.conforms());
    assert!(report
        .results
        .iter()
        .any(|r| r.focus_node == Term::iri("http://example.org/BadHand")));
    assert!(!report
        .results
        .iter()
        .any(|r| r.focus_node == Term::iri("http://example.org/GoodHand")));
}
