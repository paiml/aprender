//! PVSHACL-002 Phase 1 — W3C `shacl-shacl` Meta-SHACL self-validation.
//!
//! Validates a SHACL shapes graph itself against the canonical Meta-SHACL shapes graph
//! (`contracts/shapes/meta-shacl.ttl`), ensuring every `sh:NodeShape`, `sh:PropertyShape`,
//! `sh:SPARQLConstraint`, and `sh:ConstraintComponent` satisfies W3C SHACL 1.0 structural
//! invariants before evaluation.

use crate::ontology::index::TripleIndex;
use crate::ontology::rdf::BlankAllocator;
use crate::ontology::shacl_report::ValidationReport;
use crate::ontology::shacl_sparql_eval::{validate_shacl_full, ShaclFullError, ShaclSparqlError};
use crate::ontology::turtle_parse::{read as parse_turtle, Source, Texts};

/// Canonical Meta-SHACL (`shacl-shacl`) Turtle shapes graph.
///
/// Kept in-crate (not `include_str!("../../../../contracts/...")`) so `cargo package` works
/// standalone; integration tests verify byte-for-byte parity with `contracts/shapes/meta-shacl.ttl`.
pub const META_SHACL_TTL: &str = r#"@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix meta: <https://ont.paiml.dev/v1alpha1/meta-shacl/> .

meta:ShapeShape a sh:NodeShape ;
    sh:targetClass sh:NodeShape ;
    sh:targetClass sh:PropertyShape ;
    sh:targetObjectsOf sh:property ;
    sh:property [
        sh:path sh:severity ;
        sh:maxCount 1 ;
        sh:in ( sh:Violation sh:Warning sh:Info ) ;
        sh:message "sh:severity must be sh:Violation, sh:Warning, or sh:Info (maxCount 1)" ;
    ] ;
    sh:property [
        sh:path sh:deactivated ;
        sh:maxCount 1 ;
        sh:datatype xsd:boolean ;
        sh:message "sh:deactivated must be a single xsd:boolean" ;
    ] ;
    sh:property [
        sh:path sh:message ;
        sh:nodeKind sh:Literal ;
        sh:message "sh:message values must be literals" ;
    ] ;
    sh:property [
        sh:path sh:property ;
        sh:nodeKind sh:BlankNodeOrIRI ;
        sh:message "sh:property values must be IRIs or blank nodes" ;
    ] ;
    sh:property [
        sh:path sh:closed ;
        sh:maxCount 1 ;
        sh:datatype xsd:boolean ;
        sh:message "sh:closed must be a single xsd:boolean" ;
    ] ;
    sh:property [
        sh:path sh:targetClass ;
        sh:nodeKind sh:IRI ;
        sh:message "sh:targetClass values must be IRIs" ;
    ] ;
    sh:property [
        sh:path sh:targetSubjectsOf ;
        sh:nodeKind sh:IRI ;
        sh:message "sh:targetSubjectsOf values must be IRIs" ;
    ] ;
    sh:property [
        sh:path sh:targetObjectsOf ;
        sh:nodeKind sh:IRI ;
        sh:message "sh:targetObjectsOf values must be IRIs" ;
    ] ;
    sh:property [
        sh:path sh:minCount ;
        sh:maxCount 1 ;
        sh:datatype xsd:integer ;
        sh:minInclusive 0 ;
        sh:message "sh:minCount must be a non-negative xsd:integer (maxCount 1)" ;
    ] ;
    sh:property [
        sh:path sh:maxCount ;
        sh:maxCount 1 ;
        sh:datatype xsd:integer ;
        sh:minInclusive 0 ;
        sh:message "sh:maxCount must be a non-negative xsd:integer (maxCount 1)" ;
    ] ;
    sh:property [
        sh:path sh:minLength ;
        sh:maxCount 1 ;
        sh:datatype xsd:integer ;
        sh:minInclusive 0 ;
        sh:message "sh:minLength must be a non-negative xsd:integer (maxCount 1)" ;
    ] ;
    sh:property [
        sh:path sh:maxLength ;
        sh:maxCount 1 ;
        sh:datatype xsd:integer ;
        sh:minInclusive 0 ;
        sh:message "sh:maxLength must be a non-negative xsd:integer (maxCount 1)" ;
    ] ;
    sh:property [
        sh:path sh:qualifiedMinCount ;
        sh:maxCount 1 ;
        sh:datatype xsd:integer ;
        sh:minInclusive 0 ;
        sh:message "sh:qualifiedMinCount must be a non-negative xsd:integer (maxCount 1)" ;
    ] ;
    sh:property [
        sh:path sh:qualifiedMaxCount ;
        sh:maxCount 1 ;
        sh:datatype xsd:integer ;
        sh:minInclusive 0 ;
        sh:message "sh:qualifiedMaxCount must be a non-negative xsd:integer (maxCount 1)" ;
    ] ;
    sh:property [
        sh:path sh:pattern ;
        sh:maxCount 1 ;
        sh:datatype xsd:string ;
        sh:message "sh:pattern must be a single xsd:string" ;
    ] ;
    sh:property [
        sh:path sh:flags ;
        sh:maxCount 1 ;
        sh:datatype xsd:string ;
        sh:message "sh:flags must be a single xsd:string" ;
    ] ;
    sh:property [
        sh:path sh:nodeKind ;
        sh:maxCount 1 ;
        sh:in ( sh:BlankNode sh:IRI sh:Literal sh:BlankNodeOrIRI sh:BlankNodeOrLiteral sh:IRIOrLiteral ) ;
        sh:message "sh:nodeKind must be one of the 6 W3C SHACL node kinds (maxCount 1)" ;
    ] ;
    sh:property [
        sh:path sh:datatype ;
        sh:nodeKind sh:IRI ;
        sh:message "sh:datatype values must be IRIs" ;
    ] ;
    sh:property [
        sh:path sh:class ;
        sh:nodeKind sh:IRI ;
        sh:message "sh:class values must be IRIs" ;
    ] ;
    sh:property [
        sh:path sh:equals ;
        sh:nodeKind sh:IRI ;
        sh:message "sh:equals values must be IRIs" ;
    ] ;
    sh:property [
        sh:path sh:disjoint ;
        sh:nodeKind sh:IRI ;
        sh:message "sh:disjoint values must be IRIs" ;
    ] ;
    sh:property [
        sh:path sh:lessThan ;
        sh:nodeKind sh:IRI ;
        sh:message "sh:lessThan values must be IRIs" ;
    ] ;
    sh:property [
        sh:path sh:lessThanOrEquals ;
        sh:nodeKind sh:IRI ;
        sh:message "sh:lessThanOrEquals values must be IRIs" ;
    ] ;
.

meta:PropertyShapeShape a sh:NodeShape ;
    sh:targetClass sh:PropertyShape ;
    sh:targetObjectsOf sh:property ;
    sh:property [
        sh:path sh:path ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:nodeKind sh:BlankNodeOrIRI ;
        sh:message "every sh:PropertyShape must have exactly one sh:path (IRI or blank node)" ;
    ] ;
.

meta:SparqlConstraintShape a sh:NodeShape ;
    sh:targetClass sh:SPARQLConstraint ;
    sh:targetObjectsOf sh:sparql ;
    sh:property [
        sh:path sh:select ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:datatype xsd:string ;
        sh:message "every sh:SPARQLConstraint must have exactly one xsd:string sh:select" ;
    ] ;
.

meta:ConstraintComponentShape a sh:NodeShape ;
    sh:targetClass sh:ConstraintComponent ;
    sh:property [
        sh:path sh:parameter ;
        sh:minCount 1 ;
        sh:nodeKind sh:BlankNodeOrIRI ;
        sh:message "every sh:ConstraintComponent must declare at least one sh:parameter" ;
    ] ;
.
"#;

/// Parse [`META_SHACL_TTL`] into a deterministic [`TripleIndex`].
///
/// # Errors
/// Returns [`ShaclFullError`] if the embedded Meta-SHACL Turtle fails to parse.
pub fn meta_shacl_index() -> Result<TripleIndex, ShaclFullError> {
    let mut blanks = BlankAllocator::new();
    let graph = parse_turtle(
        META_SHACL_TTL,
        "meta-shacl.ttl",
        Source::Turtle(None),
        Texts::Any,
        &mut blanks,
    )
    .map_err(|e| {
        ShaclFullError::Sparql(ShaclSparqlError::Malformed(format!(
            "meta-shacl parse error: {e}"
        )))
    })?;
    Ok(TripleIndex::from_graph(&graph))
}

/// Validate a SHACL shapes graph (`shapes_idx`) against the Meta-SHACL (`shacl-shacl`) shapes.
///
/// # Errors
/// Returns [`ShaclFullError`] if Meta-SHACL fails to parse or evaluate.
pub fn validate_meta_shacl(shapes_idx: &TripleIndex) -> Result<ValidationReport, ShaclFullError> {
    let meta_idx = meta_shacl_index()?;
    validate_shacl_full(shapes_idx, &meta_idx)
}
