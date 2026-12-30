//! PVSHACL-001 B3b — W3C SHACL 1.0 RDF-to-[`RdfShapeGraph`] extractor over [`crate::ontology::index::TripleIndex`].

use crate::ontology::index::RdfListError;
use crate::ontology::path::{PathError, PropertyPath};
use crate::ontology::rdf::Term;
use crate::ontology::shacl_report::Severity;
use crate::ontology::shacl_targets::TargetSpec;
pub use crate::ontology::shapes::NodeKind;
use std::collections::BTreeMap;

/// Extracted W3C SHACL 1.0 shapes graph: all discovered shapes and custom constraint components.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RdfShapeGraph {
    pub shapes: BTreeMap<Term, RdfShape>,
    pub components: BTreeMap<Term, CustomComponent>,
}

/// One W3C SHACL 1.0 node or property shape extracted from an RDF [`crate::ontology::index::TripleIndex`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdfShape {
    pub id: Term,
    pub is_property: bool,
    pub path: Option<PropertyPath>,
    pub targets: TargetSpec,
    pub deactivated: bool,
    pub severity: Severity,
    pub messages: Vec<String>,
    pub constraints: Vec<CoreConstraint>,
    pub sparql: Vec<SparqlConstraintSpec>,
}

/// All 29 W3C SHACL 1.0 §4 Core constraint components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreConstraint {
    Class(Term),
    Datatype(String),
    NodeKind(NodeKind),
    MinCount(u64),
    MaxCount(u64),
    MinExclusive(Term),
    MinInclusive(Term),
    MaxExclusive(Term),
    MaxInclusive(Term),
    MinLength(u64),
    MaxLength(u64),
    Pattern {
        pattern: String,
        flags: Option<String>,
    },
    LanguageIn(Vec<String>),
    UniqueLang(bool),
    Equals(String),
    Disjoint(String),
    LessThan(String),
    LessThanOrEquals(String),
    Not(Term),
    And(Vec<Term>),
    Or(Vec<Term>),
    Xone(Vec<Term>),
    Node(Term),
    Property(Term),
    QualifiedValueShape {
        shape: Term,
        min: Option<u64>,
        max: Option<u64>,
        disjoint: bool,
    },
    Closed {
        ignored: Vec<String>,
    },
    HasValue(Term),
    In(Vec<Term>),
}

/// Extracted W3C SHACL-SPARQL §5 `sh:SPARQLConstraint` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparqlConstraintSpec {
    pub id: Term,
    pub select: String,
    pub prefixes: Vec<Term>,
    pub messages: Vec<String>,
    pub deactivated: bool,
}

/// Extracted W3C SHACL §6.2 `sh:Parameter` declaration on a [`CustomComponent`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComponentParam {
    pub id: Term,
    pub path: String,
    pub optional: bool,
}

/// Extracted W3C SHACL §6.2 `sh:ConstraintComponent` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomComponent {
    pub id: Term,
    pub parameters: Vec<ComponentParam>,
    pub validators: Vec<Term>,
    pub node_validators: Vec<Term>,
    pub property_validators: Vec<Term>,
}

/// Error returned when extracting SHACL shapes from an RDF [`crate::ontology::index::TripleIndex`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RdfShapeParseError {
    #[error("malformed SHACL shape: {0}")]
    Malformed(String),
    #[error("invalid SHACL property path: {0}")]
    Path(#[from] PathError),
    #[error("invalid RDF list in SHACL shape: {0}")]
    List(#[from] RdfListError),
}
