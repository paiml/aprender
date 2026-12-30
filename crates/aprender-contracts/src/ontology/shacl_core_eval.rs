//! PVSHACL-001 B4 — W3C SHACL 1.0 §4 Core constraint components evaluator.

use crate::ontology::path::{PathError, PropertyPath};
use crate::ontology::rdf::Term;
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_report::{Severity, ValidationResult};
use crate::ontology::shacl_targets::TargetSpec;

/// Default step budget for property path transitive closures (`*` / `+`).
pub const DEFAULT_PATH_MAX_STEPS: usize = 10_000;
/// Default maximum logical/shape recursion depth.
pub const DEFAULT_MAX_DEPTH: usize = 64;

/// Error returned during SHACL Core constraint evaluation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CoreEvalError {
    #[error("shape recursion cycle or depth limit exceeded at {shape} on {focus}")]
    RecursionLimit { shape: Term, focus: Term },
    #[error("referenced shape not found: {0}")]
    UnknownShape(Term),
    #[error("invalid sh:pattern regex `{pattern}` (flags `{flags}`): {reason}")]
    InvalidRegex {
        pattern: String,
        flags: String,
        reason: String,
    },
    #[error("property path evaluation failed: {0}")]
    Path(#[from] PathError),
}
/// W3C SHACL 1.0 §4.1.3 `sh:nodeKind` enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CoreNodeKind {
    BlankNode,
    Iri,
    Literal,
    BlankNodeOrIri,
    BlankNodeOrLiteral,
    IriOrLiteral,
}
impl CoreNodeKind {
    #[must_use]
    pub fn matches(self, term: &Term) -> bool {
        match self {
            Self::BlankNode => matches!(term, Term::Blank(_)),
            Self::Iri => matches!(term, Term::Iri(_)),
            Self::Literal => matches!(term, Term::Literal { .. }),
            Self::BlankNodeOrIri => matches!(term, Term::Blank(_) | Term::Iri(_)),
            Self::BlankNodeOrLiteral => matches!(term, Term::Blank(_) | Term::Literal { .. }),
            Self::IriOrLiteral => matches!(term, Term::Iri(_) | Term::Literal { .. }),
        }
    }
    #[must_use]
    pub fn from_iri(iri: &str) -> Option<Self> {
        match iri.strip_prefix(SH_NS)? {
            "BlankNode" => Some(Self::BlankNode),
            "IRI" => Some(Self::Iri),
            "Literal" => Some(Self::Literal),
            "BlankNodeOrIRI" => Some(Self::BlankNodeOrIri),
            "BlankNodeOrLiteral" => Some(Self::BlankNodeOrLiteral),
            "IRIOrLiteral" => Some(Self::IriOrLiteral),
            _ => None,
        }
    }
}
/// A single W3C SHACL 1.0 §4 Core constraint parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreConstraint {
    Class(Term),
    Datatype(String),
    NodeKind(CoreNodeKind),
    MinCount(usize),
    MaxCount(usize),
    MinExclusive(Term),
    MinInclusive(Term),
    MaxExclusive(Term),
    MaxInclusive(Term),
    MinLength(usize),
    MaxLength(usize),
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
        min_count: Option<usize>,
        max_count: Option<usize>,
        disjoint: bool,
        siblings: Vec<Term>,
    },
    Closed {
        ignored_properties: Vec<String>,
    },
    HasValue(Term),
    In(Vec<Term>),
}
/// A W3C SHACL 1.0 NodeShape (`path: None`) or PropertyShape (`path: Some(...)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreShape {
    pub id: Term,
    pub targets: TargetSpec,
    pub path: Option<PropertyPath>,
    pub path_term: Option<Term>,
    pub deactivated: bool,
    pub severity: Severity,
    pub message: Option<String>,
    pub constraints: Vec<CoreConstraint>,
}
impl CoreShape {
    /// Create an active `Violation`-severity NodeShape with empty targets and constraints.
    #[must_use]
    pub fn new(id: Term) -> Self {
        let targets = TargetSpec {
            shape_id: id.clone(),
            is_implicit_class: false,
            target_nodes: Vec::new(),
            target_classes: Vec::new(),
            target_subjects_of: Vec::new(),
            target_objects_of: Vec::new(),
        };
        Self {
            id,
            targets,
            path: None,
            path_term: None,
            deactivated: false,
            severity: Severity::Violation,
            message: None,
            constraints: Vec::new(),
        }
    }
    #[allow(dead_code)]
    fn effective_result_path(&self) -> Option<Term> {
        self.path_term.clone().or_else(|| match &self.path {
            Some(PropertyPath::Predicate(iri)) => Some(Term::iri(iri.as_str())),
            _ => None,
        })
    }
}
#[allow(dead_code)]
fn make_result(
    s: &CoreShape,
    f: &Term,
    rp: Option<Term>,
    v: Option<Term>,
    c: &str,
) -> ValidationResult {
    ValidationResult {
        focus_node: f.clone(),
        result_path: rp,
        value: v,
        source_shape: s.id.clone(),
        source_constraint_component: format!("{SH_NS}{c}ConstraintComponent"),
        severity: s.severity,
        message: s.message.clone(),
    }
}
