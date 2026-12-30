//! PVSHACL-001 B3b — W3C SHACL 1.0 RDF-to-[`RdfShapeGraph`] extractor over [`crate::ontology::index::TripleIndex`].

use crate::ontology::index::{RdfListError, TripleIndex};
use crate::ontology::path::{parse_property_path, PathError, PropertyPath};
use crate::ontology::rdf::{Term, RDF_TYPE, XSD_BOOLEAN, XSD_INTEGER};
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_report::Severity;
use crate::ontology::shacl_targets::{
    extract_target_spec, TargetSpec, SH_TARGET_CLASS, SH_TARGET_NODE, SH_TARGET_OBJECTS_OF,
    SH_TARGET_SUBJECTS_OF,
};
pub use crate::ontology::shapes::NodeKind;
use std::collections::{BTreeMap, BTreeSet};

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

type Res<T> = Result<T, RdfShapeParseError>;

fn sh(local: &str) -> Term {
    Term::iri(format!("{SH_NS}{local}"))
}
fn bad(msg: impl Into<String>) -> RdfShapeParseError {
    RdfShapeParseError::Malformed(msg.into())
}
fn req_iri(t: &Term, p: &str) -> Res<String> {
    t.as_iri()
        .map(str::to_owned)
        .ok_or_else(|| bad(format!("sh:{p} expects IRI, got {t}")))
}
fn req_str(t: &Term, p: &str) -> Res<String> {
    t.as_literal()
        .map(|(v, _)| v.to_owned())
        .ok_or_else(|| bad(format!("sh:{p} expects literal, got {t}")))
}
fn req_u64(t: &Term, p: &str) -> Res<u64> {
    match t.as_literal() {
        Some((v, XSD_INTEGER)) => v
            .parse()
            .map_err(|_| bad(format!("sh:{p} expects non-negative integer, got {v:?}"))),
        _ => Err(bad(format!("sh:{p} expects xsd:integer, got {t}"))),
    }
}
fn req_bool(t: &Term, p: &str) -> Res<bool> {
    match t.as_literal() {
        Some(("true" | "1", XSD_BOOLEAN)) => Ok(true),
        Some(("false" | "0", XSD_BOOLEAN)) => Ok(false),
        _ => Err(bad(format!("sh:{p} expects xsd:boolean, got {t}"))),
    }
}
fn one_opt<'a>(idx: &'a TripleIndex, s: &Term, p: &str) -> Res<Option<&'a Term>> {
    match idx.objects_of(s, &sh(p)).as_slice() {
        [] => Ok(None),
        [only] => Ok(Some(*only)),
        _ => Err(bad(format!("sh:{p} on {s} has multiple values"))),
    }
}
fn opt_bool(idx: &TripleIndex, s: &Term, p: &str) -> Res<bool> {
    Ok(one_opt(idx, s, p)?
        .map(|t| req_bool(t, p))
        .transpose()?
        .unwrap_or(false))
}
fn strings_of(idx: &TripleIndex, s: &Term, p: &str) -> Res<Vec<String>> {
    idx.objects_of(s, &sh(p))
        .into_iter()
        .map(|t| req_str(t, p))
        .collect()
}
fn parse_node_kind(iri: &str) -> Option<NodeKind> {
    match iri.strip_prefix(SH_NS)? {
        "IRI" => Some(NodeKind::Iri),
        "BlankNode" => Some(NodeKind::BlankNode),
        "Literal" => Some(NodeKind::Literal),
        "BlankNodeOrIRI" => Some(NodeKind::BlankNodeOrIri),
        "BlankNodeOrLiteral" => Some(NodeKind::BlankNodeOrLiteral),
        "IRIOrLiteral" => Some(NodeKind::IriOrLiteral),
        _ => None,
    }
}

/// Extract all W3C SHACL 1.0 shapes and custom constraint components from `index`.
///
/// # Errors
/// Returns [`RdfShapeParseError`] on malformed constraints, invalid paths, or bad RDF lists.
pub fn parse_rdf_shapes(index: &TripleIndex) -> Res<RdfShapeGraph> {
    let rdf_type = Term::iri(RDF_TYPE);
    let mut pending = BTreeSet::new();
    for cls in ["NodeShape", "PropertyShape"] {
        pending.extend(index.subjects_of(&rdf_type, &sh(cls)).into_iter().cloned());
    }
    for pred in [
        SH_TARGET_NODE,
        SH_TARGET_CLASS,
        SH_TARGET_SUBJECTS_OF,
        SH_TARGET_OBJECTS_OF,
    ] {
        let p = Term::iri(pred);
        pending.extend(
            index
                .match_pattern(None, Some(&p), None)
                .into_iter()
                .map(|t| t.subject.clone()),
        );
    }
    let mut shapes = BTreeMap::new();
    while let Some(id) = pending.pop_first() {
        if shapes.contains_key(&id) {
            continue;
        }
        let shape = parse_shape(index, &id)?;
        shapes.insert(id, shape);
    }
    Ok(RdfShapeGraph {
        shapes,
        components: BTreeMap::new(),
    })
}

fn parse_shape(idx: &TripleIndex, id: &Term) -> Res<RdfShape> {
    let path = one_opt(idx, id, "path")?
        .map(|n| parse_property_path(idx, n))
        .transpose()?;
    let prop_shape = sh("PropertyShape");
    let is_prop_type = idx
        .objects_of(id, &Term::iri(RDF_TYPE))
        .into_iter()
        .any(|t| t == &prop_shape);
    let severity = match one_opt(idx, id, "severity")? {
        None => Severity::Violation,
        Some(t) => {
            let iri = req_iri(t, "severity")?;
            Severity::from_iri(&iri).ok_or_else(|| bad(format!("unknown sh:severity <{iri}>")))?
        }
    };
    let mut constraints = Vec::new();
    parse_value_constraints(idx, id, &mut constraints)?;
    Ok(RdfShape {
        id: id.clone(),
        is_property: path.is_some() || is_prop_type,
        path,
        targets: extract_target_spec(idx, id),
        deactivated: opt_bool(idx, id, "deactivated")?,
        severity,
        messages: strings_of(idx, id, "message")?,
        constraints,
        sparql: Vec::new(),
    })
}

fn parse_value_constraints(idx: &TripleIndex, id: &Term, out: &mut Vec<CoreConstraint>) -> Res<()> {
    use CoreConstraint as C;
    for (p, f) in [
        ("class", C::Class as fn(Term) -> C),
        ("minExclusive", C::MinExclusive),
        ("minInclusive", C::MinInclusive),
        ("maxExclusive", C::MaxExclusive),
        ("maxInclusive", C::MaxInclusive),
        ("hasValue", C::HasValue),
    ] {
        out.extend(idx.objects_of(id, &sh(p)).into_iter().cloned().map(f));
    }
    for (p, f) in [
        ("minCount", C::MinCount as fn(u64) -> C),
        ("maxCount", C::MaxCount),
        ("minLength", C::MinLength),
        ("maxLength", C::MaxLength),
    ] {
        for o in idx.objects_of(id, &sh(p)) {
            out.push(f(req_u64(o, p)?));
        }
    }
    for o in idx.objects_of(id, &sh("datatype")) {
        out.push(C::Datatype(req_iri(o, "datatype")?));
    }
    for o in idx.objects_of(id, &sh("nodeKind")) {
        let iri = req_iri(o, "nodeKind")?;
        let nk =
            parse_node_kind(&iri).ok_or_else(|| bad(format!("unknown sh:nodeKind <{iri}>")))?;
        out.push(C::NodeKind(nk));
    }
    let flags = one_opt(idx, id, "flags")?
        .map(|t| req_str(t, "flags"))
        .transpose()?;
    for o in idx.objects_of(id, &sh("pattern")) {
        out.push(C::Pattern {
            pattern: req_str(o, "pattern")?,
            flags: flags.clone(),
        });
    }
    for o in idx.objects_of(id, &sh("uniqueLang")) {
        out.push(C::UniqueLang(req_bool(o, "uniqueLang")?));
    }
    Ok(())
}
