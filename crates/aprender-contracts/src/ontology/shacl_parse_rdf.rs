//! PVSHACL-001 B3b — W3C SHACL 1.0 RDF-to-[`RdfShapeGraph`] extractor over [`crate::ontology::index::TripleIndex`].

use crate::ontology::index::{RdfListError, TripleIndex};
use crate::ontology::path::{parse_property_path, PathError, PropertyPath};
use crate::ontology::rdf::{Term, RDF_TYPE, XSD_BOOLEAN, XSD_INTEGER, XSD_STRING};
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
    #[error("unsupported SHACL construct: {0}")]
    Unsupported(String),
    #[error("invalid SHACL property path: {0}")]
    Path(#[from] PathError),
    #[error("invalid RDF list in SHACL shape: {0}")]
    List(#[from] RdfListError),
}

type Res<T> = Result<T, RdfShapeParseError>;

const RDF_LANG_STRING: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";

fn sh(local: &str) -> Term {
    Term::iri(format!("{SH_NS}{local}"))
}
fn bad(msg: impl Into<String>) -> RdfShapeParseError {
    RdfShapeParseError::Malformed(msg.into())
}
fn req_node(t: &Term, p: &str) -> Res<Term> {
    if matches!(t, Term::Literal { .. }) {
        return Err(bad(format!("sh:{p} expects IRI or blank node, got {t}")));
    }
    Ok(t.clone())
}
fn req_iri(t: &Term, p: &str) -> Res<String> {
    t.as_iri()
        .map(str::to_owned)
        .ok_or_else(|| bad(format!("sh:{p} expects IRI, got {t}")))
}
fn req_str(t: &Term, p: &str) -> Res<String> {
    match t.as_literal() {
        Some((v, XSD_STRING)) => Ok(v.to_owned()),
        _ => Err(bad(format!("sh:{p} expects xsd:string, got {t}"))),
    }
}
fn req_msg(t: &Term) -> Res<String> {
    match t.as_literal() {
        Some((v, XSD_STRING | RDF_LANG_STRING)) => Ok(v.to_owned()),
        _ => Err(bad(format!(
            "sh:message expects xsd:string or rdf:langString, got {t}"
        ))),
    }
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
/// W3C SHACL 1.0 §2.1.5: a shape is deactivated iff `sh:deactivated` has the exact RDF term
/// `"true"^^xsd:boolean` (`"1"^^xsd:boolean` is a valid boolean but does NOT deactivate).
fn opt_deactivated(idx: &TripleIndex, s: &Term) -> Res<bool> {
    match one_opt(idx, s, "deactivated")? {
        None => Ok(false),
        Some(t) => match t.as_literal() {
            Some(("true", XSD_BOOLEAN)) => Ok(true),
            Some(("false" | "0" | "1", XSD_BOOLEAN)) => Ok(false),
            _ => Err(bad(format!("sh:deactivated expects xsd:boolean, got {t}"))),
        },
    }
}

/// Closed allowlist of W3C SHACL 1.0 Core + SHACL-SPARQL predicates accepted by `parse_rdf_shapes`.
const KNOWN_SHACL_PREDICATES: &[&str] = &[
    // Targets
    "targetNode",
    "targetClass",
    "targetSubjectsOf",
    "targetObjectsOf",
    // Shape metadata & paths
    "path",
    "inversePath",
    "alternativePath",
    "zeroOrMorePath",
    "oneOrMorePath",
    "zeroOrOnePath",
    "severity",
    "message",
    "deactivated",
    "name",
    "description",
    "order",
    "group",
    "defaultValue",
    // Core constraint parameters
    "class",
    "datatype",
    "nodeKind",
    "minCount",
    "maxCount",
    "minExclusive",
    "minInclusive",
    "maxExclusive",
    "maxInclusive",
    "minLength",
    "maxLength",
    "pattern",
    "flags",
    "languageIn",
    "uniqueLang",
    "equals",
    "disjoint",
    "lessThan",
    "lessThanOrEquals",
    "not",
    "and",
    "or",
    "xone",
    "node",
    "property",
    "qualifiedValueShape",
    "qualifiedMinCount",
    "qualifiedMaxCount",
    "qualifiedValueShapesDisjoint",
    "closed",
    "ignoredProperties",
    "hasValue",
    "in",
    // SHACL-SPARQL §5 & §6
    "sparql",
    "select",
    "ask",
    "prefixes",
    "declare",
    "prefix",
    "namespace",
    "parameter",
    "optional",
    "validator",
    "nodeValidator",
    "propertyValidator",
    "labelTemplate",
    // Validation report vocabulary (allowed when shapes & reports share a graph in tests)
    "conforms",
    "result",
    "focusNode",
    "resultPath",
    "value",
    "sourceShape",
    "sourceConstraintComponent",
    "sourceConstraint",
    "resultSeverity",
    "resultMessage",
    "detail",
    "shapesGraphWellFormed",
];

/// Closed allowlist of W3C SHACL-AF (Advanced Features, Pillars 1–6) predicates.
const KNOWN_SHACL_AF_PREDICATES: &[&str] = &[
    "target",
    "returnType",
    "bodyExpression",
    "resultAnnotation",
    "annotationProperty",
    "annotationVarName",
    "annotationValue",
    "nodes",
    "filterShape",
    "union",
    "intersection",
    "minus",
    "distinct",
    "count",
    "min",
    "max",
    "sum",
    "groupConcat",
    "separator",
    "orderBy",
    "desc",
    "limit",
    "offset",
    "exists",
    "if",
    "then",
    "else",
    "expression",
    "rule",
    "condition",
    "subject",
    "predicate",
    "object",
    "construct",
];

/// Return `true` when `pred` is an IRI in the closed W3C SHACL-AF predicate set.
#[must_use]
pub fn is_af_predicate(pred: &str) -> bool {
    pred.strip_prefix(SH_NS)
        .is_some_and(|local| KNOWN_SHACL_AF_PREDICATES.contains(&local))
}

/// Return the first SHACL-AF predicate present in `index`, if any.
///
/// Used by Core-only evaluators (such as `shacl_bridge::validate_rdf_shapes`) to fail closed
/// with `Unsupported` rather than silently ignoring SHACL-AF declarations.
#[must_use]
pub fn first_af_predicate(index: &TripleIndex) -> Option<(Term, String)> {
    for t in index.triples() {
        if let Some(local) = t.predicate.strip_prefix(SH_NS) {
            if KNOWN_SHACL_AF_PREDICATES.contains(&local) {
                return Some((t.subject.clone(), format!("sh:{local}")));
            }
        }
    }
    None
}

fn check_known_shacl_predicates(index: &TripleIndex) -> Res<()> {
    for t in index.triples() {
        if let Some(local) = t.predicate.strip_prefix(SH_NS) {
            if !KNOWN_SHACL_PREDICATES.contains(&local)
                && !KNOWN_SHACL_AF_PREDICATES.contains(&local)
            {
                return Err(RdfShapeParseError::Unsupported(format!(
                    "unknown or unsupported SHACL predicate `sh:{local}` on {}",
                    t.subject
                )));
            }
        }
    }
    Ok(())
}
fn opt_u64(idx: &TripleIndex, s: &Term, p: &str) -> Res<Option<u64>> {
    one_opt(idx, s, p)?.map(|t| req_u64(t, p)).transpose()
}
fn terms_of(idx: &TripleIndex, s: &Term, p: &str) -> Vec<Term> {
    idx.objects_of(s, &sh(p)).into_iter().cloned().collect()
}
fn messages_of(idx: &TripleIndex, s: &Term) -> Res<Vec<String>> {
    idx.objects_of(s, &sh("message"))
        .into_iter()
        .map(req_msg)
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
    check_known_shacl_predicates(index)?;
    let rdf_type = Term::iri(RDF_TYPE);
    let mut pending = BTreeSet::new();
    for cls in ["Shape", "NodeShape", "PropertyShape"] {
        for sub in index.subclasses_of(&sh(cls)) {
            pending.extend(index.subjects_of(&rdf_type, &sub).into_iter().cloned());
        }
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
    for local in ["target", "rule", "expression"] {
        let p = sh(local);
        pending.extend(
            index
                .match_pattern(None, Some(&p), None)
                .into_iter()
                .map(|t| t.subject.clone()),
        );
    }
    for local in ["condition", "filterShape"] {
        let p = sh(local);
        pending.extend(
            index
                .match_pattern(None, Some(&p), None)
                .into_iter()
                .map(|t| t.object.clone()),
        );
    }
    let mut shapes = BTreeMap::new();
    while let Some(id) = pending.pop_first() {
        if shapes.contains_key(&id) {
            continue;
        }
        let mut refs = Vec::new();
        let shape = parse_shape(index, &id, &mut refs)?;
        shapes.insert(id, shape);
        pending.extend(refs.into_iter().filter(|r| !shapes.contains_key(r)));
    }
    let mut components = BTreeMap::new();
    for sub in index.subclasses_of(&sh("ConstraintComponent")) {
        for c in index.subjects_of(&rdf_type, &sub) {
            components.insert(c.clone(), parse_component(index, c)?);
        }
    }
    Ok(RdfShapeGraph { shapes, components })
}

fn parse_shape(idx: &TripleIndex, id: &Term, refs: &mut Vec<Term>) -> Res<RdfShape> {
    let path = one_opt(idx, id, "path")?
        .map(|n| parse_property_path(idx, n))
        .transpose()?;
    let prop_classes = idx.subclasses_of(&sh("PropertyShape"));
    let is_prop_type = idx
        .objects_of(id, &Term::iri(RDF_TYPE))
        .into_iter()
        .any(|t| prop_classes.contains(t));
    let severity = match one_opt(idx, id, "severity")? {
        None => Severity::Violation,
        Some(t) => {
            let iri = req_iri(t, "severity")?;
            Severity::from_iri(&iri).ok_or_else(|| bad(format!("unknown sh:severity <{iri}>")))?
        }
    };
    let mut constraints = Vec::new();
    parse_value_constraints(idx, id, &mut constraints)?;
    parse_shape_constraints(idx, id, &mut constraints, refs)?;
    for o in idx.objects_of(id, &Term::iri(SH_TARGET_SUBJECTS_OF)) {
        let _ = req_iri(o, "targetSubjectsOf")?;
    }
    for o in idx.objects_of(id, &Term::iri(SH_TARGET_OBJECTS_OF)) {
        let _ = req_iri(o, "targetObjectsOf")?;
    }
    Ok(RdfShape {
        id: id.clone(),
        is_property: path.is_some() || is_prop_type,
        path,
        targets: extract_target_spec(idx, id),
        deactivated: opt_deactivated(idx, id)?,
        severity,
        messages: messages_of(idx, id)?,
        constraints,
        sparql: parse_sparql(idx, id)?,
    })
}

fn parse_value_constraints(idx: &TripleIndex, id: &Term, out: &mut Vec<CoreConstraint>) -> Res<()> {
    use CoreConstraint as C;
    for o in idx.objects_of(id, &sh("class")) {
        out.push(C::Class(req_node(o, "class")?));
    }
    for (p, f) in [
        ("minExclusive", C::MinExclusive as fn(Term) -> C),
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

fn parse_shape_constraints(
    idx: &TripleIndex,
    id: &Term,
    out: &mut Vec<CoreConstraint>,
    refs: &mut Vec<Term>,
) -> Res<()> {
    use CoreConstraint as C;
    for h in idx.objects_of(id, &sh("languageIn")) {
        let langs = idx
            .rdf_list(h)?
            .iter()
            .map(|t| req_str(t, "languageIn"))
            .collect::<Res<_>>()?;
        out.push(C::LanguageIn(langs));
    }
    for h in idx.objects_of(id, &sh("in")) {
        out.push(C::In(idx.rdf_list(h)?));
    }
    for (p, f) in [
        ("equals", C::Equals as fn(String) -> C),
        ("disjoint", C::Disjoint),
        ("lessThan", C::LessThan),
        ("lessThanOrEquals", C::LessThanOrEquals),
    ] {
        for o in idx.objects_of(id, &sh(p)) {
            out.push(f(req_iri(o, p)?));
        }
    }
    for (p, f) in [
        ("not", C::Not as fn(Term) -> C),
        ("node", C::Node),
        ("property", C::Property),
    ] {
        for o in idx.objects_of(id, &sh(p)) {
            let node = req_node(o, p)?;
            refs.push(node.clone());
            out.push(f(node));
        }
    }
    for (p, f) in [
        ("and", C::And as fn(Vec<Term>) -> C),
        ("or", C::Or),
        ("xone", C::Xone),
    ] {
        for h in idx.objects_of(id, &sh(p)) {
            let ms = idx
                .rdf_list(h)?
                .iter()
                .map(|t| req_node(t, p))
                .collect::<Res<Vec<_>>>()?;
            refs.extend(ms.iter().cloned());
            out.push(f(ms));
        }
    }
    parse_qvs_and_closed(idx, id, out, refs)
}

fn parse_qvs_and_closed(
    idx: &TripleIndex,
    id: &Term,
    out: &mut Vec<CoreConstraint>,
    refs: &mut Vec<Term>,
) -> Res<()> {
    let q_shapes = idx.objects_of(id, &sh("qualifiedValueShape"));
    if !q_shapes.is_empty() {
        let min = opt_u64(idx, id, "qualifiedMinCount")?;
        let max = opt_u64(idx, id, "qualifiedMaxCount")?;
        let disjoint = opt_bool(idx, id, "qualifiedValueShapesDisjoint")?;
        for s in q_shapes {
            let shape = req_node(s, "qualifiedValueShape")?;
            refs.push(shape.clone());
            out.push(CoreConstraint::QualifiedValueShape {
                shape,
                min,
                max,
                disjoint,
            });
        }
    }
    if opt_bool(idx, id, "closed")? {
        let mut ignored = Vec::new();
        for h in idx.objects_of(id, &sh("ignoredProperties")) {
            for item in idx.rdf_list(h)? {
                ignored.push(req_iri(&item, "ignoredProperties")?);
            }
        }
        out.push(CoreConstraint::Closed { ignored });
    }
    Ok(())
}

fn parse_sparql(idx: &TripleIndex, id: &Term) -> Res<Vec<SparqlConstraintSpec>> {
    idx.objects_of(id, &sh("sparql"))
        .into_iter()
        .map(|s| {
            let sel = one_opt(idx, s, "select")?
                .ok_or_else(|| bad(format!("sh:sparql {s} missing sh:select")))?;
            Ok(SparqlConstraintSpec {
                id: s.clone(),
                select: req_str(sel, "select")?,
                prefixes: terms_of(idx, s, "prefixes"),
                messages: messages_of(idx, s)?,
                deactivated: opt_deactivated(idx, s)?,
            })
        })
        .collect()
}

fn parse_component(idx: &TripleIndex, id: &Term) -> Res<CustomComponent> {
    let parameters = idx
        .objects_of(id, &sh("parameter"))
        .into_iter()
        .map(|p| {
            let pt = one_opt(idx, p, "path")?
                .ok_or_else(|| bad(format!("sh:parameter {p} missing sh:path")))?;
            Ok(ComponentParam {
                id: p.clone(),
                path: req_iri(pt, "path")?,
                optional: opt_bool(idx, p, "optional")?,
            })
        })
        .collect::<Res<_>>()?;
    let validators = terms_of(idx, id, "validator");
    let node_validators = terms_of(idx, id, "nodeValidator");
    let property_validators = terms_of(idx, id, "propertyValidator");
    if validators.is_empty() && node_validators.is_empty() && property_validators.is_empty() {
        return Err(bad(format!(
            "sh:ConstraintComponent {id} declares no sh:validator, sh:nodeValidator, or sh:propertyValidator"
        )));
    }
    Ok(CustomComponent {
        id: id.clone(),
        parameters,
        validators,
        node_validators,
        property_validators,
    })
}

#[cfg(test)]
#[path = "shacl_parse_rdf_tests.rs"]
mod tests;
