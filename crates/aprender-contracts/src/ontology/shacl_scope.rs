//! aprender#8039 — what of a shapes graph is judged: the predicates that are known, and the shapes with a target.

use std::collections::BTreeSet;

use crate::ontology::rdf::{Graph, Term, RDF_TYPE};
use crate::ontology::shacl_terms::{name, sh, unsupported, Terms, SH_NS};
use crate::ontology::shacl_values::VALUE_COMPONENTS;
use crate::ontology::shapes::{is_instance_term, PropertyShape, Severity, ShapeError, RDF_NS};
use crate::ontology::shapes_logic::Logic;

const RDFS_CLASS: &str = "http://www.w3.org/2000/01/rdf-schema#Class";
const OWL_IMPORTS: &str = "http://www.w3.org/2002/07/owl#imports";

/// Predicates any shape may carry.
pub const ANY: &[&str] = &[
    "severity",
    "message",
    "deactivated",
    "name",
    "description",
    "order",
    "group",
    "and",
    "or",
    "xone",
    "not",
    "node",
    "targetClass",
    "targetSubjectsOf",
];
/// Predicates of a node shape only.
pub const NODE: &[&str] = &["property", "closed", "ignoredProperties"];
/// Predicates of a property shape only, beside [`VALUE_COMPONENTS`].
pub const PROPERTY: &[&str] = &[
    "path",
    "qualifiedValueShape",
    "qualifiedMinCount",
    "qualifiedMaxCount",
];

/// Every `sh:` predicate anywhere must be one of the lists, and nothing is imported.
///
/// # Errors
/// The first that is not.
pub fn refuse_unknown(graph: &Graph) -> Result<(), ShapeError> {
    let judged = [ANY, NODE, PROPERTY, VALUE_COMPONENTS];
    for t in graph.iter() {
        if t.predicate == OWL_IMPORTS {
            return Err(unsupported(&name(&t.subject), "owl:imports".into()));
        }
        if let Some(local) = t.predicate.strip_prefix(SH_NS) {
            if !judged.iter().any(|l| l.contains(&local)) {
                return Err(unsupported(&name(&t.subject), format!("sh:{local}")));
            }
        }
    }
    Ok(())
}

/// The nodes that declare a target, in term order.
#[must_use]
pub fn targeted(graph: &Graph) -> BTreeSet<Term> {
    let (class, subjects) = (sh("targetClass"), sh("targetSubjectsOf"));
    graph
        .iter()
        .filter(|t| {
            t.predicate == class
                || t.predicate == subjects
                || (t.predicate == RDF_TYPE && implicit_class(graph, &t.subject))
        })
        .map(|t| t.subject.clone())
        .collect()
}

/// SHACL §2.1.3.3: a shape that is also an `rdfs:Class` targets its instances. An `owl:Class` is one only where
/// the graph says so.
fn implicit_class(graph: &Graph, node: &Term) -> bool {
    let a = |class: &str| is_instance_term(graph, node, class);
    a(RDFS_CLASS) && (a(&sh("NodeShape")) || a(&sh("PropertyShape")))
}

/// The target classes of `root`, and the predicates whose subjects it targets.
///
/// # Errors
/// A target that is no IRI.
pub fn targets_of(terms: Terms<'_>, root: &Term) -> Result<(Vec<String>, Vec<String>), ShapeError> {
    let mut classes = Vec::new();
    for c in terms.all(root, "targetClass") {
        classes.push(Terms::iri_of(root, "targetClass", c)?);
    }
    if implicit_class(terms.graph, root) {
        let types = terms.graph.objects_of(root, RDF_TYPE);
        let shape = [sh("NodeShape"), sh("PropertyShape")];
        if !types
            .iter()
            .any(|t| t.as_iri().is_some_and(|i| shape.iter().any(|s| s == i)))
        {
            // Apache Jena sees no target here, the specification does
            let what = "a class that is a shape by a subclass of sh:NodeShape";
            return Err(unsupported(&name(root), what.into()));
        }
        classes.push(Terms::iri_of(root, "targetClass", root)?);
    }
    let mut subjects = Vec::new();
    for p in terms.all(root, "targetSubjectsOf") {
        subjects.push(Terms::iri_of(root, "targetSubjectsOf", p)?);
    }
    Ok((classes, subjects))
}

/// A property shape that constrains nothing yet.
#[must_use]
pub fn bare(path: String) -> PropertyShape {
    PropertyShape {
        path,
        min_count: None,
        max_count: None,
        datatype: None,
        class: None,
        node_kind: None,
        r#in: None,
        pattern: None,
        min_length: None,
        max_length: None,
        node: None,
        less_than: None,
        less_than_or_equals: None,
        equals: None,
        flags: None,
        has_value: None,
        qualified: None,
        min_inclusive: None,
        max_inclusive: None,
        min_exclusive: None,
        max_exclusive: None,
        resolves: None,
        severity: Severity::Violation,
        logic: Logic {
            strict: true,
            ..Logic::default()
        },
    }
}

/// `sh:path`: one predicate, or a list of two or more, joined by a space as the model holds it.
///
/// # Errors
/// No path, two, or any other kind of path.
pub fn path(terms: Terms<'_>, node: &Term) -> Result<String, ShapeError> {
    let bad = |what: &str| unsupported(&name(node), format!("sh:path {what}"));
    let value = terms.one(node, "path")?.ok_or_else(|| bad("missing"))?;
    let steps = match value {
        Term::Blank(_) => terms.list(node, value)?,
        _ => vec![value],
    };
    if value.is_blank() && steps.len() < 2 {
        return Err(bad("that is neither a predicate nor a sequence"));
    }
    let nil = format!("{RDF_NS}nil");
    let steps: Vec<&str> = steps
        .iter()
        // `()` is the empty sequence, not a predicate named rdf:nil
        .map(|s| s.as_iri().filter(|i| !i.contains(' ') && *i != nil))
        .collect::<Option<_>>()
        .ok_or_else(|| bad("with a step that is not a predicate"))?;
    Ok(steps.join(" "))
}
