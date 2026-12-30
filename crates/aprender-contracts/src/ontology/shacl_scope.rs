//! aprender#8039 — what of a shapes graph is judged: the predicates that are known, and the shapes with a target.

use std::collections::BTreeSet;

use crate::ontology::rdf::{Graph, Term, RDF_TYPE};
use crate::ontology::shacl_known::{unknown, SH_NS};
use crate::ontology::shacl_terms::{name, sh, unsupported, Terms};
use crate::ontology::shapes::{
    is_instance_term, NodeShape, PropertyShape, Severity, ShapeError, RDF_NS,
};
use crate::ontology::shapes_logic::Logic;

const RDFS_CLASS: &str = "http://www.w3.org/2000/01/rdf-schema#Class";

/// Every name of SHACL must be known, and nothing is imported.
///
/// # Errors
/// The first that is not.
pub fn refuse_unknown(graph: &Graph) -> Result<(), ShapeError> {
    match unknown(graph) {
        Some((node, what)) => Err(unsupported(&name(&node), what)),
        None => Ok(()),
    }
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

/// The nodes that say they are a shape, or carry a predicate of one, in term order.
#[must_use]
pub fn declared(graph: &Graph) -> BTreeSet<Term> {
    let shapes = [sh("NodeShape"), sh("PropertyShape")];
    graph
        .iter()
        .filter(|t| {
            t.predicate.starts_with(SH_NS)
                || (t.predicate == RDF_TYPE
                    && t.object
                        .as_iri()
                        .is_some_and(|i| shapes.iter().any(|s| s == i)))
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

/// A node shape without a target that constrains nothing yet.
#[must_use]
pub fn bare_node(id: String) -> NodeShape {
    NodeShape {
        id,
        target_class: String::new(),
        target_subjects_of: None,
        closed: false,
        ignored_properties: Vec::new(),
        properties: Vec::new(),
        or: Vec::new(),
        not: None,
        allow_empty: None,
        logic: Logic {
            strict: true,
            ..Logic::default()
        },
    }
}

/// `shape` once for each of its targets.
#[must_use]
pub fn per_target(
    shape: &NodeShape,
    classes: Vec<String>,
    subjects: Vec<String>,
) -> Vec<NodeShape> {
    let classes = classes.into_iter().map(|class| {
        let mut s = shape.clone();
        s.target_class = class;
        s
    });
    let subjects = subjects.into_iter().map(|predicate| {
        let mut s = shape.clone();
        s.target_subjects_of = Some(predicate);
        s
    });
    classes.chain(subjects).collect()
}

/// A property shape that constrains nothing yet.
#[must_use]
pub fn bare(path: String) -> PropertyShape {
    PropertyShape {
        path,
        min_count: None,
        max_count: None,
        min_count_of: None,
        max_count_of: None,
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
