//! aprender#8039 — the lists of what is known of SHACL. A `sh:` name that is on none of them is refused by its
//! name, wherever it stands in the shapes; there is no other list.

use crate::ontology::rdf::{Graph, Term};

/// The SHACL namespace.
pub const SH_NS: &str = "http://www.w3.org/ns/shacl#";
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

/// The components of a property shape that judge its values.
pub const VALUE_COMPONENTS: &[&str] = &[
    "minCount",
    "maxCount",
    "datatype",
    "class",
    "nodeKind",
    "in",
    "hasValue",
    "minLength",
    "maxLength",
    "pattern",
    "flags",
    "minInclusive",
    "maxInclusive",
    "minExclusive",
    "maxExclusive",
    "equals",
    "lessThan",
    "lessThanOrEquals",
    "disjoint",
];
/// The `sh:` names that may stand as a value: the two classes, the node kinds and the severities.
pub const VALUES: &[&str] = &[
    "NodeShape",
    "PropertyShape",
    "IRI",
    "BlankNode",
    "Literal",
    "BlankNodeOrIRI",
    "BlankNodeOrLiteral",
    "IRIOrLiteral",
    "Violation",
    "Warning",
    "Info",
];

/// The first `sh:` name, as a predicate or as a value, that is on none of the lists, or an import of other shapes:
/// the node that carries it, and the name.
#[must_use]
pub fn unknown(graph: &Graph) -> Option<(Term, String)> {
    let predicates = [ANY, NODE, PROPERTY, VALUE_COMPONENTS];
    graph.iter().find_map(|t| {
        if t.predicate == OWL_IMPORTS {
            return Some((t.subject.clone(), "owl:imports".into()));
        }
        let value = t.object.as_iri().and_then(|i| i.strip_prefix(SH_NS));
        let predicate = t.predicate.strip_prefix(SH_NS);
        let named = value
            .filter(|v| !VALUES.contains(v))
            .or_else(|| predicate.filter(|p| !predicates.iter().any(|l| l.contains(p))));
        named.map(|local| (t.subject.clone(), format!("sh:{local}")))
    })
}

#[cfg(test)]
#[path = "shacl_known_tests.rs"]
mod tests;
