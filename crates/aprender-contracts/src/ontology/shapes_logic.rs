//! aprender#8039 — `sh:and`, `sh:or`, `sh:xone`, `sh:not`, `sh:node` and `sh:disjoint`, on node shapes and on
//! property shapes (SHACL §4.5.2, §4.6). A [`Logic`] is empty for every shape the YAML front end builds, so what
//! `shape:` blocks accept and refuse does not change.

use crate::ontology::rdf::{Graph, Term};
use crate::ontology::shapes::{validate_focus, NodeShape, Severity, ValidationResult};

/// The components of one shape that [`crate::ontology::shapes`] has no field of its own for. Each list entry is
/// one declaration, so a shape may declare a component more than once.
#[derive(Debug, Clone, Default)]
pub struct Logic {
    /// `sh:and`: the node conforms to every member.
    pub and: Vec<Vec<NodeShape>>,
    /// `sh:or`: to at least one.
    pub or: Vec<Vec<NodeShape>>,
    /// `sh:xone`: to exactly one.
    pub xone: Vec<Vec<NodeShape>>,
    /// `sh:not`: not to this.
    pub not: Vec<NodeShape>,
    /// `sh:node`: to this.
    pub node: Vec<NodeShape>,
    /// `sh:disjoint` (property shapes): no value is also an object of this predicate.
    pub disjoint: Vec<String>,
    /// `sh:severity` of a NODE shape (a property shape has its own field).
    pub severity: Option<Severity>,
    /// `sh:message`: replaces the message of the shape's own results.
    pub message: Option<String>,
    /// SHACL's reading where the YAML dialect has its own: `sh:in` and `sh:hasValue` are term equality, a closed
    /// shape does not excuse `rdf:type`, and dates are checked as XSD defines them.
    pub strict: bool,
}

/// Does `node` conform to `shape`: no result at all, warnings included (SHACL §3.4).
fn conforms(graph: &Graph, shape: &NodeShape, node: &Term) -> bool {
    let mut results = Vec::new();
    validate_focus(graph, shape, node, &mut results);
    results.is_empty()
}

impl Logic {
    /// The declarations `node` fails: `(component, what to say)`, one per failed declaration.
    pub(crate) fn failed(&self, graph: &Graph, node: &Term) -> Vec<(&'static str, &'static str)> {
        let ok = |s: &NodeShape| conforms(graph, s, node);
        let mut out = Vec::new();
        for members in &self.and {
            if !members.iter().all(ok) {
                out.push(("and", "does not conform to every `and` shape"));
            }
        }
        for members in &self.or {
            if !members.iter().any(ok) {
                out.push(("or", "conforms to no `or` shape"));
            }
        }
        for members in &self.xone {
            if members.iter().filter(|s| ok(s)).take(2).count() != 1 {
                out.push(("xone", "does not conform to exactly one `xone` shape"));
            }
        }
        for shape in &self.not {
            if ok(shape) {
                out.push(("not", "conforms to the `not` shape"));
            }
        }
        for shape in &self.node {
            if !ok(shape) {
                out.push(("node", "does not conform to the `node` shape"));
            }
        }
        out
    }
}

/// `sh:message` replaces the message of every result a shape produced itself.
pub(crate) fn relabel(results: &mut [ValidationResult], message: Option<&str>) {
    if let Some(message) = message {
        for r in results {
            r.message = message.to_string();
        }
    }
}

#[cfg(test)]
#[path = "shapes_logic_tests.rs"]
mod tests;
