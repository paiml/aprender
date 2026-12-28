//! aprender#8039 — SHACL shapes read from an RDF graph, into the model [`crate::ontology::shapes`] validates.
//!
//! **Nothing is skipped.** An error is: a `sh:` name that is not on the lists of [`crate::ontology::shacl_known`];
//! one that is written where it is not judged (a count on a node shape); a second value of a component that is held
//! once; `owl:imports`; and a shape that reaches itself. A shape is judged when it has a target: `sh:targetClass`,
//! `sh:targetSubjectsOf`, or being an `rdfs:Class` too.

use std::collections::BTreeSet;

use crate::ontology::rdf::{Graph, Term, RDF_TYPE};
use crate::ontology::shacl_known::{ANY, NODE, PROPERTY, VALUE_COMPONENTS};
use crate::ontology::shacl_scope::{
    bare, bare_node, declared, path, per_target, refuse_unknown, targeted, targets_of,
};
use crate::ontology::shacl_terms::{malformed, name, sh, unsupported, Terms};
use crate::ontology::shacl_unjudged::unjudged_literal;
use crate::ontology::shapes::{NodeShape, PropertyShape, Qualified, ShapeError};
use crate::ontology::shapes_logic::Logic;

/// How deep shapes may refer to shapes, and how many a file may unfold to.
const MAX_DEPTH: usize = 64;
const MAX_SHAPES: usize = 100_000;

/// The shapes of `graph` that have a target, one per target. The others are read too: a shape that no target
/// reaches has to be well formed all the same, as Apache Jena asks.
///
/// # Errors
/// [`ShapeError`] for anything that is not judged exactly, and for a graph with no shape to judge.
pub fn shapes_from_graph(graph: &Graph) -> Result<Vec<NodeShape>, ShapeError> {
    refuse_unknown(graph)?;
    if let Some(literal) = unjudged_literal(graph) {
        let what = format!("the literal {literal}");
        return Err(unsupported("shapes", what));
    }
    let mut reader = Reader {
        terms: Terms { graph },
        stack: Vec::new(),
        read: BTreeSet::new(),
        built: 0,
    };
    let mut out = Vec::new();
    for root in targeted(graph) {
        reader.targets(&root, &mut out)?;
    }
    if out.is_empty() {
        return Err(malformed("shapes", "no shape with a target".into()));
    }
    for node in declared(graph) {
        if !reader.read.contains(&node) {
            reader.shape(&node)?;
        }
    }
    Ok(out)
}

struct Reader<'g> {
    terms: Terms<'g>,
    stack: Vec<Term>,
    read: BTreeSet<Term>,
    built: usize,
}

impl Reader<'_> {
    /// The logical components and the message, which node and property shapes share.
    fn logic(&mut self, node: &Term) -> Result<Logic, ShapeError> {
        self.terms.order(node)?;
        let mut logic = Logic {
            message: self.terms.text(node, "message")?,
            strict: true,
            ..Logic::default()
        };
        for (local, lists) in [
            ("and", &mut logic.and),
            ("or", &mut logic.or),
            ("xone", &mut logic.xone),
        ] {
            for head in self.terms.all(node, local) {
                let members = self.terms.list(node, head)?;
                if members.is_empty() {
                    return Err(malformed(&name(node), format!("sh:{local} of no shape")));
                }
                let shapes = members.into_iter().map(|m| self.shape(m));
                lists.push(shapes.collect::<Result<_, _>>()?);
            }
        }
        for m in self.terms.all(node, "not") {
            logic.not.push(self.shape(m)?);
        }
        for m in self.terms.all(node, "node") {
            if !self.terms.all(m, "path").is_empty() {
                return Err(malformed(&name(node), "sh:node of a property shape".into()));
            }
            logic.node.push(self.shape(m)?);
        }
        Ok(logic)
    }

    /// The shape `node` names: a node shape, or, with `sh:path`, a node shape of that one property.
    fn shape(&mut self, node: &Term) -> Result<NodeShape, ShapeError> {
        let id = name(node);
        if self.terms.graph.predicates_of_term(node).is_empty() {
            let what = "is referred to as a shape and declares nothing";
            return Err(malformed(&id, what.into()));
        }
        if self.stack.contains(node) {
            return Err(unsupported(&id, "a shape that refers to itself".into()));
        }
        self.built += 1;
        if self.stack.len() >= MAX_DEPTH || self.built > MAX_SHAPES {
            return Err(unsupported(&id, "that many nested shapes".into()));
        }
        self.stack.push(node.clone());
        self.read.insert(node.clone());
        let shape = self.node_shape(node, id);
        self.stack.pop();
        shape
    }

    fn node_shape(&mut self, node: &Term, id: String) -> Result<NodeShape, ShapeError> {
        let mut out = bare_node(id);
        let terms = self.terms;
        if !terms.all(node, "path").is_empty() {
            out.properties.push(self.property(node)?);
            return Ok(out);
        }
        let property = sh("PropertyShape");
        let types = terms.graph.objects_of(node, RDF_TYPE);
        if types.iter().any(|t| t.as_iri() == Some(&property)) {
            return Err(malformed(&out.id, "a property with no sh:path".into()));
        }
        terms.only(node, &[ANY, NODE], "node shape")?;
        let unset = out.clone();
        out.closed = terms.flag(node, "closed")?;
        if let Some(head) = terms.one(node, "ignoredProperties")? {
            for member in terms.list(node, head)? {
                let iri = Terms::iri_of(node, "ignoredProperties", member)?;
                out.ignored_properties.push(iri);
            }
        }
        for p in terms.all(node, "property") {
            if terms.all(p, "path").is_empty() {
                return Err(malformed(&name(p), "a property with no sh:path".into()));
            }
            out.properties.push(self.property(p)?);
        }
        out.logic = self.logic(node)?;
        out.logic.severity = Some(terms.severity(node)?);
        // every node conforms to a deactivated shape (SHACL §2.1.5), which has to be well formed all the same
        let off = terms.flag(node, "deactivated")?;
        Ok(if off { unset } else { out })
    }

    fn property(&mut self, node: &Term) -> Result<PropertyShape, ShapeError> {
        let terms = self.terms;
        self.read.insert(node.clone());
        terms.only(node, &[ANY, PROPERTY, VALUE_COMPONENTS], "property shape")?;
        let mut p = bare(path(terms, node)?);
        let unset = p.clone();
        p.qualified = self.qualified(node)?;
        p.severity = terms.severity(node)?;
        p.logic = self.logic(node)?;
        terms.values(node, &mut p)?;
        let off = terms.flag(node, "deactivated")?;
        Ok(if off { unset } else { p })
    }

    fn qualified(&mut self, node: &Term) -> Result<Option<Qualified>, ShapeError> {
        let min = self.terms.count(node, "qualifiedMinCount")?;
        let max = self.terms.count(node, "qualifiedMaxCount")?;
        match (self.terms.one(node, "qualifiedValueShape")?, min.or(max)) {
            (None, None) => Ok(None),
            (Some(inner), Some(_)) => Ok(Some(Qualified {
                shape: Box::new(self.shape(inner)?),
                min,
                max,
            })),
            _ => Err(malformed(
                &name(node),
                "sh:qualifiedValueShape and a qualified count go together".into(),
            )),
        }
    }

    /// One judged shape per target of `root`; a deactivated shape targets nothing.
    fn targets(&mut self, root: &Term, out: &mut Vec<NodeShape>) -> Result<(), ShapeError> {
        let terms = self.terms;
        let (classes, subjects) = targets_of(terms, root)?;
        let shape = self.shape(root)?;
        if terms.flag(root, "deactivated")? {
            return Ok(());
        }
        out.extend(per_target(&shape, classes, subjects));
        Ok(())
    }
}

#[cfg(test)]
#[path = "shacl_rdf_tests.rs"]
mod tests;
