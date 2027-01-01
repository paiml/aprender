//! PVSHACL-001 B3a — W3C SHACL 1.0 §2.1.3 target selectors over [`TripleIndex`].
//!
//! Implements all five SHACL target mechanisms:
//! 1. `sh:targetNode` (§2.1.3.1) — includes declared nodes even when absent from the data graph.
//! 2. `sh:targetClass` (§2.1.3.2) — instances of the class and its `rdfs:subClassOf*` subclasses.
//! 3. Implicit class target (§2.1.3.3) — shape (`sh:NodeShape`/`sh:PropertyShape`) is also an `rdfs:Class` instance (`rdfs:subClassOf*`).
//! 4. `sh:targetSubjectsOf` (§2.1.3.4) — subjects of triples with the declared predicate.
//! 5. `sh:targetObjectsOf` (§2.1.3.5) — objects of triples with the declared predicate.

use std::collections::BTreeSet;

pub use crate::ontology::index::{TripleIndex, RDFS_NS, RDFS_SUBCLASS_OF, RDF_NS};
use crate::ontology::rdf::{Term, RDF_TYPE};
pub use crate::ontology::shacl_known::SH_NS as SHACL_NS;

pub const RDFS_CLASS: &str = "http://www.w3.org/2000/01/rdf-schema#Class";
pub const OWL_CLASS: &str = "http://www.w3.org/2002/07/owl#Class";
pub const SH_TARGET_NODE: &str = "http://www.w3.org/ns/shacl#targetNode";
pub const SH_TARGET_CLASS: &str = "http://www.w3.org/ns/shacl#targetClass";
pub const SH_TARGET_SUBJECTS_OF: &str = "http://www.w3.org/ns/shacl#targetSubjectsOf";
pub const SH_TARGET_OBJECTS_OF: &str = "http://www.w3.org/ns/shacl#targetObjectsOf";

/// Extracted SHACL 1.0 §2.1.3 target declarations for a single shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSpec {
    pub shape_id: Term,
    /// True when `shape_id` is both a SHACL shape (`sh:NodeShape`/`sh:PropertyShape`) and an `rdfs:Class` instance (§2.1.3.3).
    pub is_implicit_class: bool,
    /// Explicit node targets (`sh:targetNode`).
    pub target_nodes: Vec<Term>,
    /// Explicit class targets (`sh:targetClass`).
    pub target_classes: Vec<Term>,
    /// Predicate IRIs for `sh:targetSubjectsOf`.
    pub target_subjects_of: Vec<String>,
    /// Predicate IRIs for `sh:targetObjectsOf`.
    pub target_objects_of: Vec<String>,
}

impl TargetSpec {
    /// Returns `true` when the shape declares no target mechanism at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        !self.is_implicit_class
            && self.target_nodes.is_empty()
            && self.target_classes.is_empty()
            && self.target_subjects_of.is_empty()
            && self.target_objects_of.is_empty()
    }
}

/// Extract all five W3C SHACL 1.0 §2.1.3 target declarations for `shape_id` from `shapes_index`.
#[must_use]
pub fn extract_target_spec(shapes_index: &TripleIndex, shape_id: &Term) -> TargetSpec {
    let rdf_type = Term::iri(RDF_TYPE);
    let shape_types = shapes_index.objects_of(shape_id, &rdf_type);
    // W3C SHACL 1.0 §2.1.3.3: implicit class target applies iff `shape_id` is a SHACL instance of
    // `sh:NodeShape` or `sh:PropertyShape` AND a SHACL instance of `rdfs:Class` (via `rdfs:subClassOf*`).
    let rdfs_classes = shapes_index.subclasses_of(&Term::iri(RDFS_CLASS));
    let sh_node_shapes = shapes_index.subclasses_of(&Term::iri(format!("{SHACL_NS}NodeShape")));
    let sh_prop_shapes = shapes_index.subclasses_of(&Term::iri(format!("{SHACL_NS}PropertyShape")));
    let is_shacl_shape = shape_types
        .iter()
        .any(|t| sh_node_shapes.contains(*t) || sh_prop_shapes.contains(*t));
    let is_rdfs_class = shape_types.iter().any(|t| rdfs_classes.contains(*t));
    let is_implicit_class = is_shacl_shape && is_rdfs_class;

    let target_nodes = shapes_index
        .objects_of(shape_id, &Term::iri(SH_TARGET_NODE))
        .into_iter()
        .cloned()
        .collect();

    let target_classes = shapes_index
        .objects_of(shape_id, &Term::iri(SH_TARGET_CLASS))
        .into_iter()
        .cloned()
        .collect();

    let target_subjects_of = shapes_index
        .objects_of(shape_id, &Term::iri(SH_TARGET_SUBJECTS_OF))
        .into_iter()
        .filter_map(Term::as_iri)
        .map(str::to_owned)
        .collect();

    let target_objects_of = shapes_index
        .objects_of(shape_id, &Term::iri(SH_TARGET_OBJECTS_OF))
        .into_iter()
        .filter_map(Term::as_iri)
        .map(str::to_owned)
        .collect();

    TargetSpec {
        shape_id: shape_id.clone(),
        is_implicit_class,
        target_nodes,
        target_classes,
        target_subjects_of,
        target_objects_of,
    }
}

/// Resolve all focus nodes selected by `spec` against `data_index`.
///
/// Returned terms are deduplicated and sorted in canonical [`Term`] order.
#[must_use]
pub fn resolve_targets(data_index: &TripleIndex, spec: &TargetSpec) -> Vec<Term> {
    let mut focus = BTreeSet::new();

    // §2.1.3.1 sh:targetNode — included even if absent from data_index.
    for node in &spec.target_nodes {
        focus.insert(node.clone());
    }

    // §2.1.3.2 sh:targetClass and §2.1.3.3 implicit class targets.
    let rdf_type = Term::iri(RDF_TYPE);
    let implicit = spec.is_implicit_class.then_some(&spec.shape_id);
    for cls in spec.target_classes.iter().chain(implicit) {
        for sub in data_index.subclasses_of(cls) {
            for subj in data_index.subjects_of(&rdf_type, &sub) {
                focus.insert(subj.clone());
            }
        }
    }

    // §2.1.3.4 sh:targetSubjectsOf.
    for pred in &spec.target_subjects_of {
        let p = Term::iri(pred.as_str());
        for triple in data_index.match_pattern(None, Some(&p), None) {
            focus.insert(triple.subject.clone());
        }
    }

    // §2.1.3.5 sh:targetObjectsOf.
    for pred in &spec.target_objects_of {
        let p = Term::iri(pred.as_str());
        for triple in data_index.match_pattern(None, Some(&p), None) {
            focus.insert(triple.object.clone());
        }
    }

    focus.into_iter().collect()
}

#[cfg(test)]
#[path = "shacl_targets_tests.rs"]
mod tests;
