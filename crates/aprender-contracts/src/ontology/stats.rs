//! PVSHACL-001 C8 — DX-5 deterministic validation telemetry (`ValidationStats`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ontology::index::TripleIndex;
use crate::ontology::rdf::Term;
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_parse_rdf::{CoreConstraint, RdfShapeGraph};
use crate::ontology::shacl_report::{Severity, ValidationReport};
use crate::ontology::shacl_targets::resolve_targets;

/// Deterministic DX-5 validation telemetry snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationStats {
    pub triple_count: usize,
    pub unique_predicates: usize,
    pub shape_count: usize,
    pub focus_nodes_by_shape: BTreeMap<String, usize>,
    pub evaluations_by_component: BTreeMap<String, usize>,
    pub violation_count: usize,
    pub warning_count: usize,
    pub info_count: usize,
    pub conforms: bool,
    pub elapsed_us: u64,
}

impl ValidationStats {
    /// Serialize to deterministic pretty-printed JSON (all maps use `BTreeMap`).
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }
}

fn component_name(c: &CoreConstraint) -> &'static str {
    match c {
        CoreConstraint::Class(_) => "sh:ClassConstraintComponent",
        CoreConstraint::Datatype(_) => "sh:DatatypeConstraintComponent",
        CoreConstraint::NodeKind(_) => "sh:NodeKindConstraintComponent",
        CoreConstraint::MinCount(_) => "sh:MinCountConstraintComponent",
        CoreConstraint::MaxCount(_) => "sh:MaxCountConstraintComponent",
        CoreConstraint::MinExclusive(_) => "sh:MinExclusiveConstraintComponent",
        CoreConstraint::MinInclusive(_) => "sh:MinInclusiveConstraintComponent",
        CoreConstraint::MaxExclusive(_) => "sh:MaxExclusiveConstraintComponent",
        CoreConstraint::MaxInclusive(_) => "sh:MaxInclusiveConstraintComponent",
        CoreConstraint::MinLength(_) => "sh:MinLengthConstraintComponent",
        CoreConstraint::MaxLength(_) => "sh:MaxLengthConstraintComponent",
        CoreConstraint::Pattern { .. } => "sh:PatternConstraintComponent",
        CoreConstraint::LanguageIn(_) => "sh:LanguageInConstraintComponent",
        CoreConstraint::UniqueLang(_) => "sh:UniqueLangConstraintComponent",
        CoreConstraint::Equals(_) => "sh:EqualsConstraintComponent",
        CoreConstraint::Disjoint(_) => "sh:DisjointConstraintComponent",
        CoreConstraint::LessThan(_) => "sh:LessThanConstraintComponent",
        CoreConstraint::LessThanOrEquals(_) => "sh:LessThanOrEqualsConstraintComponent",
        CoreConstraint::Not(_) => "sh:NotConstraintComponent",
        CoreConstraint::And(_) => "sh:AndConstraintComponent",
        CoreConstraint::Or(_) => "sh:OrConstraintComponent",
        CoreConstraint::Xone(_) => "sh:XoneConstraintComponent",
        CoreConstraint::Node(_) => "sh:NodeConstraintComponent",
        CoreConstraint::Property(_) => "sh:PropertyConstraintComponent",
        CoreConstraint::QualifiedValueShape { .. } => "sh:QualifiedValueShapeConstraintComponent",
        CoreConstraint::Closed { .. } => "sh:ClosedConstraintComponent",
        CoreConstraint::HasValue(_) => "sh:HasValueConstraintComponent",
        CoreConstraint::In(_) => "sh:InConstraintComponent",
    }
}

fn short_component(iri: &str) -> String {
    iri.strip_prefix(SH_NS)
        .map_or_else(|| iri.to_owned(), |local| format!("sh:{local}"))
}

fn count_shape_components(
    shapes: &RdfShapeGraph,
    shape_id: &Term,
    focus_count: usize,
    visited: &mut BTreeSet<Term>,
    counts: &mut BTreeMap<String, usize>,
) {
    if focus_count == 0 || !visited.insert(shape_id.clone()) {
        return;
    }
    let Some(shape) = shapes.shapes.get(shape_id) else {
        return;
    };
    if shape.deactivated {
        return;
    }
    for c in &shape.constraints {
        *counts.entry(component_name(c).to_owned()).or_insert(0) += focus_count;
        match c {
            CoreConstraint::Property(child)
            | CoreConstraint::Node(child)
            | CoreConstraint::Not(child)
            | CoreConstraint::QualifiedValueShape { shape: child, .. } => {
                count_shape_components(shapes, child, focus_count, visited, counts);
            }
            CoreConstraint::And(children)
            | CoreConstraint::Or(children)
            | CoreConstraint::Xone(children) => {
                for child in children {
                    count_shape_components(shapes, child, focus_count, visited, counts);
                }
            }
            _ => {}
        }
    }
    let active_sparql = shape.sparql.iter().filter(|s| !s.deactivated).count();
    if active_sparql > 0 {
        *counts
            .entry("sh:SPARQLConstraintComponent".to_owned())
            .or_insert(0) += active_sparql * focus_count;
    }
}

/// Collect deterministic DX-5 validation telemetry from the indexed data graph,
/// parsed shapes graph, validation report, and wall-clock duration in microseconds.
#[must_use]
pub fn collect_stats(
    data: &TripleIndex,
    shapes: &RdfShapeGraph,
    report: &ValidationReport,
    elapsed_us: u64,
) -> ValidationStats {
    let unique_predicates = data
        .triples()
        .iter()
        .map(|t| t.predicate.as_str())
        .collect::<BTreeSet<_>>()
        .len();

    let mut focus_nodes_by_shape = BTreeMap::new();
    let mut evaluations_by_component = BTreeMap::new();

    for (id, shape) in &shapes.shapes {
        if shape.deactivated || shape.targets.is_empty() {
            continue;
        }
        let n = resolve_targets(data, &shape.targets).len();
        focus_nodes_by_shape.insert(id.to_string(), n);
        let mut visited = BTreeSet::new();
        count_shape_components(shapes, id, n, &mut visited, &mut evaluations_by_component);
    }

    let mut violation_count = 0usize;
    let mut warning_count = 0usize;
    let mut info_count = 0usize;
    for r in &report.results {
        match r.severity {
            Severity::Violation => violation_count += 1,
            Severity::Warning => warning_count += 1,
            Severity::Info => info_count += 1,
        }
        evaluations_by_component
            .entry(short_component(&r.source_constraint_component))
            .or_insert(1);
    }

    ValidationStats {
        triple_count: data.len(),
        unique_predicates,
        shape_count: shapes.shapes.len(),
        focus_nodes_by_shape,
        evaluations_by_component,
        violation_count,
        warning_count,
        info_count,
        conforms: report.conforms(),
        elapsed_us,
    }
}

#[cfg(test)]
#[path = "stats_tests.rs"]
mod tests;
