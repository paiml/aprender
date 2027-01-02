//! PVSHACL-001 C8 — DX-5 deterministic validation telemetry (`ValidationStats`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ontology::index::TripleIndex;
use crate::ontology::path::eval_path;
use crate::ontology::rdf::Term;
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_parse_rdf::{CoreConstraint, RdfShapeGraph};
use crate::ontology::shacl_report::{Severity, ValidationReport};
use crate::ontology::shacl_targets::resolve_targets;

/// Per-constraint evaluation telemetry (`evaluated > 0`, `value_nodes > 0`, `violations`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstraintEvalCounter {
    pub shape: String,
    pub component: String,
    pub evaluated: usize,
    pub value_nodes: usize,
    pub violations: usize,
}

/// Deterministic DX-5 validation telemetry snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationStats {
    pub triple_count: usize,
    pub unique_predicates: usize,
    pub shape_count: usize,
    pub focus_nodes_by_shape: BTreeMap<String, usize>,
    pub evaluations_by_component: BTreeMap<String, usize>,
    pub constraint_counters: Vec<ConstraintEvalCounter>,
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

    /// Return `"<shape> (<component>)"` for any constraint counter with `evaluated == 0`.
    #[must_use]
    pub fn vacuous_constraints(&self) -> Vec<String> {
        self.constraint_counters
            .iter()
            .filter(|c| c.evaluated == 0)
            .map(|c| format!("{} ({})", c.shape, c.component))
            .collect()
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
        CoreConstraint::QualifiedValueShape { .. } => "sh:QualifiedMinCountConstraintComponent",
        CoreConstraint::Closed { .. } => "sh:ClosedConstraintComponent",
        CoreConstraint::HasValue(_) => "sh:HasValueConstraintComponent",
        CoreConstraint::In(_) => "sh:InConstraintComponent",
    }
}

fn short_component(iri: &str) -> String {
    iri.strip_prefix(SH_NS)
        .map_or_else(|| iri.to_owned(), |local| format!("sh:{local}"))
}

fn count_constraint(
    shapes: &RdfShapeGraph,
    c: &CoreConstraint,
    focus_count: usize,
    visited: &mut BTreeSet<Term>,
    counts: &mut BTreeMap<String, usize>,
) {
    if let CoreConstraint::QualifiedValueShape {
        shape: child,
        min,
        max,
        ..
    } = c
    {
        if min.is_some() {
            *counts
                .entry("sh:QualifiedMinCountConstraintComponent".to_owned())
                .or_insert(0) += focus_count;
        }
        if max.is_some() {
            *counts
                .entry("sh:QualifiedMaxCountConstraintComponent".to_owned())
                .or_insert(0) += focus_count;
        }
        count_shape_components(shapes, child, focus_count, visited, counts);
        return;
    }
    *counts.entry(component_name(c).to_owned()).or_insert(0) += focus_count;
    match c {
        CoreConstraint::Property(child)
        | CoreConstraint::Node(child)
        | CoreConstraint::Not(child) => {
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
        count_constraint(shapes, c, focus_count, visited, counts);
    }
    let active_sparql = shape.sparql.iter().filter(|s| !s.deactivated).count();
    if active_sparql > 0 {
        *counts
            .entry("sh:SPARQLConstraintComponent".to_owned())
            .or_insert(0) += active_sparql * focus_count;
    }
}

struct CounterCtx<'a> {
    data: &'a TripleIndex,
    shapes: &'a RdfShapeGraph,
    visited: BTreeSet<Term>,
    out: BTreeMap<(String, String), (usize, usize)>,
}

impl<'a> CounterCtx<'a> {
    fn new(data: &'a TripleIndex, shapes: &'a RdfShapeGraph) -> Self {
        Self {
            data,
            shapes,
            visited: BTreeSet::new(),
            out: BTreeMap::new(),
        }
    }

    fn bump(&mut self, shape_key: &str, component: &str, eval_n: usize, value_nodes_n: usize) {
        let entry = self
            .out
            .entry((shape_key.to_owned(), component.to_owned()))
            .or_insert((0, 0));
        entry.0 += eval_n;
        entry.1 += value_nodes_n;
    }

    fn record_constraint(
        &mut self,
        shape_key: &str,
        c: &CoreConstraint,
        focus_nodes: &[Term],
        value_nodes_n: usize,
    ) {
        let eval_n = focus_nodes.len();
        if let CoreConstraint::QualifiedValueShape {
            shape: child,
            min,
            max,
            ..
        } = c
        {
            if min.is_some() {
                self.bump(
                    shape_key,
                    "sh:QualifiedMinCountConstraintComponent",
                    eval_n,
                    value_nodes_n,
                );
            }
            if max.is_some() {
                self.bump(
                    shape_key,
                    "sh:QualifiedMaxCountConstraintComponent",
                    eval_n,
                    value_nodes_n,
                );
            }
            self.record_shape(child, focus_nodes);
            return;
        }
        self.bump(shape_key, component_name(c), eval_n, value_nodes_n);
        match c {
            CoreConstraint::Property(child)
            | CoreConstraint::Node(child)
            | CoreConstraint::Not(child) => {
                self.record_shape(child, focus_nodes);
            }
            CoreConstraint::And(children)
            | CoreConstraint::Or(children)
            | CoreConstraint::Xone(children) => {
                for child in children {
                    self.record_shape(child, focus_nodes);
                }
            }
            _ => {}
        }
    }

    fn record_shape(&mut self, shape_id: &Term, focus_nodes: &[Term]) {
        const STATS_PATH_MAX_STEPS: usize = 50_000;
        if !self.visited.insert(shape_id.clone()) {
            return;
        }
        let Some(shape) = self.shapes.shapes.get(shape_id) else {
            return;
        };
        if shape.deactivated {
            return;
        }
        let value_nodes_n: usize = match &shape.path {
            Some(path) => focus_nodes
                .iter()
                .map(|f| eval_path(self.data, f, path, STATS_PATH_MAX_STEPS).map_or(0, |v| v.len()))
                .sum(),
            None => focus_nodes.len(),
        };
        let shape_key = shape_id.to_string();
        for c in &shape.constraints {
            self.record_constraint(&shape_key, c, focus_nodes, value_nodes_n);
        }
        let active_sparql = shape.sparql.iter().filter(|s| !s.deactivated).count();
        if active_sparql > 0 {
            self.bump(
                &shape_key,
                "sh:SPARQLConstraintComponent",
                active_sparql * focus_nodes.len(),
                active_sparql * value_nodes_n,
            );
        }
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
    collect_stats_impl(data, None, shapes, report, elapsed_us)
}

/// Collect deterministic DX-5 validation telemetry including Pillar 1 custom `sh:target` focus nodes.
#[must_use]
pub fn collect_stats_with_shapes_index(
    data: &TripleIndex,
    shapes_idx: &TripleIndex,
    shapes: &RdfShapeGraph,
    report: &ValidationReport,
    elapsed_us: u64,
) -> ValidationStats {
    collect_stats_impl(data, Some(shapes_idx), shapes, report, elapsed_us)
}

#[allow(clippy::too_many_arguments)]
fn resolve_stats_focus_nodes(
    data: &TripleIndex,
    shapes_idx: Option<&TripleIndex>,
    shapes: &RdfShapeGraph,
    af_doc: Option<&crate::ontology::shacl_af::ast::AfDocument>,
    eff: &crate::ontology::shacl_af::eval::EffectiveIndex<'_>,
    af_budget: &mut crate::ontology::shacl_af::eval::AfEvalBudget,
    id: &Term,
    shape: &crate::ontology::shacl_parse_rdf::RdfShape,
) -> Option<Vec<Term>> {
    let mut focus_set: BTreeSet<Term> = if shape.targets.is_empty() {
        BTreeSet::new()
    } else {
        resolve_targets(data, &shape.targets).into_iter().collect()
    };
    if let (Some(sidx), Some(doc)) = (shapes_idx, af_doc) {
        let env = crate::ontology::shacl_af::eval::AfEvalEnv {
            eff,
            shapes_idx: sidx,
            shapes,
            doc,
        };
        if let Ok(custom) =
            crate::ontology::shacl_af::eval::resolve_custom_targets(&env, id, af_budget)
        {
            focus_set.extend(custom);
        }
    }
    let has_custom_target =
        af_doc.is_some_and(|doc| doc.targets.iter().any(|ct| ct.owning_shape() == id));
    if shape.targets.is_empty() && !has_custom_target {
        None
    } else {
        Some(focus_set.into_iter().collect())
    }
}

fn collect_stats_impl(
    data: &TripleIndex,
    shapes_idx: Option<&TripleIndex>,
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
    let mut counter_ctx = CounterCtx::new(data, shapes);

    let af_doc = shapes_idx.and_then(|sidx| {
        crate::ontology::shacl_af::parse::parse_af_document(sidx)
            .ok()
            .filter(|d| !d.targets.is_empty())
    });
    let eff = crate::ontology::shacl_af::eval::EffectiveIndex::new(data);
    let mut af_budget = crate::ontology::shacl_af::eval::AfEvalBudget::default();

    for (id, shape) in &shapes.shapes {
        if shape.deactivated {
            continue;
        }
        let Some(focus_nodes) = resolve_stats_focus_nodes(
            data,
            shapes_idx,
            shapes,
            af_doc.as_ref(),
            &eff,
            &mut af_budget,
            id,
            shape,
        ) else {
            continue;
        };
        let n = focus_nodes.len();
        focus_nodes_by_shape.insert(id.to_string(), n);
        let mut visited = BTreeSet::new();
        count_shape_components(shapes, id, n, &mut visited, &mut evaluations_by_component);
        counter_ctx.visited.clear();
        counter_ctx.record_shape(id, &focus_nodes);
    }
    let counter_map = counter_ctx.out;

    let precounted: BTreeSet<String> = evaluations_by_component.keys().cloned().collect();
    let mut violation_count = 0usize;
    let mut warning_count = 0usize;
    let mut info_count = 0usize;
    let mut violations_by_key: BTreeMap<(String, String), usize> = BTreeMap::new();
    for r in &report.results {
        match r.severity {
            Severity::Violation => violation_count += 1,
            Severity::Warning => warning_count += 1,
            Severity::Info => info_count += 1,
        }
        let comp = short_component(&r.source_constraint_component);
        if !precounted.contains(&comp) {
            *evaluations_by_component.entry(comp.clone()).or_insert(0) += 1;
        }
        if r.severity == Severity::Violation {
            *violations_by_key
                .entry((r.source_shape.to_string(), comp))
                .or_insert(0) += 1;
        }
    }

    let constraint_counters = counter_map
        .into_iter()
        .map(|((shape, component), (evaluated, value_nodes))| {
            let violations = violations_by_key
                .get(&(shape.clone(), component.clone()))
                .copied()
                .unwrap_or(0);
            ConstraintEvalCounter {
                shape,
                component,
                evaluated,
                value_nodes,
                violations,
            }
        })
        .collect();

    ValidationStats {
        triple_count: data.len(),
        unique_predicates,
        shape_count: shapes.shapes.len(),
        focus_nodes_by_shape,
        evaluations_by_component,
        constraint_counters,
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
