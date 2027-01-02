//! PVSHACL-002 Phase 1 PR-2 — Constraint-synthesized isolated positive & negative controls
//! and focus-count shrink alerts.
//!
//! Replaces bare-node-only positive controls with per-shape isolated in-memory graphs that
//! exercise `maxCount: 0`, `minCount >= 1`, value constraints (`datatype`, `nodeKind`, `class`,
//! `in`, `pattern`, `minLength`, `maxLength`, `hasValue`, numeric bounds), `closed` shapes,
//! and companion `sh:sparql` fixtures — without ever mutating `contracts.nt` or the corpus graph.

use std::collections::BTreeMap;

use crate::ontology::arming::ArmedShapes;
use crate::ontology::index::TripleIndex;
use crate::ontology::rdf::{Graph, Term, RDF_TYPE};
use crate::ontology::shacl_sparql_eval::validate_shacl_full;
use crate::ontology::shapes::{self, NodeKind, NodeShape, PropertyShape, XSD_NS};

/// Which synthesis strategy produced the isolated positive control for a shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlStrategy {
    /// Omitted a `minCount >= 1` property on the synthetic focus node.
    MinCountOmission,
    /// Planted `maxCount + 1` edges on a `maxCount`-constrained property (including `maxCount: 0`).
    MaxCountOverflow,
    /// Planted a value violating `datatype`, `nodeKind`, `class`, `in`, `pattern`, length, or bound.
    ValueConstraintViolation,
    /// Planted an undeclared property on a `closed: true` shape.
    ClosedExtraProperty,
    /// Verified a `sh:sparql` shape using an explicit isolated companion fixture.
    SparqlCompanionFixture,
    /// Fallback bare typed focus node when no more specific property constraint was found.
    FallbackBareNode,
}

/// Outcome of running isolated positive & negative controls for one shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeControlResult {
    pub shape_id: String,
    pub positive_control_fired: bool,
    pub negative_control_conformed: bool,
    pub strategy: ControlStrategy,
    pub detail: String,
}

/// Companion positive/negative fixture for a `sh:sparql`-bearing RDF shape.
#[derive(Debug, Clone)]
pub struct SparqlControlFixture {
    pub shape_iri: String,
    pub positive_graph: Graph,
    pub negative_graph: Graph,
}

/// Alert emitted when an armed shape's focus-node count drops below its baseline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FocusShrinkAlert {
    pub shape_id: String,
    pub baseline_focus: usize,
    pub current_focus: usize,
}

fn focus_iri(prefix: &str, shape_id: &str) -> String {
    format!("urn:pv:{prefix}:{shape_id}")
}

fn insert_target_trigger(graph: &mut Graph, focus: &str, shape: &NodeShape) {
    if !shape.target_class.is_empty() {
        graph.insert(
            focus.to_owned(),
            RDF_TYPE,
            Term::iri(shape.target_class.clone()),
        );
    }
    if let Some(pred) = &shape.target_subjects_of {
        graph.insert(focus.to_owned(), pred.clone(), Term::string("pc-subject"));
    }
}

fn first_path_pred(path: &str) -> &str {
    path.split_whitespace().next().unwrap_or(path)
}

fn insert_path_value(graph: &mut Graph, focus: &str, path: &str, val: Term) {
    let segs: Vec<&str> = path.split_whitespace().collect();
    if segs.is_empty() {
        return;
    }
    if segs.len() == 1 {
        graph.insert(focus.to_owned(), segs[0].to_owned(), val);
        return;
    }
    let mut cur = focus.to_owned();
    for (idx, seg) in segs.iter().enumerate() {
        if idx + 1 == segs.len() {
            graph.insert(cur.clone(), (*seg).to_owned(), val);
            break;
        }
        let next = format!("{focus}/hop/{idx}");
        graph.insert(cur, (*seg).to_owned(), Term::iri(next.clone()));
        cur = next;
    }
}

fn conforming_fallback_string(prop: &PropertyShape, ordinal: usize) -> Term {
    let base = format!("ok-{ordinal}");
    let min_len = prop.min_length.unwrap_or(0);
    if base.len() < min_len {
        return Term::string("a".repeat(min_len));
    }
    if let Some(max_len) = prop.max_length {
        let clamped: String = base.chars().take(max_len).collect();
        return Term::string(clamped);
    }
    Term::string(base)
}

/// Synthesize a term that conforms to `prop`'s value constraints.
fn conforming_term(prop: &PropertyShape, focus: &str, ordinal: usize) -> Term {
    if let Some(hv) = &prop.has_value {
        return hv.term();
    }
    if let Some(first) = prop.r#in.as_deref().and_then(|v| v.first()) {
        return first.term();
    }
    if let Some(class_iri) = &prop.class {
        return Term::iri(format!("{focus}/class/{ordinal}/{}", class_iri.len()));
    }
    if matches!(
        prop.node_kind,
        Some(NodeKind::Iri | NodeKind::BlankNodeOrIri)
    ) {
        return Term::iri(format!("{focus}/val/{ordinal}"));
    }
    if let Some(dt) = &prop.datatype {
        return conforming_literal_for_datatype(dt, prop, ordinal);
    }
    if let Some(bound) = prop.min_inclusive.as_ref().or(prop.max_inclusive.as_ref()) {
        return bound.clone();
    }
    conforming_fallback_string(prop, ordinal)
}

fn conforming_literal_for_datatype(dt: &str, prop: &PropertyShape, ordinal: usize) -> Term {
    let local = dt.strip_prefix(XSD_NS).unwrap_or(dt);
    match local {
        "boolean" => Term::boolean(true),
        "integer" | "int" | "long" | "nonNegativeInteger" | "positiveInteger" => {
            if let Some(Term::Literal { value, .. }) = &prop.min_inclusive {
                Term::typed(value.clone(), dt.to_owned())
            } else {
                Term::typed((ordinal + 1).to_string(), dt.to_owned())
            }
        }
        "decimal" | "double" | "float" => Term::typed(format!("{}.0", ordinal + 1), dt.to_owned()),
        "date" => Term::typed("2027-01-01", dt.to_owned()),
        "dateTime" => Term::typed("2027-01-01T00:00:00Z", dt.to_owned()),
        _ => {
            let min_len = prop.min_length.unwrap_or(0);
            let s = if min_len > 2 {
                "a".repeat(min_len)
            } else {
                format!("v{ordinal}")
            };
            Term::typed(s, dt.to_owned())
        }
    }
}

fn violating_node_or_type(prop: &PropertyShape, focus: &str) -> Option<Term> {
    if let Some(nk) = prop.node_kind {
        return Some(match nk {
            NodeKind::Iri | NodeKind::BlankNode | NodeKind::BlankNodeOrIri => {
                Term::string("__pc_not_iri__")
            }
            NodeKind::Literal | NodeKind::BlankNodeOrLiteral => {
                Term::iri(format!("{focus}/not-literal"))
            }
            NodeKind::IriOrLiteral => Term::Blank(999_999),
        });
    }
    if let Some(dt) = &prop.datatype {
        let local = dt.strip_prefix(XSD_NS).unwrap_or(dt);
        return Some(if local == "string" {
            Term::boolean(true)
        } else {
            Term::string("__pc_bad_datatype__")
        });
    }
    if prop.class.is_some() {
        return Some(Term::iri(format!("{focus}/untyped-instance")));
    }
    None
}

fn violating_lexical(prop: &PropertyShape) -> Option<Term> {
    if prop.r#in.is_some() {
        return Some(Term::string("__pc_not_in_enum__"));
    }
    if let Some((_, re)) = &prop.pattern {
        if let Some(cand) = ["", "___", "!!!", "000", "ZZZ"]
            .into_iter()
            .find(|c| !re.is_match(c))
        {
            return Some(Term::string(cand));
        }
    }
    if prop.min_length.is_some_and(|n| n > 0) {
        return Some(Term::string(""));
    }
    if let Some(max_len) = prop.max_length {
        return Some(Term::string("x".repeat(max_len + 1)));
    }
    if prop.has_value.is_some() {
        return Some(Term::string("__pc_wrong_has_value__"));
    }
    None
}

fn violating_numeric_bound(prop: &PropertyShape) -> Option<Term> {
    if prop.min_inclusive.is_some() || prop.min_exclusive.is_some() {
        return Some(Term::typed("-999999999", format!("{XSD_NS}integer")));
    }
    if prop.max_inclusive.is_some() || prop.max_exclusive.is_some() {
        return Some(Term::typed("999999999", format!("{XSD_NS}integer")));
    }
    None
}

/// Synthesize a term guaranteed to violate at least one value constraint on `prop`.
fn violating_term(prop: &PropertyShape, focus: &str) -> Option<Term> {
    violating_node_or_type(prop, focus)
        .or_else(|| violating_lexical(prop))
        .or_else(|| violating_numeric_bound(prop))
}

fn try_plant_count_violation(
    graph: &mut Graph,
    focus: &str,
    shape: &NodeShape,
) -> Option<ControlStrategy> {
    if let Some(prop) = shape
        .properties
        .iter()
        .find(|p| p.max_count == Some(0) && !p.path.is_empty())
    {
        insert_path_value(
            graph,
            focus,
            &prop.path,
            Term::iri(format!("{focus}/forbidden-edge")),
        );
        return Some(ControlStrategy::MaxCountOverflow);
    }
    if shape
        .properties
        .iter()
        .any(|p| p.min_count.is_some_and(|n| n >= 1))
    {
        return Some(ControlStrategy::MinCountOmission);
    }
    let prop = shape
        .properties
        .iter()
        .find(|p| p.max_count.is_some() && !p.path.is_empty())?;
    let limit = prop.max_count.unwrap_or(0);
    for i in 0..=limit {
        insert_path_value(
            graph,
            focus,
            &prop.path,
            Term::iri(format!("{focus}/overflow/{i}")),
        );
    }
    Some(ControlStrategy::MaxCountOverflow)
}

fn try_plant_value_or_closed_violation(
    graph: &mut Graph,
    focus: &str,
    shape: &NodeShape,
) -> Option<ControlStrategy> {
    for prop in &shape.properties {
        if prop.path.is_empty() {
            continue;
        }
        if let Some(bad) = violating_term(prop, focus) {
            insert_path_value(graph, focus, &prop.path, bad);
            return Some(ControlStrategy::ValueConstraintViolation);
        }
    }
    if shape.closed {
        graph.insert(
            focus.to_owned(),
            "urn:pv:pc:undeclared_property",
            Term::string("forbidden"),
        );
        return Some(ControlStrategy::ClosedExtraProperty);
    }
    None
}

/// Synthesize an isolated in-memory violating graph (positive control) for `shape`.
///
/// Explicitly handles `maxCount: 0` shapes by planting a violating edge instead of a bare node,
/// and never mutates any corpus graph.
#[must_use]
pub fn synthesize_positive_control(shape: &NodeShape) -> (Graph, ControlStrategy) {
    let mut graph = Graph::new();
    let focus = focus_iri("pc", &shape.id);
    insert_target_trigger(&mut graph, &focus, shape);

    if let Some(strategy) = try_plant_count_violation(&mut graph, &focus, shape) {
        return (graph, strategy);
    }
    if let Some(strategy) = try_plant_value_or_closed_violation(&mut graph, &focus, shape) {
        return (graph, strategy);
    }
    (graph, ControlStrategy::FallbackBareNode)
}

fn populate_conforming_property(graph: &mut Graph, focus: &str, prop: &PropertyShape) {
    if prop.path.is_empty() || prop.max_count == Some(0) {
        return;
    }
    let count = prop
        .min_count
        .filter(|&n| n > 0)
        .unwrap_or(usize::from(prop.has_value.is_some()));
    for i in 0..count {
        let val = conforming_term(prop, focus, i);
        if let (Some(class_iri), Some(val_iri)) = (&prop.class, val.as_iri()) {
            graph.insert(val_iri.to_owned(), RDF_TYPE, Term::iri(class_iri.clone()));
        }
        insert_path_value(graph, focus, &prop.path, val);
    }
    if count > 0 {
        if let Some(eq_pred) = &prop.equals {
            let val = conforming_term(prop, focus, 0);
            let _ = first_path_pred(eq_pred);
            graph.insert(focus.to_owned(), eq_pred.clone(), val);
        }
    }
}

/// Synthesize an isolated in-memory conforming graph (negative control) for `shape`.
#[must_use]
pub fn synthesize_negative_control(shape: &NodeShape) -> Graph {
    let mut graph = Graph::new();
    let focus = focus_iri("nc", &shape.id);
    insert_target_trigger(&mut graph, &focus, shape);
    for prop in &shape.properties {
        populate_conforming_property(&mut graph, &focus, prop);
    }
    graph
}

/// Run constraint-synthesized isolated positive & negative controls for every shape in `shapes`.
#[must_use]
pub fn run_shape_controls(shapes: &[NodeShape]) -> Vec<ShapeControlResult> {
    shapes
        .iter()
        .map(|shape| {
            let (pos_graph, strategy) = synthesize_positive_control(shape);
            let pos_report = shapes::validate(&pos_graph, std::slice::from_ref(shape));
            let pos_fired = !pos_report.conforms();

            let neg_graph = synthesize_negative_control(shape);
            let neg_report = shapes::validate(&neg_graph, std::slice::from_ref(shape));
            let neg_conformed = neg_report.conforms();

            let detail = format!(
                "strategy={strategy:?}, pos_violations={}, neg_violations={}",
                pos_report.violations(),
                neg_report.violations()
            );
            ShapeControlResult {
                shape_id: shape.id.clone(),
                positive_control_fired: pos_fired,
                negative_control_conformed: neg_conformed,
                strategy,
                detail,
            }
        })
        .collect()
}

/// Verify an isolated `sh:sparql` companion positive/negative fixture against `shapes_idx`.
pub fn verify_sparql_control_fixture(
    shapes_idx: &TripleIndex,
    fixture: &SparqlControlFixture,
) -> Result<ShapeControlResult, String> {
    let pos_idx = TripleIndex::from_graph(&fixture.positive_graph);
    let pos_report = validate_shacl_full(&pos_idx, shapes_idx).map_err(|e| e.to_string())?;
    let neg_idx = TripleIndex::from_graph(&fixture.negative_graph);
    let neg_report = validate_shacl_full(&neg_idx, shapes_idx).map_err(|e| e.to_string())?;

    let pos_fired = !pos_report.conforms();
    let neg_conformed = neg_report.conforms();
    Ok(ShapeControlResult {
        shape_id: fixture.shape_iri.clone(),
        positive_control_fired: pos_fired,
        negative_control_conformed: neg_conformed,
        strategy: ControlStrategy::SparqlCompanionFixture,
        detail: format!(
            "pos_results={}, neg_results={}",
            pos_report.results.len(),
            neg_report.results.len()
        ),
    })
}

/// Detect any armed shape whose focus-node count shrank below `baseline`.
#[must_use]
pub fn detect_focus_shrink(
    baseline: &BTreeMap<String, usize>,
    current: &BTreeMap<String, usize>,
    arming: &ArmedShapes,
) -> Vec<FocusShrinkAlert> {
    let mut alerts = Vec::new();
    for (shape_id, &base_n) in baseline {
        if !arming.is_armed(shape_id) {
            continue;
        }
        let cur_n = current.get(shape_id).copied().unwrap_or(0);
        if cur_n < base_n {
            alerts.push(FocusShrinkAlert {
                shape_id: shape_id.clone(),
                baseline_focus: base_n,
                current_focus: cur_n,
            });
        }
    }
    alerts
}
