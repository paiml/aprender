//! PVSHACL-001 B5 — Bridge from RDF shapes (`shacl_parse_rdf`) to Core evaluator (`shacl_core_eval`).

use std::collections::{BTreeMap, BTreeSet};

use crate::ontology::index::TripleIndex;
use crate::ontology::path::PathError;
use crate::ontology::rdf::Term;
use crate::ontology::shacl_core_eval::{
    validate_core, CoreConstraint as EvalConstraint, CoreEvalError, CoreNodeKind, CoreShape,
};
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_parse_rdf::{
    first_af_predicate, parse_rdf_shapes, CoreConstraint as RdfConstraint, NodeKind, RdfShape,
    RdfShapeGraph, RdfShapeParseError,
};
use crate::ontology::shacl_report::ValidationReport;

fn map_node_kind(nk: NodeKind) -> CoreNodeKind {
    match nk {
        NodeKind::Iri => CoreNodeKind::Iri,
        NodeKind::Literal => CoreNodeKind::Literal,
        NodeKind::BlankNode => CoreNodeKind::BlankNode,
        NodeKind::BlankNodeOrIri => CoreNodeKind::BlankNodeOrIri,
        NodeKind::BlankNodeOrLiteral => CoreNodeKind::BlankNodeOrLiteral,
        NodeKind::IriOrLiteral => CoreNodeKind::IriOrLiteral,
    }
}

fn to_usize(n: u64) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}

fn prop_qvs_shapes<'a>(graph: &'a RdfShapeGraph, pid: &'a Term) -> Vec<(&'a Term, &'a Term)> {
    let Some(ps) = graph.shapes.get(pid) else {
        return Vec::new();
    };
    ps.constraints
        .iter()
        .filter_map(|c| match c {
            RdfConstraint::QualifiedValueShape { shape, .. } => Some((pid, shape)),
            _ => None,
        })
        .collect()
}

fn record_parent_siblings<'a>(
    all_qvs: &[(&'a Term, &'a Term)],
    out: &mut BTreeMap<&'a Term, BTreeSet<Term>>,
) {
    for (pid, qshape) in all_qvs {
        let entry = out.entry(*pid).or_default();
        let others = all_qvs
            .iter()
            .filter(|(_, oq)| oq != qshape)
            .map(|(_, oq)| (*oq).clone());
        entry.extend(others);
    }
}

/// Collect sibling `sh:qualifiedValueShape` targets for each property shape ID (W3C SHACL §4.7.3).
fn collect_qvs_siblings(graph: &RdfShapeGraph) -> BTreeMap<&Term, Vec<Term>> {
    let mut siblings_by_prop: BTreeMap<&Term, BTreeSet<Term>> = BTreeMap::new();
    for parent in graph.shapes.values() {
        let all_qvs: Vec<(&Term, &Term)> = parent
            .constraints
            .iter()
            .filter_map(|c| match c {
                RdfConstraint::Property(pid) => Some(pid),
                _ => None,
            })
            .flat_map(|pid| prop_qvs_shapes(graph, pid))
            .collect();
        if all_qvs.len() >= 2 {
            record_parent_siblings(&all_qvs, &mut siblings_by_prop);
        }
    }
    siblings_by_prop
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}

fn convert_value_constraint(c: &RdfConstraint) -> Option<EvalConstraint> {
    Some(match c {
        RdfConstraint::Class(t) => EvalConstraint::Class(t.clone()),
        RdfConstraint::Datatype(d) => EvalConstraint::Datatype(d.clone()),
        RdfConstraint::NodeKind(nk) => EvalConstraint::NodeKind(map_node_kind(*nk)),
        RdfConstraint::MinCount(n) => EvalConstraint::MinCount(to_usize(*n)),
        RdfConstraint::MaxCount(n) => EvalConstraint::MaxCount(to_usize(*n)),
        RdfConstraint::MinExclusive(t) => EvalConstraint::MinExclusive(t.clone()),
        RdfConstraint::MinInclusive(t) => EvalConstraint::MinInclusive(t.clone()),
        RdfConstraint::MaxExclusive(t) => EvalConstraint::MaxExclusive(t.clone()),
        RdfConstraint::MaxInclusive(t) => EvalConstraint::MaxInclusive(t.clone()),
        RdfConstraint::MinLength(n) => EvalConstraint::MinLength(to_usize(*n)),
        RdfConstraint::MaxLength(n) => EvalConstraint::MaxLength(to_usize(*n)),
        RdfConstraint::Pattern { pattern, flags } => EvalConstraint::Pattern {
            pattern: pattern.clone(),
            flags: flags.clone(),
        },
        RdfConstraint::LanguageIn(ls) => EvalConstraint::LanguageIn(ls.clone()),
        RdfConstraint::UniqueLang(b) => EvalConstraint::UniqueLang(*b),
        _ => return None,
    })
}

fn convert_constraint(c: &RdfConstraint, siblings: &[Term]) -> EvalConstraint {
    if let Some(v) = convert_value_constraint(c) {
        return v;
    }
    match c {
        RdfConstraint::Equals(p) => EvalConstraint::Equals(p.clone()),
        RdfConstraint::Disjoint(p) => EvalConstraint::Disjoint(p.clone()),
        RdfConstraint::LessThan(p) => EvalConstraint::LessThan(p.clone()),
        RdfConstraint::LessThanOrEquals(p) => EvalConstraint::LessThanOrEquals(p.clone()),
        RdfConstraint::Not(s) => EvalConstraint::Not(s.clone()),
        RdfConstraint::And(ss) => EvalConstraint::And(ss.clone()),
        RdfConstraint::Or(ss) => EvalConstraint::Or(ss.clone()),
        RdfConstraint::Xone(ss) => EvalConstraint::Xone(ss.clone()),
        RdfConstraint::Node(s) => EvalConstraint::Node(s.clone()),
        RdfConstraint::Property(s) => EvalConstraint::Property(s.clone()),
        RdfConstraint::QualifiedValueShape {
            shape,
            min,
            max,
            disjoint,
        } => EvalConstraint::QualifiedValueShape {
            shape: shape.clone(),
            min_count: min.map(to_usize),
            max_count: max.map(to_usize),
            disjoint: *disjoint,
            siblings: if *disjoint {
                siblings.iter().filter(|s| *s != shape).cloned().collect()
            } else {
                Vec::new()
            },
        },
        RdfConstraint::Closed { ignored } => EvalConstraint::Closed {
            ignored_properties: ignored.clone(),
        },
        RdfConstraint::HasValue(t) => EvalConstraint::HasValue(t.clone()),
        RdfConstraint::In(vs) => EvalConstraint::In(vs.clone()),
        _ => unreachable!("handled by convert_value_constraint"),
    }
}

fn convert_shape(
    shape: &RdfShape,
    shapes_index: &TripleIndex,
    sh_path: &Term,
    siblings: &[Term],
) -> CoreShape {
    let path_term = shapes_index
        .objects_of(&shape.id, sh_path)
        .first()
        .copied()
        .cloned();
    CoreShape {
        id: shape.id.clone(),
        targets: shape.targets.clone(),
        path: shape.path.clone(),
        path_term,
        deactivated: shape.deactivated,
        severity: shape.severity,
        message: shape.messages.first().cloned(),
        constraints: shape
            .constraints
            .iter()
            .map(|c| convert_constraint(c, siblings))
            .collect(),
    }
}

/// Convert an extracted [`RdfShapeGraph`] into [`CoreShape`]s ready for [`validate_core`].
#[must_use]
pub fn rdf_shapes_to_core(graph: &RdfShapeGraph, shapes_index: &TripleIndex) -> Vec<CoreShape> {
    let sh_path = Term::iri(format!("{SH_NS}path"));
    let siblings_map = collect_qvs_siblings(graph);
    graph
        .shapes
        .values()
        .map(|s| {
            let sibs = siblings_map.get(&s.id).map_or(&[][..], Vec::as_slice);
            convert_shape(s, shapes_index, &sh_path, sibs)
        })
        .collect()
}

fn map_parse_err(err: RdfShapeParseError) -> CoreEvalError {
    match err {
        RdfShapeParseError::Path(p) => CoreEvalError::Path(p),
        RdfShapeParseError::List(l) => CoreEvalError::Path(PathError::List(l)),
        RdfShapeParseError::Malformed(m) => CoreEvalError::Malformed(m),
        RdfShapeParseError::Unsupported(m) => CoreEvalError::Unsupported(m),
    }
}

/// Parse all W3C SHACL 1.0 Core shapes from `shapes` and validate `data` against them.
///
/// # Errors
/// Returns [`CoreEvalError`] if the shapes graph is malformed or evaluation hits a cycle/regex/path error.
pub fn validate_rdf_shapes(
    data: &TripleIndex,
    shapes: &TripleIndex,
) -> Result<ValidationReport, CoreEvalError> {
    if let Some((subj, pred)) = first_af_predicate(shapes) {
        return Err(CoreEvalError::Unsupported(format!(
            "SHACL-AF predicate `{pred}` on {subj} requires full SHACL evaluator"
        )));
    }
    let parsed = parse_rdf_shapes(shapes).map_err(map_parse_err)?;
    let core_shapes = rdf_shapes_to_core(&parsed, shapes);
    validate_core(data, &core_shapes)
}

#[cfg(test)]
#[path = "shacl_bridge_tests.rs"]
mod tests;
