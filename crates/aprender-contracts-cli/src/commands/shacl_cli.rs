//! Shared RDF/SHACL CLI helpers for `pv shape-validate`, `shape-explain`, `shape-check`, and `shape-stats`.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fmt;
use std::path::Path;

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::path::PropertyPath;
use provable_contracts::ontology::rdf::{BlankAllocator, Term, XSD_STRING};
use provable_contracts::ontology::shacl_core_eval::{
    CoreConstraint as EvalConstraint, CoreNodeKind, CoreShape,
};
use provable_contracts::ontology::shacl_known::SH_NS;
use provable_contracts::ontology::shacl_parse_rdf::{
    parse_rdf_shapes, CoreConstraint as ParseConstraint, NodeKind, RdfShapeGraph,
};
use provable_contracts::ontology::sparql::check::check_sparql_source;
use provable_contracts::ontology::sparql::parse::ParsedQuery;
use provable_contracts::ontology::sparql::prebind::{
    resolve_sh_prefixes, substitute_path, PrebindError,
};
use provable_contracts::ontology::turtle_parse::Texts;

use super::rdf_file;

/// Fail-closed CLI error carrying exit code `2` (Malformed) or `3` (Refused).
#[derive(Debug, Clone)]
pub enum RdfCliError {
    Malformed(String),
    Refused(String),
}

impl RdfCliError {
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::Malformed(_) => 2,
            Self::Refused(_) => 3,
        }
    }
}

impl fmt::Display for RdfCliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(m) | Self::Refused(m) => f.write_str(m),
        }
    }
}

/// Returns `true` when `path` has a `.ttl` or `.nt` extension (case-insensitive).
#[must_use]
pub fn is_rdf_path(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(OsStr::to_str)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("ttl" | "nt")
    )
}

/// Read a `.ttl` or `.nt` file (case-insensitive extension) into a deterministic [`TripleIndex`].
pub fn load_rdf_index(
    path: &Path,
    blanks: &mut BlankAllocator,
) -> Result<TripleIndex, RdfCliError> {
    let (graph, _) =
        rdf_file::read_any_case(path, Texts::Any, blanks).map_err(RdfCliError::Malformed)?;
    Ok(TripleIndex::from_graph(&graph))
}

/// Read and parse a `.ttl` or `.nt` SHACL shapes graph into `(TripleIndex, RdfShapeGraph)`.
pub fn load_rdf_shapes(
    path: &Path,
    blanks: &mut BlankAllocator,
) -> Result<(TripleIndex, RdfShapeGraph), RdfCliError> {
    let idx = load_rdf_index(path, blanks)?;
    let parsed = parse_rdf_shapes(&idx).map_err(|e| RdfCliError::Malformed(e.to_string()))?;
    Ok((idx, parsed))
}

const fn map_node_kind(nk: NodeKind) -> CoreNodeKind {
    match nk {
        NodeKind::BlankNode => CoreNodeKind::BlankNode,
        NodeKind::Iri => CoreNodeKind::Iri,
        NodeKind::Literal => CoreNodeKind::Literal,
        NodeKind::BlankNodeOrIri => CoreNodeKind::BlankNodeOrIri,
        NodeKind::BlankNodeOrLiteral => CoreNodeKind::BlankNodeOrLiteral,
        NodeKind::IriOrLiteral => CoreNodeKind::IriOrLiteral,
    }
}

fn u64_to_usize(n: u64) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}

fn collect_child_qvs(graph: &RdfShapeGraph, cid: &Term, sibs: &mut BTreeSet<Term>) {
    let Some(child) = graph.shapes.get(cid) else {
        return;
    };
    for c in &child.constraints {
        if let ParseConstraint::QualifiedValueShape { shape, .. } = c {
            sibs.insert(shape.clone());
        }
    }
}

fn qvs_siblings(graph: &RdfShapeGraph, prop_id: &Term, self_qvs: &Term) -> Vec<Term> {
    let mut sibs = BTreeSet::new();
    for parent in graph.shapes.values() {
        let children: Vec<&Term> = parent
            .constraints
            .iter()
            .filter_map(|c| match c {
                ParseConstraint::Property(cid) => Some(cid),
                _ => None,
            })
            .collect();
        if !children.contains(&prop_id) {
            continue;
        }
        for cid in children {
            collect_child_qvs(graph, cid, &mut sibs);
        }
    }
    sibs.remove(self_qvs);
    sibs.into_iter().collect()
}

fn qvs_constraint(
    graph: &RdfShapeGraph,
    shape_id: &Term,
    shape: &Term,
    min: Option<u64>,
    max: Option<u64>,
    disjoint: bool,
) -> EvalConstraint {
    EvalConstraint::QualifiedValueShape {
        shape: shape.clone(),
        min_count: min.map(u64_to_usize),
        max_count: max.map(u64_to_usize),
        disjoint,
        siblings: if disjoint {
            qvs_siblings(graph, shape_id, shape)
        } else {
            Vec::new()
        },
    }
}

fn map_constraint(graph: &RdfShapeGraph, shape_id: &Term, c: &ParseConstraint) -> EvalConstraint {
    match c {
        ParseConstraint::Class(t) => EvalConstraint::Class(t.clone()),
        ParseConstraint::Datatype(d) => EvalConstraint::Datatype(d.clone()),
        ParseConstraint::NodeKind(nk) => EvalConstraint::NodeKind(map_node_kind(*nk)),
        ParseConstraint::MinCount(n) => EvalConstraint::MinCount(u64_to_usize(*n)),
        ParseConstraint::MaxCount(n) => EvalConstraint::MaxCount(u64_to_usize(*n)),
        ParseConstraint::MinExclusive(t) => EvalConstraint::MinExclusive(t.clone()),
        ParseConstraint::MinInclusive(t) => EvalConstraint::MinInclusive(t.clone()),
        ParseConstraint::MaxExclusive(t) => EvalConstraint::MaxExclusive(t.clone()),
        ParseConstraint::MaxInclusive(t) => EvalConstraint::MaxInclusive(t.clone()),
        ParseConstraint::MinLength(n) => EvalConstraint::MinLength(u64_to_usize(*n)),
        ParseConstraint::MaxLength(n) => EvalConstraint::MaxLength(u64_to_usize(*n)),
        ParseConstraint::Pattern { pattern, flags } => EvalConstraint::Pattern {
            pattern: pattern.clone(),
            flags: flags.clone(),
        },
        ParseConstraint::LanguageIn(ls) => EvalConstraint::LanguageIn(ls.clone()),
        ParseConstraint::UniqueLang(b) => EvalConstraint::UniqueLang(*b),
        ParseConstraint::Equals(p) => EvalConstraint::Equals(p.clone()),
        ParseConstraint::Disjoint(p) => EvalConstraint::Disjoint(p.clone()),
        ParseConstraint::LessThan(p) => EvalConstraint::LessThan(p.clone()),
        ParseConstraint::LessThanOrEquals(p) => EvalConstraint::LessThanOrEquals(p.clone()),
        ParseConstraint::Not(t) => EvalConstraint::Not(t.clone()),
        ParseConstraint::And(v) => EvalConstraint::And(v.clone()),
        ParseConstraint::Or(v) => EvalConstraint::Or(v.clone()),
        ParseConstraint::Xone(v) => EvalConstraint::Xone(v.clone()),
        ParseConstraint::Node(t) => EvalConstraint::Node(t.clone()),
        ParseConstraint::Property(t) => EvalConstraint::Property(t.clone()),
        ParseConstraint::QualifiedValueShape {
            shape,
            min,
            max,
            disjoint,
        } => qvs_constraint(graph, shape_id, shape, *min, *max, *disjoint),
        ParseConstraint::Closed { ignored } => EvalConstraint::Closed {
            ignored_properties: ignored.clone(),
        },
        ParseConstraint::HasValue(t) => EvalConstraint::HasValue(t.clone()),
        ParseConstraint::In(v) => EvalConstraint::In(v.clone()),
    }
}

/// Convert a parsed [`RdfShapeGraph`] into [`CoreShape`] records for [`validate_core`],
/// preserving `sh:path` RDF terms for `sh:resultPath`.
#[must_use]
pub fn to_core_shapes(shapes_idx: &TripleIndex, graph: &RdfShapeGraph) -> Vec<CoreShape> {
    let sh_path = Term::iri(format!("{SH_NS}path"));
    graph
        .shapes
        .values()
        .map(|s| {
            let path_term = shapes_idx
                .objects_of(&s.id, &sh_path)
                .first()
                .copied()
                .cloned();
            CoreShape {
                id: s.id.clone(),
                targets: s.targets.clone(),
                path: s.path.clone(),
                path_term,
                deactivated: s.deactivated,
                severity: s.severity,
                message: s.messages.first().cloned(),
                constraints: s
                    .constraints
                    .iter()
                    .map(|c| map_constraint(graph, &s.id, c))
                    .collect(),
            }
        })
        .collect()
}

/// Returns `true` if the shapes graph has any active `sh:sparql` constraint or custom `sh:ConstraintComponent`.
#[must_use]
pub fn has_active_sparql_or_components(graph: &RdfShapeGraph) -> bool {
    !graph.components.is_empty()
        || graph
            .shapes
            .values()
            .filter(|s| !s.deactivated)
            .any(|s| s.sparql.iter().any(|sp| !sp.deactivated))
}

/// Extracted `sh:sparql` or custom-component validator query with resolved prefixes and pre-bound variables.
#[derive(Debug, Clone)]
pub struct ExtractedSparqlQuery {
    pub owner: Term,
    pub source_id: Term,
    pub src: String,
    pub prefixes: BTreeMap<String, String>,
    pub path: Option<PropertyPath>,
    pub prebound: BTreeSet<String>,
}

fn param_var_name(iri: &str) -> String {
    iri.rsplit_once(['#', '/'])
        .map_or_else(|| iri.to_owned(), |(_, local)| local.to_owned())
}

fn map_prebind_err(e: PrebindError) -> RdfCliError {
    match e {
        PrebindError::Safety(f) if f.exit_code == 3 => RdfCliError::Refused(f.to_string()),
        other => RdfCliError::Malformed(other.to_string()),
    }
}

fn extract_shape_sparql(
    shapes_idx: &TripleIndex,
    graph: &RdfShapeGraph,
    out: &mut Vec<ExtractedSparqlQuery>,
) -> Result<(), RdfCliError> {
    for shape in graph.shapes.values().filter(|s| !s.deactivated) {
        for sp in shape.sparql.iter().filter(|sp| !sp.deactivated) {
            let prefixes =
                resolve_sh_prefixes(shapes_idx, &sp.prefixes).map_err(map_prebind_err)?;
            out.push(ExtractedSparqlQuery {
                owner: shape.id.clone(),
                source_id: sp.id.clone(),
                src: sp.select.clone(),
                prefixes,
                path: shape.path.clone(),
                prebound: BTreeSet::from(["this".to_owned()]),
            });
        }
    }
    Ok(())
}

fn push_validator_queries(
    shapes_idx: &TripleIndex,
    owner: &Term,
    validator: &Term,
    pred: &Term,
    prebound: &BTreeSet<String>,
    out: &mut Vec<ExtractedSparqlQuery>,
) -> Result<(), RdfCliError> {
    let sh_prefixes = Term::iri(format!("{SH_NS}prefixes"));
    let pnodes: Vec<Term> = shapes_idx
        .objects_of(validator, &sh_prefixes)
        .into_iter()
        .cloned()
        .collect();
    let queries = shapes_idx.objects_of(validator, pred);
    if queries.is_empty() {
        return Ok(());
    }
    let prefixes = resolve_sh_prefixes(shapes_idx, &pnodes).map_err(map_prebind_err)?;
    for qt in queries {
        let Some((src, XSD_STRING)) = qt.as_literal() else {
            return Err(RdfCliError::Malformed(format!(
                "validator {validator} query must be xsd:string"
            )));
        };
        out.push(ExtractedSparqlQuery {
            owner: owner.clone(),
            source_id: validator.clone(),
            src: src.to_owned(),
            prefixes: prefixes.clone(),
            path: None,
            prebound: prebound.clone(),
        });
    }
    Ok(())
}

/// Extract all `sh:sparql` and custom-component validator queries from an RDF shapes graph.
///
/// Per W3C SHACL §6.2.3:
/// - `sh:select` validators pre-bind `$this` and component parameters (`$value` is an output variable).
/// - `sh:ask` validators pre-bind `$this`, `$value`, and component parameters.
pub fn extract_sparql_queries(
    shapes_idx: &TripleIndex,
    graph: &RdfShapeGraph,
) -> Result<Vec<ExtractedSparqlQuery>, RdfCliError> {
    let mut out = Vec::new();
    extract_shape_sparql(shapes_idx, graph, &mut out)?;
    let sh_select = Term::iri(format!("{SH_NS}select"));
    let sh_ask = Term::iri(format!("{SH_NS}ask"));
    for comp in graph.components.values() {
        let mut select_prebound = BTreeSet::from(["this".to_owned()]);
        for p in &comp.parameters {
            select_prebound.insert(param_var_name(&p.path));
        }
        let mut ask_prebound = select_prebound.clone();
        ask_prebound.insert("value".to_owned());
        let validators = comp
            .validators
            .iter()
            .chain(&comp.node_validators)
            .chain(&comp.property_validators);
        for v in validators {
            push_validator_queries(
                shapes_idx,
                &comp.id,
                v,
                &sh_select,
                &select_prebound,
                &mut out,
            )?;
            push_validator_queries(shapes_idx, &comp.id, v, &sh_ask, &ask_prebound, &mut out)?;
        }
    }
    Ok(out)
}

/// Check ALL extracted SPARQL queries without short-circuiting so `Refused(3)` always
/// dominates `Malformed(2)` in the fail-closed exit lattice.
pub fn check_all_sparql_queries(
    queries: &[ExtractedSparqlQuery],
) -> Result<Vec<ParsedQuery>, RdfCliError> {
    let mut worst_code: u8 = 0;
    let mut messages = Vec::new();
    let mut parsed = Vec::with_capacity(queries.len());
    for q in queries {
        let buf = q.path.as_ref().map(|p| substitute_path(&q.src, p));
        let src = buf.as_deref().unwrap_or(&q.src);
        match check_sparql_source(src, &q.prefixes, &q.prebound) {
            Ok(pq) => parsed.push(pq),
            Err(failure) => {
                worst_code = worst_code.max(failure.exit_code);
                messages.push(format!("{} ({}): {failure}", q.owner, q.source_id));
            }
        }
    }
    if worst_code == 3 {
        return Err(RdfCliError::Refused(messages.join("; ")));
    }
    if worst_code == 2 {
        return Err(RdfCliError::Malformed(messages.join("; ")));
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use provable_contracts::ontology::shacl_parse_rdf::parse_rdf_shapes;
    use provable_contracts::ontology::turtle_parse::{self, Source};

    #[test]
    fn qvs_siblings_handles_same_property_and_shared_qvs() {
        let ttl = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:Parent a sh:NodeShape ;
    sh:property ex:PropA, ex:PropB .

ex:PropA a sh:PropertyShape ;
    sh:path ex:rel ;
    sh:qualifiedValueShape ex:S1, ex:S2 ;
    sh:qualifiedMinCount 1 ;
    sh:qualifiedValueShapesDisjoint true .

ex:PropB a sh:PropertyShape ;
    sh:path ex:rel ;
    sh:qualifiedValueShape ex:S1, ex:S3 ;
    sh:qualifiedMinCount 1 ;
    sh:qualifiedValueShapesDisjoint true .

ex:S1 a sh:NodeShape .
ex:S2 a sh:NodeShape .
ex:S3 a sh:NodeShape .
"#;
        let mut blanks = BlankAllocator::new();
        let g = turtle_parse::read(
            ttl,
            "test.ttl",
            Source::Turtle(None),
            Texts::Any,
            &mut blanks,
        )
        .expect("valid turtle");
        let idx = TripleIndex::from_graph(&g);
        let parsed = parse_rdf_shapes(&idx).expect("parse shapes");

        let prop_a = Term::iri("http://example.org/PropA");
        let s1 = Term::iri("http://example.org/S1");
        let s2 = Term::iri("http://example.org/S2");
        let s3 = Term::iri("http://example.org/S3");

        // Same-property sibling (S2) AND other-property sibling (S3) included; self_qvs (S1) excluded even though PropB also references S1.
        assert_eq!(qvs_siblings(&parsed, &prop_a, &s1), vec![s2, s3]);
    }
}
