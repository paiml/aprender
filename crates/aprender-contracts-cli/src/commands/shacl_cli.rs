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
use provable_contracts::ontology::sparql::prebind::{resolve_sh_prefixes, PrebindError};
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

/// Returns `true` when `path` has a `.ttl` or `.nt` extension.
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

/// Read a `.ttl` or `.nt` file into a deterministic [`TripleIndex`].
pub fn load_rdf_index(
    path: &Path,
    blanks: &mut BlankAllocator,
) -> Result<TripleIndex, RdfCliError> {
    let (graph, _) = rdf_file::read(path, Texts::Any, blanks).map_err(RdfCliError::Malformed)?;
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

fn collect_child_qvs(
    graph: &RdfShapeGraph,
    cid: &Term,
    self_qvs: &Term,
    sibs: &mut BTreeSet<Term>,
) {
    let Some(child) = graph.shapes.get(cid) else {
        return;
    };
    for c in &child.constraints {
        if let ParseConstraint::QualifiedValueShape { shape, .. } = c {
            if shape != self_qvs {
                sibs.insert(shape.clone());
            }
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
        for cid in children.into_iter().filter(|cid| *cid != prop_id) {
            collect_child_qvs(graph, cid, self_qvs, &mut sibs);
        }
    }
    sibs.into_iter().collect()
}

fn map_value_constraint(c: &ParseConstraint) -> Option<EvalConstraint> {
    Some(match c {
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
        _ => return None,
    })
}

fn map_constraint(graph: &RdfShapeGraph, shape_id: &Term, c: &ParseConstraint) -> EvalConstraint {
    if let Some(mapped) = map_value_constraint(c) {
        return mapped;
    }
    match c {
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
        } => EvalConstraint::QualifiedValueShape {
            shape: shape.clone(),
            min_count: min.map(u64_to_usize),
            max_count: max.map(u64_to_usize),
            disjoint: *disjoint,
            siblings: if *disjoint {
                qvs_siblings(graph, shape_id, shape)
            } else {
                Vec::new()
            },
        },
        ParseConstraint::Closed { ignored } => EvalConstraint::Closed {
            ignored_properties: ignored.clone(),
        },
        ParseConstraint::HasValue(t) => EvalConstraint::HasValue(t.clone()),
        ParseConstraint::In(v) => EvalConstraint::In(v.clone()),
        _ => unreachable!("handled by map_value_constraint"),
    }
}

/// Convert a parsed [`RdfShapeGraph`] into [`CoreShape`] records for [`validate_core`].
#[must_use]
pub fn to_core_shapes(graph: &RdfShapeGraph) -> Vec<CoreShape> {
    graph
        .shapes
        .values()
        .map(|s| CoreShape {
            id: s.id.clone(),
            targets: s.targets.clone(),
            path: s.path.clone(),
            path_term: None,
            deactivated: s.deactivated,
            severity: s.severity,
            message: s.messages.first().cloned(),
            constraints: s
                .constraints
                .iter()
                .map(|c| map_constraint(graph, &s.id, c))
                .collect(),
        })
        .collect()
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

fn extract_validator_query(
    shapes_idx: &TripleIndex,
    owner: &Term,
    validator: &Term,
    prebound: &BTreeSet<String>,
) -> Result<Option<ExtractedSparqlQuery>, RdfCliError> {
    let sh_select = Term::iri(format!("{SH_NS}select"));
    let sh_ask = Term::iri(format!("{SH_NS}ask"));
    let sh_prefixes = Term::iri(format!("{SH_NS}prefixes"));
    let Some(qt) = shapes_idx
        .objects_of(validator, &sh_select)
        .into_iter()
        .chain(shapes_idx.objects_of(validator, &sh_ask))
        .next()
    else {
        return Ok(None);
    };
    let Some((src, XSD_STRING)) = qt.as_literal() else {
        return Err(RdfCliError::Malformed(format!(
            "validator {validator} query must be xsd:string"
        )));
    };
    let pnodes: Vec<Term> = shapes_idx
        .objects_of(validator, &sh_prefixes)
        .into_iter()
        .cloned()
        .collect();
    let prefixes = resolve_sh_prefixes(shapes_idx, &pnodes).map_err(map_prebind_err)?;
    Ok(Some(ExtractedSparqlQuery {
        owner: owner.clone(),
        source_id: validator.clone(),
        src: src.to_owned(),
        prefixes,
        path: None,
        prebound: prebound.clone(),
    }))
}

/// Extract all `sh:sparql` and custom-component validator queries from an RDF shapes graph.
pub fn extract_sparql_queries(
    shapes_idx: &TripleIndex,
    graph: &RdfShapeGraph,
) -> Result<Vec<ExtractedSparqlQuery>, RdfCliError> {
    let mut out = Vec::new();
    extract_shape_sparql(shapes_idx, graph, &mut out)?;
    for comp in graph.components.values() {
        let mut prebound = BTreeSet::from(["this".to_owned(), "value".to_owned()]);
        for p in &comp.parameters {
            prebound.insert(param_var_name(&p.path));
        }
        let validators = comp
            .validators
            .iter()
            .chain(&comp.node_validators)
            .chain(&comp.property_validators);
        for v in validators {
            if let Some(q) = extract_validator_query(shapes_idx, &comp.id, v, &prebound)? {
                out.push(q);
            }
        }
    }
    Ok(out)
}
