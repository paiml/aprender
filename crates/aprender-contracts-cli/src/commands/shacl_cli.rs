//! Shared RDF/SHACL CLI helpers for `pv shape-validate`, `shape-explain`, `shape-check`, and `shape-stats`.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fmt;
use std::path::Path;

use provable_contracts::ontology::index::TripleIndex;
use provable_contracts::ontology::path::PropertyPath;
use provable_contracts::ontology::rdf::{BlankAllocator, Term, XSD_STRING};
use provable_contracts::ontology::shacl_af::ast::{
    AfDocument, AfError, AuthorityPolicy, CustomTarget,
};
use provable_contracts::ontology::shacl_af::eval::{
    resolve_all_focus_nodes, AfEvalBudget, AfEvalEnv, EffectiveIndex,
};
use provable_contracts::ontology::shacl_af::parse::parse_af_document;
use provable_contracts::ontology::shacl_af::stratify::{stratify_af_program, StratifiedAfProgram};
use provable_contracts::ontology::shacl_known::SH_NS;
use provable_contracts::ontology::shacl_parse_rdf::{
    parse_rdf_shapes, RdfShapeGraph, RdfShapeParseError,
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
    let parsed = parse_rdf_shapes(&idx).map_err(|e| match e {
        RdfShapeParseError::Unsupported(_) => RdfCliError::Refused(e.to_string()),
        RdfShapeParseError::Malformed(_)
        | RdfShapeParseError::Path(_)
        | RdfShapeParseError::List(_) => RdfCliError::Malformed(e.to_string()),
    })?;
    Ok((idx, parsed))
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

/// Map a SHACL-AF error into the fail-closed CLI exit lattice (`3` Refused, `2` Malformed).
#[must_use]
pub fn map_af_err(err: AfError) -> RdfCliError {
    if err.exit_code() == 3 {
        RdfCliError::Refused(err.to_string())
    } else {
        RdfCliError::Malformed(err.to_string())
    }
}

/// Compiled static SHACL-SPARQL + SHACL-AF artifacts verified upfront.
pub struct CompiledStaticShacl {
    pub doc: AfDocument,
    pub program: StratifiedAfProgram,
    pub queries: Vec<ExtractedSparqlQuery>,
    pub parsed_queries: Vec<ParsedQuery>,
}

/// Run static SPARQL DX-3 checks and SHACL-AF parsing/stratification without short-circuiting,
/// guaranteeing `Refused(3)` strictly dominates `Malformed(2)` across every CLI command.
pub fn compile_static_sparql_and_af(
    shapes_idx: &TripleIndex,
    shape_graph: &RdfShapeGraph,
) -> Result<CompiledStaticShacl, RdfCliError> {
    let sparql_res = extract_sparql_queries(shapes_idx, shape_graph).and_then(|queries| {
        let parsed = check_all_sparql_queries(&queries)?;
        Ok((queries, parsed))
    });
    let af_res = parse_af_document(shapes_idx)
        .and_then(|doc| {
            let program = stratify_af_program(&doc, shape_graph, &AuthorityPolicy::default())?;
            Ok((doc, program))
        })
        .map_err(map_af_err);

    let mut worst_code: i32 = 0;
    let mut messages = Vec::new();
    let sparql_ok = match sparql_res {
        Ok(pair) => Some(pair),
        Err(err) => {
            worst_code = worst_code.max(err.exit_code());
            messages.push(err.to_string());
            None
        }
    };
    let af_ok = match af_res {
        Ok(pair) => Some(pair),
        Err(err) => {
            worst_code = worst_code.max(err.exit_code());
            messages.push(err.to_string());
            None
        }
    };
    if worst_code == 3 {
        return Err(RdfCliError::Refused(messages.join("; ")));
    }
    if worst_code == 2 {
        return Err(RdfCliError::Malformed(messages.join("; ")));
    }
    let ((queries, parsed_queries), (doc, program)) = match (sparql_ok, af_ok) {
        (Some(s), Some(a)) => (s, a),
        _ => {
            return Err(RdfCliError::Malformed(
                "internal static SHACL check inconsistency".into(),
            ));
        }
    };
    Ok(CompiledStaticShacl {
        doc,
        program,
        queries,
        parsed_queries,
    })
}

/// Count total focus nodes across all active shapes (standard targets + Pillar 1 custom `sh:target`).
pub fn count_all_focus_nodes(
    data_idx: &TripleIndex,
    shapes_idx: &TripleIndex,
    shape_graph: &RdfShapeGraph,
    doc: &AfDocument,
) -> Result<usize, RdfCliError> {
    let eff = EffectiveIndex::new(data_idx);
    let env = AfEvalEnv {
        eff: &eff,
        shapes_idx,
        shapes: shape_graph,
        doc,
    };
    let mut budget = AfEvalBudget::default();
    let mut focus_nodes_n = 0usize;
    for s in shape_graph.shapes.values().filter(|s| !s.deactivated) {
        let has_custom_target = doc.targets.iter().any(|ct| match ct {
            CustomTarget::NodeExprTarget { owning_shape, .. }
            | CustomTarget::SparqlTarget { owning_shape, .. }
            | CustomTarget::SparqlTargetType { owning_shape, .. } => owning_shape == &s.id,
        });
        if !s.targets.is_empty() || has_custom_target {
            focus_nodes_n += resolve_all_focus_nodes(&env, &s.id, &mut budget)
                .map_err(map_af_err)?
                .len();
        }
    }
    Ok(focus_nodes_n)
}
