//! PVSHACL-002 Phase 2 — Unified multi-file native `contracts/shapes/*.ttl` merger,
//! per-file blank-node scoping, typed cross-file IRI collision checks, post-merge DX-3 +
//! Meta-SHACL (`shacl-shacl`) validation, and RDFC-1.0 canonicalization.
//!
//! Native Turtle (`contracts/shapes/*.ttl`, excluding `meta-shacl.ttl`) is the sole canonical
//! authoring source for SHACL-SPARQL and SHACL-AF, merged deterministically with legacy YAML
//! `shape:` blocks compiled via [`crate::ontology::shapes::to_turtle`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use regex::RegexBuilder;
use sha2::{Digest, Sha256};

use crate::ontology::index::TripleIndex;
use crate::ontology::path::PropertyPath;
use crate::ontology::rdf::{
    escape_literal, BlankAllocator, Graph, Term, Triple, ONT_BASE, RDF_TYPE, XSD_STRING,
};
use crate::ontology::shacl_af::ast::AuthorityPolicy;
use crate::ontology::shacl_af::compile_af_program;
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_meta::validate_meta_shacl;
use crate::ontology::shacl_parse_rdf::{
    parse_rdf_shapes, CoreConstraint, RdfShapeGraph, RdfShapeParseError,
};
use crate::ontology::shacl_report::Severity;
use crate::ontology::shapes::{to_turtle, NodeShape};
use crate::ontology::sparql::check::check_sparql_source;
use crate::ontology::sparql::prebind::{resolve_sh_prefixes, substitute_path, PrebindError};
use crate::ontology::turtle_parse::{read as parse_turtle, Source, Texts};

/// Maximum size of a single native `.ttl` shape file (16 MiB).
pub const MAX_SHAPE_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum compiled regex size / DFA size for `sh:pattern` static checks (256 KiB).
const REGEX_SIZE_LIMIT: usize = 256 * 1024;
/// Reserved Meta-SHACL filename excluded from corpus shape discovery.
pub const META_SHACL_FILENAME: &str = "meta-shacl.ttl";

const RDF_NS: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
const RDFS_NS: &str = "http://www.w3.org/2000/01/rdf-schema#";
const OWL_NS: &str = "http://www.w3.org/2002/07/owl#";
const XSD_NS: &str = "http://www.w3.org/2001/XMLSchema#";

/// Explicit SHACL entity `rdf:type` local names subject to cross-file IRI collision checks.
const TYPED_SHACL_ENTITY_LOCALS: &[&str] = &[
    "NodeShape",
    "PropertyShape",
    "ConstraintComponent",
    "Function",
    "SPARQLFunction",
    "SPARQLTarget",
    "SPARQLTargetType",
    "TripleRule",
    "SPARQLRule",
    "SPARQLConstraint",
    "Parameter",
];

/// SHACL predicate local names that implicitly declare a subject as a SHACL entity.
const IMPLICIT_ENTITY_PRED_LOCALS: &[&str] = &[
    "targetClass",
    "targetNode",
    "targetSubjectsOf",
    "targetObjectsOf",
    "property",
    "path",
    "sparql",
    "parameter",
    "validator",
    "nodeValidator",
    "propertyValidator",
    "select",
    "ask",
];

/// Fail-closed error returned by the unified SHACL shapes merger and DX-3/Meta-SHACL checker.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ShapeMergeError {
    #[error("{path}: {detail}")]
    Io { path: String, detail: String },
    #[error("{origin}: {detail}")]
    Parse { origin: String, detail: String },
    #[error("{0}")]
    Malformed(String),
    #[error("refused unsafe shape path `{path}`: {reason}")]
    UnsafePath { path: String, reason: String },
    #[error("cross-file SHACL IRI collision on <{iri}> ({kind}): declared in both `{first_source}` and `{second_source}`")]
    IriCollision {
        iri: String,
        kind: String,
        first_source: String,
        second_source: String,
    },
    #[error("{0}")]
    Refused(String),
}

impl ShapeMergeError {
    /// Fail-closed exit code in the PVSHACL lattice (`2` Malformed, `3` Refused).
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::Io { .. } | Self::Parse { .. } | Self::Malformed(_) => 2,
            Self::UnsafePath { .. } | Self::IriCollision { .. } | Self::Refused(_) => 3,
        }
    }
}

/// Summary returned by [`check_shapes_graph_dx3_and_meta`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeCheckSummary {
    pub shapes_n: usize,
    pub components_n: usize,
    pub sparql_queries_n: usize,
    pub af_rules_n: usize,
    pub af_strata_n: usize,
}

/// Result of merging arbitrary in-memory Turtle sources via [`merge_turtle_sources`].
#[derive(Debug, Clone)]
pub struct MergedShapeGraph {
    pub graph: Graph,
    pub index: TripleIndex,
    pub parsed: RdfShapeGraph,
    pub canonical_turtle: String,
    pub check: ShapeCheckSummary,
}

/// Result of merging YAML-compiled shapes and native `contracts/shapes/*.ttl` files.
#[derive(Debug, Clone)]
pub struct UnifiedShapes {
    pub native_files: Vec<PathBuf>,
    pub merged_graph: Graph,
    pub merged_index: TripleIndex,
    pub parsed_rdf_shapes: RdfShapeGraph,
    pub merged_turtle: String,
    pub native_graph: Graph,
    pub native_index: TripleIndex,
    pub native_node_shape_iris: Vec<String>,
    pub total_shapes_n: usize,
    pub check: ShapeCheckSummary,
}

fn inspect_native_shape_entry(
    entry: &std::fs::DirEntry,
) -> Result<Option<(String, PathBuf)>, ShapeMergeError> {
    let path = entry.path();
    let Some(name_str) = entry.file_name().to_str().map(str::to_owned) else {
        return Ok(None);
    };
    if name_str.eq_ignore_ascii_case(META_SHACL_FILENAME) {
        return Ok(None);
    }
    let is_ttl = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ttl"));
    if !is_ttl {
        return Ok(None);
    }
    let fmeta = std::fs::symlink_metadata(&path).map_err(|e| ShapeMergeError::Io {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    if fmeta.file_type().is_symlink() || !fmeta.file_type().is_file() {
        return Err(ShapeMergeError::UnsafePath {
            path: path.display().to_string(),
            reason: "native shape file must be a regular file, not a symlink".into(),
        });
    }
    if fmeta.len() > MAX_SHAPE_FILE_BYTES {
        return Err(ShapeMergeError::UnsafePath {
            path: path.display().to_string(),
            reason: format!(
                "file size {} exceeds limit of {MAX_SHAPE_FILE_BYTES} bytes",
                fmeta.len()
            ),
        });
    }
    Ok(Some((name_str, path)))
}

/// Discover native `*.ttl` shape files under `<contract_dir>/shapes/` in lexicographic order.
///
/// Excludes `meta-shacl.ttl` (the Meta-SHACL schema itself) and non-`.ttl` files.
/// Refuses symlinks, non-regular files, and files exceeding [`MAX_SHAPE_FILE_BYTES`] (exit 3).
///
/// # Errors
/// Returns [`ShapeMergeError::UnsafePath`] (exit 3) or [`ShapeMergeError::Io`] (exit 2).
pub fn discover_native_shape_files(contract_dir: &Path) -> Result<Vec<PathBuf>, ShapeMergeError> {
    let shapes_dir = contract_dir.join("shapes");
    let meta = match std::fs::symlink_metadata(&shapes_dir) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(ShapeMergeError::Io {
                path: shapes_dir.display().to_string(),
                detail: e.to_string(),
            });
        }
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(ShapeMergeError::UnsafePath {
            path: shapes_dir.display().to_string(),
            reason: "shapes directory must be a real directory, not a symlink".into(),
        });
    }
    let entries = std::fs::read_dir(&shapes_dir).map_err(|e| ShapeMergeError::Io {
        path: shapes_dir.display().to_string(),
        detail: e.to_string(),
    })?;
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for entry_res in entries {
        let entry = entry_res.map_err(|e| ShapeMergeError::Io {
            path: shapes_dir.display().to_string(),
            detail: e.to_string(),
        })?;
        if let Some(pair) = inspect_native_shape_entry(&entry)? {
            files.push(pair);
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files.into_iter().map(|(_, p)| p).collect())
}

fn infer_implicit_shacl_kind(preds: &BTreeSet<&str>) -> &'static str {
    if preds.contains("parameter")
        || preds.contains("validator")
        || preds.contains("nodeValidator")
        || preds.contains("propertyValidator")
    {
        "sh:ConstraintComponent"
    } else if preds.contains("path") {
        "sh:PropertyShape"
    } else if preds.contains("select") || preds.contains("ask") {
        "sh:SPARQLConstraint"
    } else {
        "sh:NodeShape"
    }
}

fn record_triple_entity_hint<'a>(
    t: &'a Triple,
    kinds: &mut BTreeMap<String, BTreeSet<String>>,
    implicit_preds: &mut BTreeMap<String, BTreeSet<&'a str>>,
) {
    let Term::Iri(subj) = &t.subject else {
        return;
    };
    if t.predicate == RDF_TYPE {
        if let Some(local) = t.object.as_iri().and_then(|o| o.strip_prefix(SH_NS)) {
            if TYPED_SHACL_ENTITY_LOCALS.contains(&local) {
                kinds
                    .entry(subj.clone())
                    .or_default()
                    .insert(format!("sh:{local}"));
            }
        }
        return;
    }
    if let Some(local) = t.predicate.strip_prefix(SH_NS) {
        if IMPLICIT_ENTITY_PRED_LOCALS.contains(&local) {
            implicit_preds
                .entry(subj.clone())
                .or_default()
                .insert(local);
        }
    }
}

fn classify_subject_kinds(graph: &Graph) -> BTreeMap<String, BTreeSet<String>> {
    let mut kinds: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut implicit_preds: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
    for t in graph.iter() {
        record_triple_entity_hint(t, &mut kinds, &mut implicit_preds);
    }
    for (subj, preds) in implicit_preds {
        let entry = kinds.entry(subj).or_default();
        if entry.is_empty() {
            entry.insert(infer_implicit_shacl_kind(&preds).to_owned());
        }
    }
    kinds
}

/// Register typed SHACL entity IRIs from one source and refuse any cross-file collision.
fn register_source_entities(
    registry: &mut BTreeMap<String, (BTreeSet<String>, String)>,
    source_label: &str,
    subject_kinds: BTreeMap<String, BTreeSet<String>>,
) -> Result<(), ShapeMergeError> {
    for (iri, kinds) in subject_kinds {
        if let Some((prev_kinds, prev_source)) = registry.get(&iri) {
            if prev_source != source_label {
                let mut combined: Vec<String> = prev_kinds.union(&kinds).cloned().collect();
                combined.sort();
                return Err(ShapeMergeError::IriCollision {
                    iri,
                    kind: combined.join(", "),
                    first_source: prev_source.clone(),
                    second_source: source_label.to_owned(),
                });
            }
        } else {
            registry.insert(iri, (kinds, source_label.to_owned()));
        }
    }
    Ok(())
}

struct ExtractedQuery {
    owner: Term,
    source_id: Term,
    src: String,
    prefixes: BTreeMap<String, String>,
    path: Option<PropertyPath>,
    prebound: BTreeSet<String>,
}

fn param_var_name(iri: &str) -> String {
    iri.rsplit_once(['#', '/'])
        .map_or_else(|| iri.to_owned(), |(_, local)| local.to_owned())
}

fn map_prebind_err(e: PrebindError) -> ShapeMergeError {
    match e {
        PrebindError::Safety(f) if f.exit_code == 3 => ShapeMergeError::Refused(f.to_string()),
        other => ShapeMergeError::Malformed(other.to_string()),
    }
}

fn validate_regex_pattern(pattern: &str, flags: Option<&str>) -> Result<(), ShapeMergeError> {
    let mut builder = RegexBuilder::new(pattern);
    builder
        .size_limit(REGEX_SIZE_LIMIT)
        .dfa_size_limit(REGEX_SIZE_LIMIT);
    if let Some(fl) = flags {
        for ch in fl.chars() {
            match ch {
                'i' => {
                    builder.case_insensitive(true);
                }
                'm' => {
                    builder.multi_line(true);
                }
                's' => {
                    builder.dot_matches_new_line(true);
                }
                'x' => {
                    builder.ignore_whitespace(true);
                }
                other => {
                    return Err(ShapeMergeError::Malformed(format!(
                        "unsupported sh:flags character `{other}`"
                    )));
                }
            }
        }
    }
    builder
        .build()
        .map(|_| ())
        .map_err(|e| ShapeMergeError::Malformed(format!("invalid sh:pattern `{pattern}`: {e}")))
}

fn push_validator_queries(
    shapes_idx: &TripleIndex,
    owner: &Term,
    validator: &Term,
    pred: &Term,
    prebound: &BTreeSet<String>,
    out: &mut Vec<ExtractedQuery>,
) -> Result<(), ShapeMergeError> {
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
            return Err(ShapeMergeError::Malformed(format!(
                "validator {validator} query must be xsd:string"
            )));
        };
        out.push(ExtractedQuery {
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

fn extract_all_sparql_queries(
    shapes_idx: &TripleIndex,
    shape_graph: &RdfShapeGraph,
) -> Result<Vec<ExtractedQuery>, ShapeMergeError> {
    let mut out = Vec::new();
    for shape in shape_graph.shapes.values().filter(|s| !s.deactivated) {
        for sp in shape.sparql.iter().filter(|sp| !sp.deactivated) {
            let prefixes =
                resolve_sh_prefixes(shapes_idx, &sp.prefixes).map_err(map_prebind_err)?;
            out.push(ExtractedQuery {
                owner: shape.id.clone(),
                source_id: sp.id.clone(),
                src: sp.select.clone(),
                prefixes,
                path: shape.path.clone(),
                prebound: BTreeSet::from(["this".to_owned()]),
            });
        }
    }
    let sh_select = Term::iri(format!("{SH_NS}select"));
    let sh_ask = Term::iri(format!("{SH_NS}ask"));
    for comp in shape_graph.components.values() {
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

fn first_pattern_regex_error(shape_graph: &RdfShapeGraph) -> Option<ShapeMergeError> {
    for shape in shape_graph.shapes.values() {
        for c in &shape.constraints {
            if let CoreConstraint::Pattern { pattern, flags } = c {
                if let Err(e) = validate_regex_pattern(pattern, flags.as_deref()) {
                    return Some(e);
                }
            }
        }
    }
    None
}

fn check_meta_shacl_conformance(shapes_idx: &TripleIndex) -> Result<(), ShapeMergeError> {
    let meta_report = validate_meta_shacl(shapes_idx).map_err(|e| {
        if e.exit_code() == 3 {
            ShapeMergeError::Refused(format!("meta-shacl: {e}"))
        } else {
            ShapeMergeError::Malformed(format!("meta-shacl: {e}"))
        }
    })?;
    let meta_violations: Vec<String> = meta_report
        .results
        .iter()
        .filter(|r| r.severity == Severity::Violation)
        .map(|r| {
            let msg = r.message.as_deref().unwrap_or("meta-shacl violation");
            format!("{} ({msg})", r.focus_node)
        })
        .collect();
    if !meta_violations.is_empty() {
        return Err(ShapeMergeError::Malformed(format!(
            "meta-shacl violation(s): {}",
            meta_violations.join("; ")
        )));
    }
    Ok(())
}

/// Run complete post-merge DX-3 static safety checks and Meta-SHACL (`shacl-shacl`) validation
/// over a parsed SHACL shapes graph.
///
/// Guarantees `Refused(3)` always dominates `Malformed(2)` in the fail-closed exit lattice.
///
/// # Errors
/// Returns [`ShapeMergeError::Refused`] (exit 3) or [`ShapeMergeError::Malformed`] (exit 2).
pub fn check_shapes_graph_dx3_and_meta(
    shapes_idx: &TripleIndex,
    shape_graph: &RdfShapeGraph,
) -> Result<ShapeCheckSummary, ShapeMergeError> {
    let regex_err = first_pattern_regex_error(shape_graph);
    let mut worst_code: u8 = 0;
    let mut messages = Vec::new();
    let sparql_queries_n = match extract_all_sparql_queries(shapes_idx, shape_graph) {
        Ok(queries) => {
            for q in &queries {
                let buf = q.path.as_ref().map(|p| substitute_path(&q.src, p));
                let src = buf.as_deref().unwrap_or(&q.src);
                if let Err(failure) = check_sparql_source(src, &q.prefixes, &q.prebound) {
                    worst_code = worst_code.max(failure.exit_code);
                    messages.push(format!("{} ({}): {failure}", q.owner, q.source_id));
                }
            }
            queries.len()
        }
        Err(err) => {
            let code = if err.exit_code() == 3 { 3 } else { 2 };
            worst_code = worst_code.max(code);
            messages.push(err.to_string());
            0
        }
    };
    let (af_rules_n, af_strata_n) =
        match compile_af_program(shapes_idx, shape_graph, &AuthorityPolicy::default()) {
            Ok(prog) => (prog.rules.len(), prog.strata_count),
            Err(af_err) => {
                let code = if af_err.exit_code() == 3 { 3 } else { 2 };
                worst_code = worst_code.max(code);
                messages.push(format!("shacl-af: {af_err}"));
                (0, 0)
            }
        };
    if worst_code == 3 {
        return Err(ShapeMergeError::Refused(messages.join("; ")));
    }
    if worst_code == 2 {
        return Err(ShapeMergeError::Malformed(messages.join("; ")));
    }
    if let Some(err) = regex_err {
        return Err(err);
    }
    check_meta_shacl_conformance(shapes_idx)?;

    Ok(ShapeCheckSummary {
        shapes_n: shape_graph.shapes.len(),
        components_n: shape_graph.components.len(),
        sparql_queries_n,
        af_rules_n,
        af_strata_n,
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn format_ground_sig(t: &Term) -> String {
    match t {
        Term::Iri(iri) => format!("<{iri}>"),
        Term::Blank(_) => "_:B".to_owned(),
        Term::Literal {
            value,
            datatype,
            lang,
        } => match lang {
            Some(l) => format!("\"{}\"@{l}", escape_literal(value)),
            None => format!("\"{}\"^^<{datatype}>", escape_literal(value)),
        },
    }
}

type EdgeList<'a> = BTreeMap<u32, Vec<(&'a str, &'a Term)>>;

fn blank_signature(
    b: u32,
    outgoing: &EdgeList<'_>,
    incoming: &EdgeList<'_>,
    colors: Option<&BTreeMap<u32, String>>,
) -> String {
    let mut sigs = Vec::new();
    if let Some(cur) = colors {
        if let Some(c) = cur.get(&b) {
            sigs.push(format!("SELF|{c}"));
        }
    }
    let term_sig = |t: &Term| -> String {
        match (colors, t.as_blank()) {
            (Some(cur), Some(id)) => cur
                .get(&id)
                .map_or_else(|| "_:B".to_owned(), |c| format!("C:{c}")),
            _ => format_ground_sig(t),
        }
    };
    if let Some(edges) = outgoing.get(&b) {
        for (p, o) in edges {
            sigs.push(format!("O|{p}|{}", term_sig(o)));
        }
    }
    if let Some(edges) = incoming.get(&b) {
        for (p, s) in edges {
            sigs.push(format!("I|{p}|{}", term_sig(s)));
        }
    }
    sigs.sort();
    sha256_hex(sigs.join("\n").as_bytes())
}

fn canonical_bfs_discovery(
    triples: &[&Triple],
    colors: &BTreeMap<u32, String>,
) -> BTreeMap<u32, usize> {
    let mut outgoing_by_term: BTreeMap<&Term, Vec<(&str, &Term)>> = BTreeMap::new();
    let mut ground_roots: BTreeSet<&Term> = BTreeSet::new();
    for t in triples {
        outgoing_by_term
            .entry(&t.subject)
            .or_default()
            .push((t.predicate.as_str(), &t.object));
        if matches!(t.subject, Term::Iri(_)) {
            ground_roots.insert(&t.subject);
        }
    }

    let mut discovery: BTreeMap<u32, usize> = BTreeMap::new();
    let mut seen: BTreeSet<&Term> = BTreeSet::new();
    let mut queue: VecDeque<&Term> = VecDeque::new();
    let mut counter = 0usize;

    for root in ground_roots {
        if seen.insert(root) {
            queue.push_back(root);
        }
        while let Some(cur) = queue.pop_front() {
            if let Some(bid) = cur.as_blank() {
                discovery.entry(bid).or_insert_with(|| {
                    let idx = counter;
                    counter += 1;
                    idx
                });
            }
            if let Some(edges) = outgoing_by_term.get(cur) {
                let mut next: Vec<(&str, String, &Term)> = edges
                    .iter()
                    .map(|(p, o)| {
                        let key = o.as_blank().map_or_else(
                            || format_ground_sig(o),
                            |oid| {
                                colors
                                    .get(&oid)
                                    .map_or_else(|| "_:B".to_owned(), |c| format!("C:{c}"))
                            },
                        );
                        (*p, key, *o)
                    })
                    .collect();
                next.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
                for (_, _, obj) in next {
                    if seen.insert(obj) {
                        queue.push_back(obj);
                    }
                }
            }
        }
    }
    discovery
}

/// Canonicalize all blank nodes in `graph` via deterministic RDFC-1.0 / 1-WL color refinement
/// with ground-anchored BFS tie-breaking, remapping blank nodes to `Term::Blank(0..N)`.
///
/// The resulting [`Graph`] is alpha-invariant under blank-node renaming and triple permutation.
#[must_use]
pub fn canonicalize_graph_rdfc10(graph: &Graph) -> Graph {
    let triples: Vec<&Triple> = graph.iter().collect();
    let mut blanks: BTreeSet<u32> = BTreeSet::new();
    let mut outgoing: EdgeList<'_> = BTreeMap::new();
    let mut incoming: EdgeList<'_> = BTreeMap::new();

    for t in &triples {
        if let Some(sid) = t.subject.as_blank() {
            blanks.insert(sid);
            outgoing
                .entry(sid)
                .or_default()
                .push((t.predicate.as_str(), &t.object));
        }
        if let Some(oid) = t.object.as_blank() {
            blanks.insert(oid);
            incoming
                .entry(oid)
                .or_default()
                .push((t.predicate.as_str(), &t.subject));
        }
    }
    if blanks.is_empty() {
        return graph.clone();
    }

    let mut colors: BTreeMap<u32, String> = blanks
        .iter()
        .map(|&b| (b, blank_signature(b, &outgoing, &incoming, None)))
        .collect();
    let max_iters = blanks.len().saturating_add(1).min(1024);
    for _ in 0..max_iters {
        let next_colors: BTreeMap<u32, String> = blanks
            .iter()
            .map(|&b| (b, blank_signature(b, &outgoing, &incoming, Some(&colors))))
            .collect();
        let prev_n = colors.values().collect::<BTreeSet<_>>().len();
        let next_n = next_colors.values().collect::<BTreeSet<_>>().len();
        colors = next_colors;
        if prev_n == next_n {
            break;
        }
    }

    let discovery = canonical_bfs_discovery(&triples, &colors);
    let mut ordered: Vec<(String, usize, u32)> = blanks
        .iter()
        .map(|&b| {
            (
                colors.get(&b).cloned().unwrap_or_default(),
                discovery.get(&b).copied().unwrap_or(usize::MAX),
                b,
            )
        })
        .collect();
    ordered.sort();

    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    for (idx, (_, _, old_id)) in ordered.into_iter().enumerate() {
        if let Ok(new_id) = u32::try_from(idx) {
            remap.insert(old_id, new_id);
        }
    }

    let map_term = |t: &Term| -> Term {
        match t {
            Term::Blank(id) => Term::Blank(remap.get(id).copied().unwrap_or(*id)),
            other => other.clone(),
        }
    };

    let mut out = Graph::new();
    for t in &triples {
        out.insert_term(
            map_term(&t.subject),
            t.predicate.clone(),
            map_term(&t.object),
        );
    }
    out
}

fn format_turtle_term(t: &Term) -> String {
    match t {
        Term::Blank(id) => format!("_:c{id}"),
        Term::Iri(iri) => format_turtle_iri(iri),
        Term::Literal {
            value,
            lang: Some(tag),
            ..
        } => format!("\"{}\"@{tag}", escape_literal(value)),
        Term::Literal {
            value,
            datatype,
            lang: None,
        } => {
            if datatype == XSD_STRING {
                format!("\"{}\"", escape_literal(value))
            } else {
                format!(
                    "\"{}\"^^{}",
                    escape_literal(value),
                    format_turtle_iri(datatype)
                )
            }
        }
    }
}

fn format_turtle_iri(iri: &str) -> String {
    for (prefix, ns) in [
        ("sh", SH_NS),
        ("xsd", XSD_NS),
        ("rdf", RDF_NS),
        ("rdfs", RDFS_NS),
        ("owl", OWL_NS),
    ] {
        if let Some(local) = iri.strip_prefix(ns) {
            if !local.is_empty()
                && local
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            {
                return format!("{prefix}:{local}");
            }
        }
    }
    format!("<{iri}>")
}

/// Canonicalize `graph` via [`canonicalize_graph_rdfc10`] and serialize to deterministic,
/// round-trip-stable W3C Turtle 1.1.
#[must_use]
pub fn serialize_canonical_turtle(graph: &Graph) -> String {
    let canon = canonicalize_graph_rdfc10(graph);
    let mut out = String::new();
    out.push_str("@prefix sh: <http://www.w3.org/ns/shacl#> .\n");
    out.push_str("@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n");
    out.push_str("@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n");
    out.push_str("@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n");
    out.push_str("@prefix owl: <http://www.w3.org/2002/07/owl#> .\n");
    let _ = writeln!(out, "@prefix ont: <{ONT_BASE}> .\n");

    let mut lines: Vec<String> = canon
        .iter()
        .map(|t| {
            let pred = if t.predicate == RDF_TYPE {
                "a".to_owned()
            } else {
                format_turtle_iri(&t.predicate)
            };
            format!(
                "{} {pred} {} .",
                format_turtle_term(&t.subject),
                format_turtle_term(&t.object)
            )
        })
        .collect();
    lines.sort();
    lines.dedup();
    for line in lines {
        out.push_str(&line);
        out.push('\n');
    }
    out
}

fn map_parse_rdf_err(e: RdfShapeParseError) -> ShapeMergeError {
    match e {
        RdfShapeParseError::Unsupported(_) => ShapeMergeError::Refused(e.to_string()),
        RdfShapeParseError::Malformed(_)
        | RdfShapeParseError::Path(_)
        | RdfShapeParseError::List(_) => ShapeMergeError::Malformed(e.to_string()),
    }
}

/// Merge multiple in-memory Turtle sources using a single invocation-wide [`BlankAllocator`],
/// checking typed cross-file IRI collisions, post-merge DX-3 static safety, Meta-SHACL
/// self-validation, and RDFC-1.0 canonicalization.
///
/// # Errors
/// Returns [`ShapeMergeError`] (exit 2 Malformed or exit 3 Refused).
pub fn merge_turtle_sources(sources: &[(&str, &str)]) -> Result<MergedShapeGraph, ShapeMergeError> {
    let mut alloc = BlankAllocator::new();
    let mut merged = Graph::new();
    let mut entity_registry: BTreeMap<String, (BTreeSet<String>, String)> = BTreeMap::new();

    for &(label, text) in sources {
        let g = parse_turtle(text, label, Source::Turtle(None), Texts::Any, &mut alloc).map_err(
            |e| ShapeMergeError::Parse {
                origin: label.to_owned(),
                detail: e.to_string(),
            },
        )?;
        let kinds = classify_subject_kinds(&g);
        register_source_entities(&mut entity_registry, label, kinds)?;
        merged.extend(&g);
    }

    let index = TripleIndex::from_graph(&merged);
    let parsed = parse_rdf_shapes(&index).map_err(map_parse_rdf_err)?;
    let check = check_shapes_graph_dx3_and_meta(&index, &parsed)?;
    let canonical_turtle = serialize_canonical_turtle(&merged);

    Ok(MergedShapeGraph {
        graph: merged,
        index,
        parsed,
        canonical_turtle,
        check,
    })
}

/// Merge legacy YAML-compiled shapes (`yaml_shapes`) with lexicographically discovered native
/// `<contract_dir>/shapes/*.ttl` files (excluding `meta-shacl.ttl`).
///
/// Enforces per-file blank-node scoping, typed cross-file IRI collision checks, post-merge DX-3 +
/// Meta-SHACL validation, and RDFC-1.0 canonicalization. When no native `.ttl` files exist,
/// preserves byte-for-byte compatibility with `shapes::to_turtle` output.
///
/// # Errors
/// Returns [`ShapeMergeError`] (exit 2 Malformed or exit 3 Refused).
pub fn merge_contract_dir_shapes(
    contract_dir: &Path,
    yaml_shapes: &[(NodeShape, String)],
) -> Result<UnifiedShapes, ShapeMergeError> {
    let mut alloc = BlankAllocator::new();
    let mut entity_registry: BTreeMap<String, (BTreeSet<String>, String)> = BTreeMap::new();

    for (shape, rel) in yaml_shapes {
        let iri = format!("{ONT_BASE}shape/{}", shape.id);
        let mut kinds = BTreeSet::new();
        kinds.insert("sh:NodeShape".to_owned());
        let mut single = BTreeMap::new();
        single.insert(iri, kinds);
        register_source_entities(&mut entity_registry, rel, single)?;
    }

    let yaml_only: Vec<NodeShape> = yaml_shapes.iter().map(|(s, _)| s.clone()).collect();
    let yaml_ttl = to_turtle(&yaml_only);
    let mut merged_graph = if yaml_only.is_empty() {
        Graph::new()
    } else {
        parse_turtle(
            &yaml_ttl,
            "yaml-compiled-shapes.ttl",
            Source::Turtle(None),
            Texts::Any,
            &mut alloc,
        )
        .map_err(|e| ShapeMergeError::Parse {
            origin: "yaml-compiled-shapes.ttl".into(),
            detail: e.to_string(),
        })?
    };

    let native_files = discover_native_shape_files(contract_dir)?;
    let mut native_graph = Graph::new();
    let mut native_node_shape_iris: BTreeSet<String> = BTreeSet::new();

    for path in &native_files {
        let label = path
            .strip_prefix(contract_dir)
            .unwrap_or(path)
            .display()
            .to_string();
        let text = std::fs::read_to_string(path).map_err(|e| ShapeMergeError::Io {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
        let g = parse_turtle(&text, &label, Source::Turtle(None), Texts::Any, &mut alloc).map_err(
            |e| ShapeMergeError::Parse {
                origin: label.clone(),
                detail: e.to_string(),
            },
        )?;
        let kinds = classify_subject_kinds(&g);
        for (iri, kset) in &kinds {
            if kset.contains("sh:NodeShape") {
                native_node_shape_iris.insert(iri.clone());
            }
        }
        register_source_entities(&mut entity_registry, &label, kinds)?;
        native_graph.extend(&g);
        merged_graph.extend(&g);
    }

    let merged_index = TripleIndex::from_graph(&merged_graph);
    let parsed_rdf_shapes = parse_rdf_shapes(&merged_index).map_err(map_parse_rdf_err)?;
    let check = check_shapes_graph_dx3_and_meta(&merged_index, &parsed_rdf_shapes)?;

    let merged_turtle = if native_files.is_empty() {
        yaml_ttl
    } else {
        serialize_canonical_turtle(&merged_graph)
    };
    let native_index = TripleIndex::from_graph(&native_graph);
    let native_iris: Vec<String> = native_node_shape_iris.into_iter().collect();
    let total_shapes_n = yaml_shapes.len() + native_iris.len();

    Ok(UnifiedShapes {
        native_files,
        merged_graph,
        merged_index,
        parsed_rdf_shapes,
        merged_turtle,
        native_graph,
        native_index,
        native_node_shape_iris: native_iris,
        total_shapes_n,
        check,
    })
}
