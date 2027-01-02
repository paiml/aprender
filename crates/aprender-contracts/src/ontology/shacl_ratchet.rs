//! PVSHACL-002 Phase 1 — Transitive Shape Ratchet & Shape Scopes.
//!
//! Computes a canonical, blank-node alpha-invariant SHA-256 digest over the entire transitive
//! dependency closure of every armed SHACL shape (all referenced `sh:node`, `sh:property`,
//! `sh:qualifiedValueShape`, `sh:and`/`sh:or`/`sh:xone`/`sh:not`, `sh:sparql`,
//! `sh:ConstraintComponent` + validators + parameters, `sh:target`, `sh:rule`, `sh:condition`,
//! `sh:filterShape`, `sh:expression`, `sh:bodyExpression`, RDF lists, and blank-node paths).
//!
//! Detects unblessed weakening, deactivation, severity lowering, removal, or transitive
//! dependency mutation of armed shapes.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use sha2::{Digest, Sha256};

use crate::ontology::index::{TripleIndex, RDF_FIRST, RDF_REST};
use crate::ontology::rdf::{ont, Term, RDF_TYPE, XSD_BOOLEAN};
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_report::Severity;

/// Execution scope of a SHACL shape (`contracts/ontology.yaml` `shape_scopes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum ShapeScope {
    #[default]
    Pr,
    Release,
    Manual,
}

impl ShapeScope {
    /// Parse a scope string (`pr`, `release`, `manual`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "pr" => Some(Self::Pr),
            "release" => Some(Self::Release),
            "manual" => Some(Self::Manual),
            _ => None,
        }
    }

    /// Canonical string representation of the scope.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pr => "pr",
            Self::Release => "release",
            Self::Manual => "manual",
        }
    }
}

/// Full IRI of the `ont:shapeScope` predicate.
#[must_use]
pub fn ont_shape_scope_iri() -> String {
    ont("shapeScope")
}

/// Predicates whose IRI or blank-node objects are followed transitively when computing
/// a shape's dependency closure.
const TRANSITIVE_SH_LOCALS: &[&str] = &[
    "node",
    "property",
    "qualifiedValueShape",
    "and",
    "or",
    "xone",
    "not",
    "sparql",
    "prefixes",
    "declare",
    "validator",
    "nodeValidator",
    "propertyValidator",
    "parameter",
    "target",
    "rule",
    "condition",
    "filterShape",
    "expression",
    "nodes",
    "bodyExpression",
    "constraintComponent",
    "alternativePath",
    "inversePath",
    "zeroOrMorePath",
    "oneOrMorePath",
    "zeroOrOnePath",
    "minus",
    "union",
    "intersection",
    "distinct",
    "count",
    "min",
    "max",
    "sum",
    "groupConcat",
    "orderBy",
    "exists",
    "if",
    "then",
    "else",
    "resultAnnotation",
    "subject",
    "predicate",
    "object",
];

fn is_transitive_predicate(pred: &str) -> bool {
    if pred == RDF_FIRST || pred == RDF_REST {
        return true;
    }
    pred.strip_prefix(SH_NS)
        .is_some_and(|local| TRANSITIVE_SH_LOCALS.contains(&local))
}

/// Map `sh:Parameter` `sh:path` IRIs to the owning `sh:ConstraintComponent` nodes in `shapes_idx`.
fn component_param_map(shapes_idx: &TripleIndex) -> BTreeMap<String, Vec<Term>> {
    let sh_cc = Term::iri(format!("{SH_NS}ConstraintComponent"));
    let sh_param = Term::iri(format!("{SH_NS}parameter"));
    let sh_path = Term::iri(format!("{SH_NS}path"));
    let rdf_type = Term::iri(RDF_TYPE);
    let mut map: BTreeMap<String, Vec<Term>> = BTreeMap::new();

    for t in shapes_idx.match_pattern(None, Some(&rdf_type), Some(&sh_cc)) {
        let comp = &t.subject;
        for param in shapes_idx.objects_of(comp, &sh_param) {
            for path_term in shapes_idx.objects_of(param, &sh_path) {
                if let Some(path_iri) = path_term.as_iri() {
                    map.entry(path_iri.to_owned())
                        .or_default()
                        .push(comp.clone());
                }
            }
        }
    }
    for comps in map.values_mut() {
        comps.sort();
        comps.dedup();
    }
    map
}

fn enqueue_closure_neighbors(
    predicate: &str,
    object: &Term,
    param_to_components: &BTreeMap<String, Vec<Term>>,
    visited: &mut BTreeSet<Term>,
    queue: &mut VecDeque<Term>,
) {
    let follow_obj = matches!(object, Term::Blank(_))
        || (matches!(object, Term::Iri(_)) && is_transitive_predicate(predicate));
    if follow_obj && visited.insert(object.clone()) {
        queue.push_back(object.clone());
    }
    if let Some(comps) = param_to_components.get(predicate) {
        for comp in comps {
            if visited.insert(comp.clone()) {
                queue.push_back(comp.clone());
            }
        }
    }
}

/// Extract all triples in the transitive dependency closure of `root` (cycle-safe, deterministic).
#[must_use]
pub fn transitive_closure_triples(
    shapes_idx: &TripleIndex,
    root: &Term,
) -> Vec<(Term, String, Term)> {
    let param_to_components = component_param_map(shapes_idx);
    let mut visited: BTreeSet<Term> = BTreeSet::from([root.clone()]);
    let mut queue: VecDeque<Term> = VecDeque::from([root.clone()]);
    let mut triples: BTreeSet<(Term, String, Term)> = BTreeSet::new();

    while let Some(node) = queue.pop_front() {
        for t in shapes_idx.match_pattern(Some(&node), None, None) {
            triples.insert((t.subject.clone(), t.predicate.clone(), t.object.clone()));
            enqueue_closure_neighbors(
                &t.predicate,
                &t.object,
                &param_to_components,
                &mut visited,
                &mut queue,
            );
        }
    }

    triples.into_iter().collect()
}

fn format_ground_term(t: &Term) -> String {
    match t {
        Term::Iri(iri) => format!("<{iri}>"),
        Term::Blank(_) => "_:B".to_owned(),
        Term::Literal {
            value,
            datatype,
            lang,
        } => match lang {
            Some(l) => format!("{value:?}@{l}"),
            None => format!("{value:?}^^<{datatype}>"),
        },
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

type EdgeMap<'a> = BTreeMap<u32, Vec<(&'a str, &'a Term)>>;

fn collect_incident_edges<'a>(
    triples: &'a [(Term, String, Term)],
) -> (BTreeSet<u32>, EdgeMap<'a>, EdgeMap<'a>) {
    let mut blanks: BTreeSet<u32> = BTreeSet::new();
    let mut outgoing: EdgeMap<'a> = BTreeMap::new();
    let mut incoming: EdgeMap<'a> = BTreeMap::new();
    for (s, p, o) in triples {
        if let Some(sid) = s.as_blank() {
            blanks.insert(sid);
            outgoing.entry(sid).or_default().push((p.as_str(), o));
        }
        if let Some(oid) = o.as_blank() {
            blanks.insert(oid);
            incoming.entry(oid).or_default().push((p.as_str(), s));
        }
    }
    (blanks, outgoing, incoming)
}

fn blank_edge_signatures(
    b: u32,
    outgoing: &BTreeMap<u32, Vec<(&str, &Term)>>,
    incoming: &BTreeMap<u32, Vec<(&str, &Term)>>,
    colors: Option<&BTreeMap<u32, String>>,
) -> String {
    let mut sigs: Vec<String> = Vec::new();
    if let Some(cur) = colors {
        sigs.push(format!("SELF|{}", cur[&b]));
    }
    let term_sig = |t: &Term| -> String {
        match (colors, t.as_blank()) {
            (Some(cur), Some(id)) => format!("C:{}", cur[&id]),
            _ => format_ground_term(t),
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

fn refine_blank_colors(
    blanks: &BTreeSet<u32>,
    outgoing: &BTreeMap<u32, Vec<(&str, &Term)>>,
    incoming: &BTreeMap<u32, Vec<(&str, &Term)>>,
) -> BTreeMap<u32, String> {
    let mut colors: BTreeMap<u32, String> = blanks
        .iter()
        .map(|&b| (b, blank_edge_signatures(b, outgoing, incoming, None)))
        .collect();

    let max_iters = blanks.len().saturating_add(1).min(512);
    for _ in 0..max_iters {
        let next_colors: BTreeMap<u32, String> = blanks
            .iter()
            .map(|&b| {
                (
                    b,
                    blank_edge_signatures(b, outgoing, incoming, Some(&colors)),
                )
            })
            .collect();
        let prev_n = colors.values().collect::<BTreeSet<_>>().len();
        let next_n = next_colors.values().collect::<BTreeSet<_>>().len();
        colors = next_colors;
        if prev_n == next_n {
            break;
        }
    }
    colors
}

fn blank_discovery_order(
    root: &Term,
    triples: &[(Term, String, Term)],
    colors: &BTreeMap<u32, String>,
) -> BTreeMap<u32, usize> {
    let mut discovery: BTreeMap<u32, usize> = BTreeMap::new();
    let mut seen_nodes: BTreeSet<Term> = BTreeSet::from([root.clone()]);
    let mut work: VecDeque<Term> = VecDeque::from([root.clone()]);
    let mut counter = 0usize;
    while let Some(cur) = work.pop_front() {
        if let Some(bid) = cur.as_blank() {
            discovery.entry(bid).or_insert_with(|| {
                let d = counter;
                counter += 1;
                d
            });
        }
        let mut next_edges: Vec<(String, String, Term)> = triples
            .iter()
            .filter(|(s, _, _)| s == &cur)
            .map(|(_, p, o)| {
                let o_key = o.as_blank().map_or_else(
                    || format_ground_term(o),
                    |oid| format!("C:{}", colors[&oid]),
                );
                (p.clone(), o_key, o.clone())
            })
            .collect();
        next_edges.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
        for (_, _, o) in next_edges {
            if seen_nodes.insert(o.clone()) {
                work.push_back(o);
            }
        }
    }
    discovery
}

/// Assign canonical, alpha-invariant blank-node labels (`_:c0`, `_:c1`, ...) via deterministic
/// 1-WL color refinement over the closure graph, breaking symmetric ties by canonical BFS order.
fn canonical_blank_labels(root: &Term, triples: &[(Term, String, Term)]) -> BTreeMap<u32, String> {
    let (blanks, outgoing, incoming) = collect_incident_edges(triples);
    if blanks.is_empty() {
        return BTreeMap::new();
    }
    let colors = refine_blank_colors(&blanks, &outgoing, &incoming);
    let discovery = blank_discovery_order(root, triples, &colors);

    let mut ordered: Vec<(String, usize, u32)> = blanks
        .iter()
        .map(|&b| {
            (
                colors[&b].clone(),
                discovery.get(&b).copied().unwrap_or(usize::MAX),
                b,
            )
        })
        .collect();
    ordered.sort();

    ordered
        .into_iter()
        .enumerate()
        .map(|(idx, (_, _, b))| (b, format!("_:c{idx}")))
        .collect()
}

fn format_canonical_term(t: &Term, labels: &BTreeMap<u32, String>) -> String {
    match t {
        Term::Iri(iri) => format!("<{iri}>"),
        Term::Blank(id) => labels
            .get(id)
            .cloned()
            .unwrap_or_else(|| format!("_:b{id}")),
        Term::Literal {
            value,
            datatype,
            lang,
        } => match lang {
            Some(l) => format!("{value:?}@{l}"),
            None => format!("{value:?}^^<{datatype}>"),
        },
    }
}

/// Compute the canonical, blank-node alpha-invariant SHA-256 digest of `root`'s transitive closure.
#[must_use]
pub fn transitive_shape_digest(shapes_idx: &TripleIndex, root: &Term) -> String {
    let triples = transitive_closure_triples(shapes_idx, root);
    let labels = canonical_blank_labels(root, &triples);
    let mut lines: Vec<String> = triples
        .iter()
        .map(|(s, p, o)| {
            format!(
                "{} <{p}> {} .",
                format_canonical_term(s, &labels),
                format_canonical_term(o, &labels)
            )
        })
        .collect();
    lines.sort();
    lines.dedup();
    sha256_hex(lines.join("\n").as_bytes())
}

/// Compute transitive closure SHA-256 digests for all named `shape_iris`, keyed by IRI string.
#[must_use]
pub fn compute_shape_digests(
    shapes_idx: &TripleIndex,
    shape_iris: &[Term],
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for shape in shape_iris {
        let key = shape
            .as_iri()
            .map_or_else(|| shape.to_string(), str::to_owned);
        out.insert(key, transitive_shape_digest(shapes_idx, shape));
    }
    out
}

/// Detected drift or weakening on an armed SHACL shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RatchetDrift {
    ShapeRemoved {
        shape: String,
    },
    Deactivated {
        shape: String,
    },
    SeverityLowered {
        shape: String,
        old: Severity,
        new: Severity,
    },
    ClosureChanged {
        shape: String,
        old_sha: String,
        new_sha: String,
    },
}

fn shape_is_deactivated(idx: &TripleIndex, shape: &Term) -> bool {
    let pred = Term::iri(format!("{SH_NS}deactivated"));
    idx.objects_of(shape, &pred)
        .into_iter()
        .any(|t| matches!(t.as_literal(), Some(("true", XSD_BOOLEAN))))
}

fn shape_severity(idx: &TripleIndex, shape: &Term) -> Severity {
    let pred = Term::iri(format!("{SH_NS}severity"));
    idx.objects_of(shape, &pred)
        .into_iter()
        .filter_map(|t| t.as_iri().and_then(Severity::from_iri))
        .next()
        .unwrap_or(Severity::Violation)
}

fn severity_rank(s: Severity) -> u8 {
    match s {
        Severity::Info => 0,
        Severity::Warning => 1,
        Severity::Violation => 2,
    }
}

fn shape_exists(idx: &TripleIndex, shape: &Term) -> bool {
    !idx.match_pattern(Some(shape), None, None).is_empty()
}

/// Compare armed shapes between `old_idx` and `new_idx`, reporting removals, deactivations,
/// severity lowerings, and unblessed transitive closure digest changes.
#[must_use]
pub fn compare_armed_closures(
    old_idx: &TripleIndex,
    new_idx: &TripleIndex,
    armed_iris: &[Term],
    blessed: &BTreeSet<String>,
) -> Vec<RatchetDrift> {
    let mut drifts = Vec::new();
    for shape in armed_iris {
        let name = shape
            .as_iri()
            .map_or_else(|| shape.to_string(), str::to_owned);
        if !shape_exists(new_idx, shape) {
            drifts.push(RatchetDrift::ShapeRemoved { shape: name });
            continue;
        }
        if !shape_is_deactivated(old_idx, shape) && shape_is_deactivated(new_idx, shape) {
            drifts.push(RatchetDrift::Deactivated {
                shape: name.clone(),
            });
        }
        let old_sev = shape_severity(old_idx, shape);
        let new_sev = shape_severity(new_idx, shape);
        if severity_rank(new_sev) < severity_rank(old_sev) {
            drifts.push(RatchetDrift::SeverityLowered {
                shape: name.clone(),
                old: old_sev,
                new: new_sev,
            });
        }
        if blessed.contains(&name) {
            continue;
        }
        let old_sha = transitive_shape_digest(old_idx, shape);
        let new_sha = transitive_shape_digest(new_idx, shape);
        if old_sha != new_sha {
            drifts.push(RatchetDrift::ClosureChanged {
                shape: name,
                old_sha,
                new_sha,
            });
        }
    }
    drifts
}

/// Verify armed shapes against a committed baseline map of `(shape_iri -> transitive_sha256)`.
#[must_use]
pub fn verify_digest_baseline(
    baseline: &BTreeMap<String, String>,
    current_idx: &TripleIndex,
    armed_iris: &[Term],
    blessed: &BTreeSet<String>,
) -> Vec<RatchetDrift> {
    let mut drifts = Vec::new();
    for shape in armed_iris {
        let name = shape
            .as_iri()
            .map_or_else(|| shape.to_string(), str::to_owned);
        let Some(old_sha) = baseline.get(&name) else {
            continue;
        };
        if !shape_exists(current_idx, shape) {
            drifts.push(RatchetDrift::ShapeRemoved { shape: name });
            continue;
        }
        if shape_is_deactivated(current_idx, shape) {
            drifts.push(RatchetDrift::Deactivated {
                shape: name.clone(),
            });
        }
        if blessed.contains(&name) {
            continue;
        }
        let new_sha = transitive_shape_digest(current_idx, shape);
        if old_sha != &new_sha {
            drifts.push(RatchetDrift::ClosureChanged {
                shape: name,
                old_sha: old_sha.clone(),
                new_sha,
            });
        }
    }
    drifts
}

// ── PVSHACL-002 Phase 1 PR-2: Fingerprint-Locked Soft-Arming & Wave-1 Arming ─────────────────────────

/// Canonical violation tuple `(shape_iri, focus, path, value, component, severity)` for
/// fingerprint-locked soft-arming.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ViolationRecord {
    pub shape_iri: String,
    pub focus: String,
    pub path: Option<String>,
    pub value: Option<String>,
    pub component: String,
    pub severity: Severity,
}

/// Canonical SHA-256 fingerprint over a [`ViolationRecord`], using length-prefixed encoding
/// so no delimiter collision is possible.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ViolationFingerprint(pub String);

impl ViolationFingerprint {
    /// Compute the deterministic lowercase hex SHA-256 fingerprint of `rec`.
    #[must_use]
    pub fn compute(rec: &ViolationRecord) -> Self {
        fn feed(h: &mut Sha256, tag: &str, val: Option<&str>) {
            h.update(tag.as_bytes());
            match val {
                Some(s) => {
                    h.update([1u8]);
                    h.update((s.len() as u64).to_be_bytes());
                    h.update(s.as_bytes());
                }
                None => {
                    h.update([0u8]);
                }
            }
        }
        let mut hasher = Sha256::new();
        hasher.update(b"pvshacl-softarm-v1\0");
        feed(&mut hasher, "shape", Some(rec.shape_iri.as_str()));
        feed(&mut hasher, "focus", Some(rec.focus.as_str()));
        feed(&mut hasher, "path", rec.path.as_deref());
        feed(&mut hasher, "value", rec.value.as_deref());
        feed(&mut hasher, "component", Some(rec.component.as_str()));
        feed(&mut hasher, "severity", Some(rec.severity.iri()));
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            let _ = write!(hex, "{b:02x}");
        }
        Self(hex)
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Committed baseline of accepted violation fingerprints per soft-armed shape.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SoftArmedBaseline {
    pub shape_fingerprints: BTreeMap<String, BTreeSet<String>>,
}

impl SoftArmedBaseline {
    /// Parse the optional `"soft_armed_fingerprints"` object from a `lint-baseline.json` string.
    /// Absent file or absent key yields an empty baseline (backward-compatible).
    pub fn from_baseline_json(text: Option<&str>) -> Result<Self, String> {
        let Some(text) = text else {
            return Ok(Self::default());
        };
        let parsed: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("invalid baseline JSON: {e}"))?;
        let Some(val) = parsed.get("soft_armed_fingerprints") else {
            return Ok(Self::default());
        };
        let Some(obj) = val.as_object() else {
            return Err("soft_armed_fingerprints is not an object".to_owned());
        };
        let mut shape_fingerprints = BTreeMap::new();
        for (shape, fps) in obj {
            let Some(arr) = fps.as_array() else {
                return Err(format!("soft_armed_fingerprints.{shape} is not an array"));
            };
            let mut set = BTreeSet::new();
            for item in arr {
                let Some(fp) = item.as_str() else {
                    return Err(format!(
                        "soft_armed_fingerprints.{shape} contains non-string element"
                    ));
                };
                set.insert(fp.to_owned());
            }
            shape_fingerprints.insert(shape.clone(), set);
        }
        Ok(Self { shape_fingerprints })
    }

    /// Build a baseline directly from observed [`ViolationRecord`]s.
    #[must_use]
    pub fn from_records(records: &[ViolationRecord]) -> Self {
        let mut shape_fingerprints: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for rec in records {
            let fp = ViolationFingerprint::compute(rec);
            shape_fingerprints
                .entry(rec.shape_iri.clone())
                .or_default()
                .insert(fp.0);
        }
        Self { shape_fingerprints }
    }
}

/// Result of checking current violations against a [`SoftArmedBaseline`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SoftArmOutcome {
    /// `(shape_iri, fingerprint)` pairs that appeared in `current` but were NOT in `baseline`.
    pub new_violations: Vec<(String, String)>,
    /// Per soft-armed shape: how many baseline fingerprints are no longer present (burn-down progress).
    pub burned_down: BTreeMap<String, usize>,
}

impl SoftArmOutcome {
    /// `true` iff zero new (unbaselined) violations were introduced for any soft-armed shape.
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.new_violations.is_empty()
    }
}

/// Check `current` violations against `baseline` for every soft-armed shape.
///
/// Any violation on a soft-armed shape whose canonical fingerprint is absent from `baseline`
/// is recorded in `new_violations` (fail-closed: blocks both additions and swaps).
#[must_use]
pub fn check_soft_armed(
    baseline: &SoftArmedBaseline,
    current: &[ViolationRecord],
) -> SoftArmOutcome {
    let mut observed: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut new_violations = Vec::new();
    for rec in current {
        let Some(allowed) = baseline.shape_fingerprints.get(&rec.shape_iri) else {
            continue;
        };
        let fp = ViolationFingerprint::compute(rec).0;
        if !allowed.contains(&fp) {
            new_violations.push((rec.shape_iri.clone(), fp.clone()));
        }
        observed
            .entry(rec.shape_iri.clone())
            .or_default()
            .insert(fp);
    }
    new_violations.sort();
    new_violations.dedup();

    let mut burned_down = BTreeMap::new();
    for (shape, base_fps) in &baseline.shape_fingerprints {
        let cur_fps = observed.get(shape);
        let cleared = base_fps
            .iter()
            .filter(|fp| cur_fps.is_none_or(|set| !set.contains(*fp)))
            .count();
        if cleared > 0 {
            burned_down.insert(shape.clone(), cleared);
        }
    }

    SoftArmOutcome {
        new_violations,
        burned_down,
    }
}

/// Select Wave-1 arming candidates: `pr`-scoped shapes (absent scope defaults to `Pr`)
/// with `violations == 0 && warnings == 0 && focus_nodes >= 1`.
#[must_use]
pub fn wave1_arming_candidates(
    focus_counts: &BTreeMap<String, usize>,
    violations_by_shape: &BTreeMap<String, usize>,
    warnings_by_shape: &BTreeMap<String, usize>,
    scopes: &BTreeMap<String, ShapeScope>,
) -> Vec<String> {
    focus_counts
        .iter()
        .filter(|(shape, &focus_n)| {
            let scope = scopes.get(*shape).copied().unwrap_or(ShapeScope::Pr);
            let violations = violations_by_shape.get(*shape).copied().unwrap_or(0);
            let warnings = warnings_by_shape.get(*shape).copied().unwrap_or(0);
            scope == ShapeScope::Pr && focus_n >= 1 && violations == 0 && warnings == 0
        })
        .map(|(shape, _)| shape.clone())
        .collect()
}
