//! ONT-001 §3.6, §5 ONT-4b2 — the vendored W3C SHACL-Core cases, run by the shapes gate every time it runs.
//!
//! The originals live in `tests/oracle/w3c/<group>/<name>.ttl` (w3c/data-shapes@gh-pages,
//! `data-shapes-test-suite/tests/core/`) for the out-of-gate oracle. The gate path has no Turtle reader (R-13,
//! §3.5), so each case runnable within the subset is **translated by hand** into `w3c/<group>-<name>.yaml` —
//! the shape in the contract dialect [`crate::ontology::shapes`] parses, the data as N-Triples with the case's
//! prefixes, the expected report as W3C states it — and embedded here at compile time. The translation is checked
//! by the oracle differential (`make oracle`): the same data and the exported shape through the pinned `shacl`
//! crate must agree with the expected report too, so a mistranslation is caught from the other side.
//!
//! Two translations are semantic, and each case that uses one says so in its `targeting:` line: (1) a
//! `sh:targetNode` set becomes a class — every target node is typed `<case>#Focus` and the shape targets it,
//! which yields the same focus nodes; (2) a data blank node is skolemized to a named node under the case prefix,
//! which changes no result the case expects. What is NOT vendored is listed in [`NOT_VENDORED`], one line per
//! case with the component or form that puts it outside the subset — so the count reported is a count over the
//! cases the subset claims, and a case the validator refuses by design is never scored as a failure.
//!
//! A case fails when `conforms` or the multiset of `(focus, path, component)` differs from the expected report.
//! A failing case is a differential, not a corpus verdict: the gate declines `Unknown{Differential}` naming it.

use std::collections::BTreeMap;

use crate::ontology::index::TripleIndex;
use crate::ontology::ntriples;
use crate::ontology::rdf::{
    BlankAllocator, Graph, Term, RDF_LANG_STRING, XSD_BOOLEAN, XSD_INTEGER, XSD_STRING,
};
use crate::ontology::shacl_bridge;
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::shacl_report::{
    Severity as CoreSeverity, ValidationReport as CoreReport, ValidationResult as CoreResult,
};
use crate::ontology::shapes::{self, NodeShape, Severity, RDF_NS, XSD_NS};
use crate::ontology::turtle_parse;

/// The embedded translations: `(id, yaml)`.
pub const CASES: &[(&str, &str)] = &[
    (
        "property/class-001",
        include_str!("../../w3c/property-class-001.yaml"),
    ),
    (
        "property/datatype-001",
        include_str!("../../w3c/property-datatype-001.yaml"),
    ),
    (
        "property/datatype-002",
        include_str!("../../w3c/property-datatype-002.yaml"),
    ),
    (
        "property/datatype-ill-formed",
        include_str!("../../w3c/property-datatype-ill-formed.yaml"),
    ),
    (
        "property/minCount-001",
        include_str!("../../w3c/property-minCount-001.yaml"),
    ),
    (
        "property/minCount-002",
        include_str!("../../w3c/property-minCount-002.yaml"),
    ),
    (
        "property/maxCount-001",
        include_str!("../../w3c/property-maxCount-001.yaml"),
    ),
    (
        "property/maxCount-002",
        include_str!("../../w3c/property-maxCount-002.yaml"),
    ),
    (
        "property/in-001",
        include_str!("../../w3c/property-in-001.yaml"),
    ),
    (
        "property/pattern-001",
        include_str!("../../w3c/property-pattern-001.yaml"),
    ),
    (
        "property/pattern-002",
        include_str!("../../w3c/property-pattern-002.yaml"),
    ),
    (
        "property/minLength-001",
        include_str!("../../w3c/property-minLength-001.yaml"),
    ),
    (
        "property/maxLength-001",
        include_str!("../../w3c/property-maxLength-001.yaml"),
    ),
    (
        "property/node-001",
        include_str!("../../w3c/property-node-001.yaml"),
    ),
    (
        "property/node-002",
        include_str!("../../w3c/property-node-002.yaml"),
    ),
    (
        "node/closed-002",
        include_str!("../../w3c/node-closed-002.yaml"),
    ),
    (
        "targets/targetClass-001",
        include_str!("../../w3c/targets-targetClass-001.yaml"),
    ),
    // #3611: the property-pair components, added after ONT-0's table of 32
    (
        "property/lessThan-001",
        include_str!("../../w3c/property-lessThan-001.yaml"),
    ),
    (
        "property/lessThan-002",
        include_str!("../../w3c/property-lessThan-002.yaml"),
    ),
    (
        "property/lessThanOrEquals-001",
        include_str!("../../w3c/property-lessThanOrEquals-001.yaml"),
    ),
    // #7561: components the page-graph subset added
    (
        "targets/targetSubjectsOf-001",
        include_str!("../../w3c/targets-targetSubjectsOf-001.yaml"),
    ),
    (
        "property/hasValue-001",
        include_str!("../../w3c/property-hasValue-001.yaml"),
    ),
    ("node/or-001", include_str!("../../w3c/node-or-001.yaml")),
    ("node/not-001", include_str!("../../w3c/node-not-001.yaml")),
    (
        "property/equals-001",
        include_str!("../../w3c/property-equals-001.yaml"),
    ),
    (
        "path/path-sequence-001",
        include_str!("../../w3c/path-path-sequence-001.yaml"),
    ),
    // PVSHACL-001 B5: remaining 16 W3C SHACL 1.0 Core cases (verbatim Turtle manifests)
    (
        "node/class-001",
        include_str!("../../w3c/node-class-001.ttl"),
    ),
    (
        "node/class-002",
        include_str!("../../w3c/node-class-002.ttl"),
    ),
    (
        "node/class-003",
        include_str!("../../w3c/node-class-003.ttl"),
    ),
    (
        "node/datatype-001",
        include_str!("../../w3c/node-datatype-001.ttl"),
    ),
    (
        "node/datatype-002",
        include_str!("../../w3c/node-datatype-002.ttl"),
    ),
    ("node/in-001", include_str!("../../w3c/node-in-001.ttl")),
    (
        "node/pattern-001",
        include_str!("../../w3c/node-pattern-001.ttl"),
    ),
    (
        "node/pattern-002",
        include_str!("../../w3c/node-pattern-002.ttl"),
    ),
    (
        "node/minLength-001",
        include_str!("../../w3c/node-minLength-001.ttl"),
    ),
    (
        "node/maxLength-001",
        include_str!("../../w3c/node-maxLength-001.ttl"),
    ),
    (
        "node/nodeKind-001",
        include_str!("../../w3c/node-nodeKind-001.ttl"),
    ),
    ("node/node-001", include_str!("../../w3c/node-node-001.ttl")),
    (
        "node/closed-001",
        include_str!("../../w3c/node-closed-001.ttl"),
    ),
    (
        "property/datatype-003",
        include_str!("../../w3c/property-datatype-003.ttl"),
    ),
    (
        "property/nodeKind-001",
        include_str!("../../w3c/property-nodeKind-001.ttl"),
    ),
    (
        "property/qualifiedValueShape-001",
        include_str!("../../w3c/property-qualifiedValueShape-001.ttl"),
    ),
];

/// Every W3C SHACL 1.0 Core case in ONT-0's table is now vendored and run.
pub const NOT_VENDORED: &[(&str, &str)] = &[];

/// One expected `sh:ValidationResult`, as the case states it (component as W3C's short name, lower camel).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Expected {
    pub focus: String,
    pub path: Option<String>,
    pub component: String,
}

/// The outcome of one case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseResult {
    pub id: String,
    pub passed: bool,
    /// What differed, when it did.
    pub detail: String,
}

/// The run over every embedded case.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct W3cRun {
    pub results: Vec<CaseResult>,
}

impl W3cRun {
    #[must_use]
    pub fn passed(&self) -> usize {
        self.results.iter().filter(|r| r.passed).count()
    }
    #[must_use]
    pub fn failed(&self) -> Vec<String> {
        self.results
            .iter()
            .filter(|r| !r.passed)
            .map(|r| format!("{}: {}", r.id, r.detail))
            .collect()
    }
}

/// Why a case could not even be set up (a translation error, never a validator verdict).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseError(pub String);

impl std::fmt::Display for CaseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// A parsed case.
pub struct Case {
    pub id: String,
    pub prefix: String,
    pub shapes: Vec<NodeShape>,
    pub graph: Graph,
    pub conforms: bool,
    pub expected: Vec<Expected>,
}

/// The fixed prefixes every case may use beside its own `ex:`.
fn fixed_prefix(p: &str) -> Option<&'static str> {
    match p {
        "rdf" => Some(RDF_NS),
        "rdfs" => Some("http://www.w3.org/2000/01/rdf-schema#"),
        "xsd" => Some(XSD_NS),
        "owl" => Some("http://www.w3.org/2002/07/owl#"),
        "sh" => Some("http://www.w3.org/ns/shacl#"),
        _ => None,
    }
}

/// `ex:x` → `<prefix>x`; `rdf:type` → its IRI; a full IRI as is; anything else unchanged.
fn expand_term(s: &str, prefix: &str) -> String {
    if s.starts_with("http://") || s.starts_with("https://") {
        return s.to_string();
    }
    match s.split_once(':') {
        Some(("ex", local)) => format!("{prefix}{local}"),
        Some((p, local)) => {
            fixed_prefix(p).map_or_else(|| s.to_string(), |ns| format!("{ns}{local}"))
        }
        None => s.to_string(),
    }
}

/// Expand `ex:` / `rdfs:` / `owl:` / `sh:` inside a shape document's string values, recursively, so the shape
/// parser (which knows `ont:`, `xsd:`, `rdf:`, `prov:`) sees full IRIs for the case's own terms.
fn expand_doc(v: &serde_yaml::Value, prefix: &str) -> serde_yaml::Value {
    match v {
        serde_yaml::Value::String(s) => {
            let e = expand_term(s, prefix);
            serde_yaml::Value::String(if e == *s && s.starts_with("xsd:") {
                s.clone()
            } else {
                e
            })
        }
        serde_yaml::Value::Sequence(seq) => {
            serde_yaml::Value::Sequence(seq.iter().map(|x| expand_doc(x, prefix)).collect())
        }
        serde_yaml::Value::Mapping(m) => serde_yaml::Value::Mapping(
            m.iter()
                .map(|(k, x)| (k.clone(), expand_doc(x, prefix)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// One N-Triples-shaped line with the case's prefixes: `<s> <p> <o> .` where a term is `ex:x`, `rdf:type`, a
/// full `<iri>`, `"literal"`, `"literal"^^xsd:t`, `"literal"@lang`, a bare integer, decimal or boolean.
fn parse_line(line: &str, prefix: &str) -> Result<Option<(String, String, Term)>, CaseError> {
    let t = line.trim();
    if t.is_empty() || t.starts_with('#') {
        return Ok(None);
    }
    let body = t.strip_suffix('.').unwrap_or(t).trim();
    let mut it = body.splitn(3, char::is_whitespace);
    let (Some(s), Some(p), Some(o)) = (it.next(), it.next(), it.next()) else {
        return Err(CaseError(format!(
            "data line has fewer than three terms: `{t}`"
        )));
    };
    let subject = iri_term(s, prefix);
    let predicate = iri_term(p, prefix);
    let object = object_term(o.trim(), prefix)?;
    Ok(Some((subject, predicate, object)))
}

fn iri_term(s: &str, prefix: &str) -> String {
    let s = s.trim();
    let s = s
        .strip_prefix('<')
        .and_then(|x| x.strip_suffix('>'))
        .unwrap_or(s);
    expand_term(s, prefix)
}

fn quoted_object(o: &str, rest: &str, prefix: &str) -> Result<Term, CaseError> {
    let Some(end) = rest.rfind('"') else {
        return Err(CaseError(format!("unterminated literal `{o}`")));
    };
    let value = rest[..end].to_string();
    let tail = &rest[end + 1..];
    if let Some(after_at) = tail.strip_prefix('@') {
        let (tag, rem) = ntriples::lang_tag(after_at).map_err(CaseError)?;
        if !rem.is_empty() {
            return Err(CaseError(format!("invalid language tag in `{o}`")));
        }
        return Ok(Term::lang_string(value, tag));
    }
    if let Some(dt) = tail.strip_prefix("^^") {
        let dt = iri_term(dt, prefix);
        if dt == RDF_LANG_STRING {
            return Err(CaseError(format!(
                "rdf:langString without a language tag in `{o}`"
            )));
        }
        return Ok(Term::typed(value, dt));
    }
    if !tail.is_empty() {
        return Err(CaseError(format!("unexpected literal suffix in `{o}`")));
    }
    Ok(Term::typed(value, XSD_STRING))
}

fn object_term(o: &str, prefix: &str) -> Result<Term, CaseError> {
    if let Some(rest) = o.strip_prefix('"') {
        return quoted_object(o, rest, prefix);
    }
    if o == "true" || o == "false" {
        return Ok(Term::typed(o, XSD_BOOLEAN));
    }
    if o.parse::<i64>().is_ok() {
        return Ok(Term::typed(o, XSD_INTEGER));
    }
    if o.parse::<f64>().is_ok() && o.contains('.') {
        return Ok(Term::typed(o, format!("{XSD_NS}decimal")));
    }
    Ok(Term::iri(iri_term(o, prefix)))
}

/// Parse one embedded case.
pub fn parse_case(id: &str, yaml: &str) -> Result<Case, CaseError> {
    let doc: serde_yaml::Value =
        serde_yaml::from_str(yaml).map_err(|e| CaseError(format!("{id}: {e}")))?;
    let prefix = doc
        .get("prefix")
        .and_then(serde_yaml::Value::as_str)
        .ok_or_else(|| CaseError(format!("{id}: no `prefix`")))?
        .to_string();
    let shapes_doc = doc
        .get("shapes")
        .ok_or_else(|| CaseError(format!("{id}: no `shapes`")))?;
    let shapes_doc = expand_doc(shapes_doc, &prefix);
    let mut wrapper = serde_yaml::Mapping::new();
    wrapper.insert("shapes".into(), shapes_doc);
    let shapes = shapes::parse_shapes(id, &serde_yaml::Value::Mapping(wrapper))
        .map_err(|e| CaseError(format!("{id}: {e}")))?;
    let data = doc
        .get("data")
        .and_then(serde_yaml::Value::as_str)
        .ok_or_else(|| CaseError(format!("{id}: no `data`")))?;
    let mut graph = Graph::new();
    for line in data.lines() {
        if let Some((s, p, o)) = parse_line(line, &prefix)? {
            graph.insert(s, p, o);
        }
    }
    let expect = doc
        .get("expect")
        .ok_or_else(|| CaseError(format!("{id}: no `expect`")))?;
    let conforms = expect
        .get("conforms")
        .and_then(serde_yaml::Value::as_bool)
        .ok_or_else(|| CaseError(format!("{id}: `expect.conforms` is not a boolean")))?;
    let mut expected = Vec::new();
    if let Some(list) = expect
        .get("results")
        .and_then(serde_yaml::Value::as_sequence)
    {
        for r in list {
            let focus = r
                .get("focus")
                .and_then(serde_yaml::Value::as_str)
                .unwrap_or_default();
            let path = r.get("path").and_then(serde_yaml::Value::as_str);
            let component = r
                .get("component")
                .and_then(serde_yaml::Value::as_str)
                .unwrap_or_default();
            expected.push(Expected {
                focus: expand_term(focus, &prefix),
                // A sequence path is its steps joined by a space; each step expands on its own.
                path: path.map(|p| {
                    let steps: Vec<String> =
                        p.split(' ').map(|s| expand_term(s, &prefix)).collect();
                    steps.join(" ")
                }),
                component: component.to_string(),
            });
        }
    }
    expected.sort();
    Ok(Case {
        id: id.to_string(),
        prefix,
        shapes,
        graph,
        conforms,
        expected,
    })
}

/// Run one case through the in-house validator.
#[must_use]
pub fn run_case(case: &Case) -> CaseResult {
    let report = shapes::validate(&case.graph, &case.shapes);
    let mut got: Vec<Expected> = report
        .results
        .iter()
        .filter(|r| r.severity == Severity::Violation)
        .map(|r| Expected {
            focus: r.focus.clone(),
            path: r.path.clone(),
            component: r.component.to_string(),
        })
        .collect();
    got.sort();
    let conforms = got.is_empty();
    if conforms != case.conforms {
        return CaseResult {
            id: case.id.clone(),
            passed: false,
            detail: format!(
                "conforms {} (expected {}); got {}",
                conforms,
                case.conforms,
                render(&got, &case.prefix)
            ),
        };
    }
    if got != case.expected {
        return CaseResult {
            id: case.id.clone(),
            passed: false,
            detail: format!(
                "results differ: got {} expected {}",
                render(&got, &case.prefix),
                render(&case.expected, &case.prefix)
            ),
        };
    }
    CaseResult {
        id: case.id.clone(),
        passed: true,
        detail: String::new(),
    }
}

fn render(list: &[Expected], prefix: &str) -> String {
    let short = |s: &str| {
        s.strip_prefix(prefix)
            .map_or_else(|| s.to_string(), |l| format!("ex:{l}"))
    };
    let items: Vec<String> = list
        .iter()
        .map(|e| {
            format!(
                "({}, {}, {})",
                short(&e.focus),
                e.path.as_deref().map_or("-".to_string(), short),
                e.component
            )
        })
        .collect();
    format!("[{}]", items.join(" "))
}

const MF_RESULT: &str = "http://www.w3.org/2001/sw/DataAccess/tests/test-manifest#result";

fn sh_term(local: &str) -> Term {
    Term::iri(format!("{SH_NS}{local}"))
}

fn is_turtle_case(src: &str) -> bool {
    src.trim_start().starts_with("@prefix")
}

fn parse_expected_result(idx: &TripleIndex, node: &Term) -> Result<CoreResult, CaseError> {
    let req = |local: &str| -> Result<Term, CaseError> {
        idx.objects_of(node, &sh_term(local))
            .first()
            .copied()
            .cloned()
            .ok_or_else(|| CaseError(format!("mf:result entry {node} missing sh:{local}")))
    };
    let opt = |local: &str| -> Option<Term> {
        idx.objects_of(node, &sh_term(local))
            .first()
            .copied()
            .cloned()
    };
    let comp = req("sourceConstraintComponent")?
        .as_iri()
        .map(str::to_owned)
        .ok_or_else(|| CaseError("sh:sourceConstraintComponent is not an IRI".into()))?;
    let severity = match opt("resultSeverity").and_then(|t| t.as_iri().map(str::to_owned)) {
        None => CoreSeverity::Violation,
        Some(iri) => CoreSeverity::from_iri(&iri)
            .ok_or_else(|| CaseError(format!("unknown sh:resultSeverity <{iri}>")))?,
    };
    let message = opt("resultMessage").and_then(|t| t.as_literal().map(|(v, _)| v.to_owned()));
    Ok(CoreResult {
        focus_node: req("focusNode")?,
        result_path: opt("resultPath"),
        value: opt("value"),
        source_shape: req("sourceShape")?,
        source_constraint_component: comp,
        severity,
        message,
    })
}

fn extract_expected_report(idx: &TripleIndex) -> Result<(bool, CoreReport), CaseError> {
    let mf_res = Term::iri(MF_RESULT);
    let report_node = idx
        .match_pattern(None, Some(&mf_res), None)
        .first()
        .map(|t| t.object.clone())
        .ok_or_else(|| CaseError("Turtle manifest missing mf:result".into()))?;
    let conforms = idx
        .objects_of(&report_node, &sh_term("conforms"))
        .first()
        .and_then(|t| t.as_literal())
        .map(|(v, _)| v == "true")
        .ok_or_else(|| CaseError("mf:result missing sh:conforms".into()))?;
    let mut results = Vec::new();
    for rnode in idx.objects_of(&report_node, &sh_term("result")) {
        results.push(parse_expected_result(idx, rnode)?);
    }
    let mut report = CoreReport { results };
    report.canonicalize();
    Ok((conforms, report))
}

fn bind_term(
    a: &Term,
    b: &Term,
    fwd: &mut BTreeMap<u32, u32>,
    rev: &mut BTreeMap<u32, u32>,
) -> bool {
    match (a, b) {
        (Term::Blank(ba), Term::Blank(bb)) => {
            if let Some(&mapped) = fwd.get(ba) {
                return mapped == *bb;
            }
            if rev.contains_key(bb) {
                return false;
            }
            fwd.insert(*ba, *bb);
            rev.insert(*bb, *ba);
            true
        }
        _ => a == b,
    }
}

fn bind_opt_term(
    a: Option<&Term>,
    b: Option<&Term>,
    fwd: &mut BTreeMap<u32, u32>,
    rev: &mut BTreeMap<u32, u32>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(ta), Some(tb)) => bind_term(ta, tb, fwd, rev),
        _ => false,
    }
}

fn try_bind_result(
    a: &CoreResult,
    b: &CoreResult,
    fwd: &BTreeMap<u32, u32>,
    rev: &BTreeMap<u32, u32>,
) -> Option<(BTreeMap<u32, u32>, BTreeMap<u32, u32>)> {
    if a.severity != b.severity || a.source_constraint_component != b.source_constraint_component {
        return None;
    }
    let (mut nf, mut nr) = (fwd.clone(), rev.clone());
    let ok = bind_term(&a.focus_node, &b.focus_node, &mut nf, &mut nr)
        && bind_opt_term(
            a.result_path.as_ref(),
            b.result_path.as_ref(),
            &mut nf,
            &mut nr,
        )
        && bind_opt_term(a.value.as_ref(), b.value.as_ref(), &mut nf, &mut nr)
        && bind_term(&a.source_shape, &b.source_shape, &mut nf, &mut nr);
    ok.then_some((nf, nr))
}

fn match_iso(
    actual: &[CoreResult],
    expected: &[CoreResult],
    idx: usize,
    used: &mut [bool],
    fwd: &BTreeMap<u32, u32>,
    rev: &BTreeMap<u32, u32>,
) -> bool {
    if idx == actual.len() {
        return true;
    }
    for (j, exp) in expected.iter().enumerate() {
        if used[j] {
            continue;
        }
        if let Some((nf, nr)) = try_bind_result(&actual[idx], exp, fwd, rev) {
            used[j] = true;
            if match_iso(actual, expected, idx + 1, used, &nf, &nr) {
                return true;
            }
            used[j] = false;
        }
    }
    false
}

/// Compare two W3C [`CoreReport`]s up to blank-node isomorphism (bijective renaming of
/// [`Term::Blank`] IDs across `focus_node`, `result_path`, `value`, and `source_shape`),
/// preserving result multiplicity and ignoring optional `message` text.
#[must_use]
pub fn reports_isomorphic(actual: &CoreReport, expected: &CoreReport) -> bool {
    if actual.conforms() != expected.conforms() || actual.results.len() != expected.results.len() {
        return false;
    }
    let mut used = vec![false; expected.results.len()];
    match_iso(
        &actual.results,
        &expected.results,
        0,
        &mut used,
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
}

const RDF_HTML: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#HTML";
const HTML_SENTINEL_DT: &str = "http://www.w3.org/2001/XMLSchema#unsignedByte";

fn restore_html_term(term: &Term) -> Term {
    match term {
        Term::Literal {
            value,
            datatype,
            lang: None,
        } if datatype == HTML_SENTINEL_DT => Term::typed(value.clone(), RDF_HTML),
        other => other.clone(),
    }
}

fn parse_w3c_turtle(id: &str, ttl: &str, base: &str) -> Result<Graph, CaseError> {
    let mut alloc = BlankAllocator::default();
    let has_html = ttl.contains("^^rdf:HTML");
    let owned;
    let src = if has_html {
        owned = ttl.replace("^^rdf:HTML", "^^xsd:unsignedByte");
        owned.as_str()
    } else {
        ttl
    };
    let graph = turtle_parse::read(
        src,
        id,
        turtle_parse::Source::Turtle(Some(base)),
        turtle_parse::Texts::Any,
        &mut alloc,
    )
    .map_err(|e| CaseError(format!("{id}: {e}")))?;
    if !has_html {
        return Ok(graph);
    }
    let mut restored = Graph::new();
    for t in graph.iter() {
        restored.insert_term(
            restore_html_term(&t.subject),
            t.predicate.clone(),
            restore_html_term(&t.object),
        );
    }
    Ok(restored)
}

fn run_turtle_case(id: &str, ttl: &str) -> Result<CaseResult, CaseError> {
    let base = format!("http://datashapes.org/sh/tests/core/{id}.ttl");
    let graph = parse_w3c_turtle(id, ttl, &base)?;
    let idx = TripleIndex::from_graph(&graph);
    let (exp_conforms, expected) = extract_expected_report(&idx)?;
    let actual = shacl_bridge::validate_rdf_shapes(&idx, &idx)
        .map_err(|e| CaseError(format!("{id}: {e}")))?;
    if actual.conforms() != exp_conforms {
        return Ok(CaseResult {
            id: id.to_string(),
            passed: false,
            detail: format!(
                "conforms {} (expected {}); got {} results",
                actual.conforms(),
                exp_conforms,
                actual.results.len()
            ),
        });
    }
    if !reports_isomorphic(&actual, &expected) {
        return Ok(CaseResult {
            id: id.to_string(),
            passed: false,
            detail: format!(
                "results differ (got {} vs expected {}):\nGOT:\n{}\nEXPECTED:\n{}",
                actual.results.len(),
                expected.results.len(),
                actual.to_turtle(),
                expected.to_turtle()
            ),
        });
    }
    Ok(CaseResult {
        id: id.to_string(),
        passed: true,
        detail: String::new(),
    })
}

/// Every embedded case. A case that does not parse is a failed case naming the translation error — a
/// vendored file that cannot be read must never count as passed.
#[must_use]
pub fn run_all() -> W3cRun {
    let mut run = W3cRun::default();
    for (id, src) in CASES {
        let res = if is_turtle_case(src) {
            run_turtle_case(id, src)
        } else {
            parse_case(id, src).map(|case| run_case(&case))
        };
        match res {
            Ok(cr) => run.results.push(cr),
            Err(e) => run.results.push(CaseResult {
                id: (*id).to_string(),
                passed: false,
                detail: e.to_string(),
            }),
        }
    }
    run
}

/// The per-component tally over the embedded cases, for the receipt.
#[must_use]
pub fn components_covered() -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    for (id, _) in CASES {
        let component = id
            .rsplit('/')
            .next()
            .unwrap_or(id)
            .split('-')
            .next()
            .unwrap_or(id)
            .to_string();
        *m.entry(component).or_insert(0) += 1;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_embedded_case_parses_and_passes() {
        let run = run_all();
        assert_eq!(run.results.len(), CASES.len());
        assert_eq!(run.failed(), Vec::<String>::new());
        assert_eq!(run.passed(), CASES.len());
    }

    #[test]
    fn the_table_of_ont_0_is_accounted_for_case_by_case() {
        // ONT-0 enumerated 32 cases over the subset's components; #3611 added the three property-pair cases,
        // #7561 six for the components it added, and one it cannot run
        assert_eq!(
            CASES.len() + NOT_VENDORED.len(),
            42,
            "ONT-0's 32 cases, #3611's three property-pair cases and #7561's seven (six run, one excused)"
        );
        let mut ids: Vec<&str> = CASES
            .iter()
            .map(|(id, _)| *id)
            .chain(NOT_VENDORED.iter().map(|(id, _)| *id))
            .collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 42, "no case is both vendored and excused");
    }

    #[test]
    fn a_data_line_reads_every_term_form() {
        let p = "http://x/#";
        let (s, pr, o) = parse_line("ex:a rdf:type ex:B .", p)
            .expect("ok")
            .expect("a triple");
        assert_eq!(s, "http://x/#a");
        assert_eq!(pr, format!("{RDF_NS}type"));
        assert_eq!(o, Term::iri("http://x/#B"));
        let (_, _, o) = parse_line("ex:a ex:p \"A\"@en .", p)
            .expect("ok")
            .expect("t");
        assert_eq!(
            o.as_literal().map(|(_, d)| d),
            Some(format!("{RDF_NS}langString").as_str())
        );
        assert_eq!(o.lang(), Some("en"));
        let (_, _, o) = parse_line("ex:a ex:p 11.1 .", p).expect("ok").expect("t");
        assert_eq!(
            o.as_literal(),
            Some(("11.1", format!("{XSD_NS}decimal").as_str()))
        );
        let (_, _, o) = parse_line("ex:a ex:p \"300\"^^xsd:byte .", p)
            .expect("ok")
            .expect("t");
        assert_eq!(
            o.as_literal().map(|(_, d)| d),
            Some(format!("{XSD_NS}byte").as_str())
        );
        assert!(parse_line("ex:a ex:p", p).is_err());
        assert!(parse_line("# comment", p).expect("ok").is_none());
        for bad in [
            "ex:a ex:p \"x\"@ .",
            "ex:a ex:p \"x\"@123 .",
            "ex:a ex:p \"x\"@en- .",
            "ex:a ex:p \"x\"@en_US .",
            "ex:a ex:p \"x\"@en^^xsd:string .",
            "ex:a ex:p \"x\"^^rdf:langString .",
        ] {
            assert!(parse_line(bad, p).is_err(), "expected error for `{bad}`");
        }
    }

    #[test]
    fn a_mistranslated_expectation_fails_the_case_and_names_the_difference() {
        let (id, yaml) = CASES[0];
        let broken = yaml.replace("conforms: false", "conforms: true");
        let case = parse_case(id, &broken).expect("parses");
        let r = run_case(&case);
        assert!(!r.passed);
        assert!(
            r.detail.contains("conforms false (expected true)"),
            "{}",
            r.detail
        );
    }

    #[test]
    fn reports_isomorphic_handles_blank_node_renaming_and_multiplicity() {
        let mk = |focus: Term, shape: Term| CoreResult {
            focus_node: focus,
            result_path: Some(Term::iri("urn:ex:p")),
            value: None,
            source_shape: shape,
            source_constraint_component: format!("{SH_NS}NodeKindConstraintComponent"),
            severity: CoreSeverity::Violation,
            message: None,
        };
        let a = CoreReport {
            results: vec![
                mk(Term::Blank(1), Term::Blank(10)),
                mk(Term::Blank(2), Term::Blank(10)),
            ],
        };
        let b = CoreReport {
            results: vec![
                mk(Term::Blank(99), Term::Blank(50)),
                mk(Term::Blank(88), Term::Blank(50)),
            ],
        };
        assert!(reports_isomorphic(&a, &b));

        // Non-bijective collapse (two distinct blanks mapped to one) must be rejected.
        let collapsed = CoreReport {
            results: vec![
                mk(Term::Blank(99), Term::Blank(50)),
                mk(Term::Blank(99), Term::Blank(50)),
            ],
        };
        assert!(!reports_isomorphic(&a, &collapsed));

        // Multiplicity mismatch must be rejected.
        let single = CoreReport {
            results: vec![mk(Term::Blank(99), Term::Blank(50))],
        };
        assert!(!reports_isomorphic(&collapsed, &single));
    }
}
