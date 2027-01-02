//! PVSHACL-001 B3a — W3C SHACL 1.0 §3.6 `sh:ValidationReport` model and deterministic serializers.

use crate::ontology::index::{TripleIndex, RDF_NS};
use crate::ontology::rdf::{
    escape_iri_ref, escape_literal, is_valid_lang_tag, Term, RDF_TYPE, XSD_STRING,
};
use crate::ontology::shacl_known::SH_NS as SHACL_NS;
use crate::ontology::shapes::XSD_NS;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

pub const SH_INFO: &str = "http://www.w3.org/ns/shacl#Info";
pub const SH_WARNING: &str = "http://www.w3.org/ns/shacl#Warning";
pub const SH_VIOLATION: &str = "http://www.w3.org/ns/shacl#Violation";

/// W3C SHACL 1.0 §2.1.6 / §3.6.2.6 result severity (`Info < Warning < Violation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Info,
    Warning,
    Violation,
}
impl Severity {
    #[must_use]
    pub const fn iri(self) -> &'static str {
        match self {
            Self::Info => SH_INFO,
            Self::Warning => SH_WARNING,
            Self::Violation => SH_VIOLATION,
        }
    }
    #[must_use]
    pub const fn prefixed(self) -> &'static str {
        match self {
            Self::Info => "sh:Info",
            Self::Warning => "sh:Warning",
            Self::Violation => "sh:Violation",
        }
    }
    #[must_use]
    pub fn from_iri(iri: &str) -> Option<Self> {
        match iri {
            SH_INFO => Some(Self::Info),
            SH_WARNING => Some(Self::Warning),
            SH_VIOLATION => Some(Self::Violation),
            _ => None,
        }
    }
}

/// One `sh:ValidationResult` entry (W3C SHACL 1.0 §3.6.2).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ValidationResult {
    pub focus_node: Term,
    pub result_path: Option<Term>,
    pub value: Option<Term>,
    pub source_shape: Term,
    pub source_constraint_component: String,
    pub severity: Severity,
    pub message: Option<String>,
}

/// Canonical W3C SHACL 1.0 §3.6 `sh:ValidationReport`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ValidationReport {
    pub results: Vec<ValidationResult>,
}
fn ttl_iri(iri: &str) -> String {
    for (p, ns) in [("sh", SHACL_NS), ("rdf", RDF_NS), ("xsd", XSD_NS)] {
        if let Some(loc) = iri.strip_prefix(ns) {
            if !loc.is_empty() && loc.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return format!("{p}:{loc}");
            }
        }
    }
    format!("<{}>", escape_iri_ref(iri))
}
fn ttl_term(term: &Term) -> String {
    match term {
        Term::Blank(id) => format!("_:b{id}"),
        Term::Iri(s) => ttl_iri(s),
        Term::Literal {
            value,
            datatype,
            lang: Some(tag),
        } => {
            const RDF_LANG_STRING: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";
            if is_valid_lang_tag(tag) {
                format!("\"{}\"@{tag}", escape_literal(value))
            } else if datatype == XSD_STRING || datatype == RDF_LANG_STRING || datatype.is_empty() {
                format!("\"{}\"", escape_literal(value))
            } else {
                format!("\"{}\"^^{}", escape_literal(value), ttl_iri(datatype))
            }
        }
        Term::Literal {
            value,
            datatype,
            lang: None,
        } if datatype == XSD_STRING => {
            format!("\"{}\"", escape_literal(value))
        }
        Term::Literal {
            value,
            datatype,
            lang: None,
        } => {
            format!("\"{}\"^^{}", escape_literal(value), ttl_iri(datatype))
        }
    }
}
fn result_fields(r: &ValidationResult) -> Vec<(&'static str, Term)> {
    let comp = Term::iri(r.source_constraint_component.as_str());
    let mut out = vec![
        ("focusNode", r.focus_node.clone()),
        ("resultSeverity", Term::iri(r.severity.iri())),
        ("sourceConstraintComponent", comp),
        ("sourceShape", r.source_shape.clone()),
    ];
    out.extend(r.result_path.iter().map(|p| ("resultPath", p.clone())));
    out.extend(r.value.iter().map(|v| ("value", v.clone())));
    if let Some(m) = &r.message {
        out.push(("resultMessage", Term::string(m.as_str())));
    }
    out.sort_by(|a, b| a.0.cmp(b.0));
    out
}
impl ValidationReport {
    /// Returns `true` iff there are zero `Severity::Violation` results (W3C SHACL §3.6.1.1).
    #[must_use]
    pub fn conforms(&self) -> bool {
        self.results
            .iter()
            .all(|r| r.severity != Severity::Violation)
    }
    /// Derive CLI exit code: `0` when conforming (and empty if `strict_severity`), else `1`.
    #[must_use]
    pub fn exit_code(&self, strict_severity: bool) -> u8 {
        u8::from(!(self.conforms() && (!strict_severity || self.results.is_empty())))
    }
    /// Sort `results` into canonical deterministic order, preserving multiplicity
    /// (W3C SHACL §4.4.5 `uniqueLang` and §4.5.3/§4.5.4 `lessThan` require preserving
    /// duplicate `ValidationResult` entries).
    pub fn canonicalize(&mut self) {
        self.results.sort();
    }
    fn canonical_results(&self) -> Vec<&ValidationResult> {
        let mut rows: Vec<&ValidationResult> = self.results.iter().collect();
        rows.sort();
        rows
    }
    /// Serialize as canonically sorted N-Triples.
    #[must_use]
    pub fn to_ntriples(&self) -> String {
        let ok = Term::boolean(self.conforms());
        let mut lines = BTreeSet::from([
            format!("_:r0 <{RDF_TYPE}> <{SHACL_NS}ValidationReport> ."),
            format!("_:r0 <{SHACL_NS}conforms> {ok} ."),
        ]);
        for (i, r) in self.canonical_results().into_iter().enumerate() {
            let v = format!("_:v{i}");
            lines.insert(format!("_:r0 <{SHACL_NS}result> {v} ."));
            lines.insert(format!("{v} <{RDF_TYPE}> <{SHACL_NS}ValidationResult> ."));
            for (pred, obj) in result_fields(r) {
                lines.insert(format!("{v} <{SHACL_NS}{pred}> {obj} ."));
            }
        }
        lines.into_iter().map(|l| format!("{l}\n")).collect()
    }
    /// Serialize as clean prefixed Turtle (`sh:`, `rdf:`, `xsd:`).
    #[must_use]
    pub fn to_turtle(&self) -> String {
        let (rows, ok) = (self.canonical_results(), self.conforms());
        let mut out = format!(
            "@prefix sh: <{SHACL_NS}> .\n@prefix rdf: <{RDF_NS}> .\n@prefix xsd: <{XSD_NS}> .\n\n_:r0 a sh:ValidationReport ;\n"
        );
        if rows.is_empty() {
            let _ = writeln!(out, "    sh:conforms {ok} .");
            return out;
        }
        let refs = (0..rows.len())
            .map(|i| format!("_:v{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "    sh:conforms {ok} ;\n    sh:result {refs} .");
        for (i, r) in rows.iter().enumerate() {
            let fields = result_fields(r);
            let _ = writeln!(out, "\n_:v{i} a sh:ValidationResult ;");
            for (idx, (pred, obj)) in fields.iter().enumerate() {
                let sep = if idx + 1 == fields.len() { "." } else { ";" };
                let _ = writeln!(out, "    sh:{pred} {} {sep}", ttl_term(obj));
            }
        }
        out
    }
    /// Serialize as deterministic JSON with `conforms`, `exit_code`, and sorted `results`.
    #[must_use]
    pub fn to_json(&self) -> String {
        self.to_json_with_policy(false)
    }
    /// Serialize as deterministic JSON with `conforms` and `exit_code` computed under `strict_severity`.
    ///
    /// When `strict_severity` is `false` (default W3C SHACL §3.6.1.1), `conforms` is `true` iff
    /// there are zero `Violation` results. When `strict_severity` is `true`, any `Warning` or
    /// `Info` result also marks `conforms: false` and `exit_code: 1`, matching text-mode output.
    #[must_use]
    pub fn to_json_with_policy(&self, strict_severity: bool) -> String {
        #[derive(serde::Serialize)]
        struct JsonResult {
            focus_node: String,
            result_path: Option<String>,
            value: Option<String>,
            source_shape: String,
            source_constraint_component: String,
            severity: &'static str,
            message: Option<String>,
        }
        #[derive(serde::Serialize)]
        struct JsonReport {
            conforms: bool,
            exit_code: u8,
            results: Vec<JsonResult>,
        }
        let results = self
            .canonical_results()
            .into_iter()
            .map(|r| JsonResult {
                focus_node: r.focus_node.to_string(),
                result_path: r.result_path.as_ref().map(ToString::to_string),
                value: r.value.as_ref().map(ToString::to_string),
                source_shape: r.source_shape.to_string(),
                source_constraint_component: r.source_constraint_component.clone(),
                severity: r.severity.iri(),
                message: r.message.clone(),
            })
            .collect();
        let exit_code = self.exit_code(strict_severity);
        let report = JsonReport {
            conforms: exit_code == 0,
            exit_code,
            results,
        };
        serde_json::to_string_pretty(&report).unwrap_or_default()
    }

    /// Serialize as deterministic SARIF 2.1.0 JSON (`--format sarif`).
    #[must_use]
    pub fn to_sarif(&self) -> String {
        #[derive(serde::Serialize)]
        struct SarifMessage {
            text: String,
        }
        #[derive(serde::Serialize)]
        #[serde(rename_all = "camelCase")]
        struct SarifProperties {
            focus_node: String,
            source_shape: String,
            #[serde(skip_serializing_if = "Option::is_none")]
            result_path: Option<String>,
            #[serde(skip_serializing_if = "Option::is_none")]
            value: Option<String>,
        }
        #[derive(serde::Serialize)]
        #[serde(rename_all = "camelCase")]
        struct SarifResult {
            rule_id: String,
            level: &'static str,
            message: SarifMessage,
            properties: SarifProperties,
        }
        #[derive(serde::Serialize)]
        struct SarifDriver {
            name: &'static str,
            information_uri: &'static str,
        }
        #[derive(serde::Serialize)]
        struct SarifTool {
            driver: SarifDriver,
        }
        #[derive(serde::Serialize)]
        struct SarifRun {
            tool: SarifTool,
            results: Vec<SarifResult>,
        }
        #[derive(serde::Serialize)]
        struct SarifLog {
            #[serde(rename = "$schema")]
            schema: &'static str,
            version: &'static str,
            runs: Vec<SarifRun>,
        }

        let results = self
            .canonical_results()
            .into_iter()
            .map(|r| {
                let level = match r.severity {
                    Severity::Violation => "error",
                    Severity::Warning => "warning",
                    Severity::Info => "note",
                };
                let text = r
                    .message
                    .clone()
                    .unwrap_or_else(|| r.source_constraint_component.clone());
                SarifResult {
                    rule_id: r.source_constraint_component.clone(),
                    level,
                    message: SarifMessage { text },
                    properties: SarifProperties {
                        focus_node: r.focus_node.to_string(),
                        source_shape: r.source_shape.to_string(),
                        result_path: r.result_path.as_ref().map(ToString::to_string),
                        value: r.value.as_ref().map(ToString::to_string),
                    },
                }
            })
            .collect();

        let log = SarifLog {
            schema: "https://json.schemastore.org/sarif-2.1.0.json",
            version: "2.1.0",
            runs: vec![SarifRun {
                tool: SarifTool {
                    driver: SarifDriver {
                        name: "pv",
                        information_uri: "https://github.com/paiml/aprender",
                    },
                },
                results,
            }],
        };
        serde_json::to_string_pretty(&log).unwrap_or_default()
    }
}

fn collect_rdf_list_items(
    shapes_idx: &TripleIndex,
    head: &Term,
    rdf_first: &Term,
    rdf_rest: &Term,
    rdf_nil: &Term,
) -> Vec<Term> {
    let mut items = Vec::new();
    let mut node = head.clone();
    let mut seen = BTreeSet::new();
    while node != *rdf_nil && seen.insert(node.clone()) {
        items.extend(shapes_idx.objects_of(&node, rdf_first).into_iter().cloned());
        match shapes_idx.objects_of(&node, rdf_rest).first() {
            Some(next) => node = (**next).clone(),
            None => break,
        }
    }
    items
}

fn expand_shape_children(
    shapes_idx: &TripleIndex,
    cur: &Term,
    direct_preds: &[Term; 4],
    list_preds: &[Term; 3],
    list_terms: &[Term; 3],
) -> Vec<Term> {
    let mut out = Vec::new();
    for pred in direct_preds {
        out.extend(shapes_idx.objects_of(cur, pred).into_iter().cloned());
    }
    for pred in list_preds {
        for head in shapes_idx.objects_of(cur, pred) {
            out.extend(collect_rdf_list_items(
                shapes_idx,
                head,
                &list_terms[0],
                &list_terms[1],
                &list_terms[2],
            ));
        }
    }
    out
}

fn collect_named_shape_roots(shapes_idx: &TripleIndex) -> BTreeSet<Term> {
    let rdf_type = Term::iri(RDF_TYPE);
    let mut roots: BTreeSet<Term> = BTreeSet::new();
    for cls in ["NodeShape", "PropertyShape", "Shape"] {
        let ty = Term::iri(format!("{SHACL_NS}{cls}"));
        for sub in shapes_idx.subclasses_of(&ty) {
            roots.extend(
                shapes_idx
                    .subjects_of(&rdf_type, &sub)
                    .into_iter()
                    .filter(|t| t.as_iri().is_some())
                    .cloned(),
            );
        }
    }
    for pred in [
        "targetClass",
        "targetNode",
        "targetSubjectsOf",
        "targetObjectsOf",
    ] {
        let p = Term::iri(format!("{SHACL_NS}{pred}"));
        roots.extend(
            shapes_idx
                .match_pattern(None, Some(&p), None)
                .into_iter()
                .map(|t| &t.subject)
                .filter(|t| t.as_iri().is_some())
                .cloned(),
        );
    }
    roots
}

/// Build a deterministic map from any shape term (blank-node property shape, nested `sh:node`,
/// `sh:qualifiedValueShape`, `sh:not`, or `sh:or`/`sh:and`/`sh:xone` member) to its owning
/// top-level named shape IRI.
///
/// Roots are traversed in canonical sorted order with a per-root visited set so cycles terminate
/// and shared nested shapes map deterministically to their lexicographically smallest owner.
/// Every top-level named shape owns itself and BFS does not cross into another top-level root.
#[must_use]
pub fn build_shape_provenance(shapes_idx: &TripleIndex) -> BTreeMap<Term, Term> {
    let direct_preds: [Term; 4] = [
        Term::iri(format!("{SHACL_NS}property")),
        Term::iri(format!("{SHACL_NS}node")),
        Term::iri(format!("{SHACL_NS}qualifiedValueShape")),
        Term::iri(format!("{SHACL_NS}not")),
    ];
    let list_preds: [Term; 3] = [
        Term::iri(format!("{SHACL_NS}or")),
        Term::iri(format!("{SHACL_NS}and")),
        Term::iri(format!("{SHACL_NS}xone")),
    ];
    let list_terms: [Term; 3] = [
        Term::iri(format!("{RDF_NS}first")),
        Term::iri(format!("{RDF_NS}rest")),
        Term::iri(format!("{RDF_NS}nil")),
    ];

    let roots = collect_named_shape_roots(shapes_idx);
    let mut provenance: BTreeMap<Term, Term> =
        roots.iter().map(|r| (r.clone(), r.clone())).collect();
    for root in &roots {
        let mut visited: BTreeSet<Term> = BTreeSet::from([root.clone()]);
        let mut queue: VecDeque<Term> = VecDeque::from([root.clone()]);
        while let Some(cur) = queue.pop_front() {
            provenance
                .entry(cur.clone())
                .or_insert_with(|| root.clone());
            let children =
                expand_shape_children(shapes_idx, &cur, &direct_preds, &list_preds, &list_terms);
            for child in children {
                if child != *root && roots.contains(&child) {
                    continue;
                }
                if visited.insert(child.clone()) {
                    queue.push_back(child);
                }
            }
        }
    }
    provenance
}

/// Maximum UTF-8 byte length for a sanitized `sh:message` (4 KiB).
pub const MAX_MESSAGE_BYTES: usize = 4096;

fn skip_ansi_csi(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    chars.next();
    while let Some(&c) = chars.peek() {
        let b = c as u32;
        if (0x20..=0x3F).contains(&b) {
            chars.next();
            continue;
        }
        if (0x40..=0x7E).contains(&b) {
            chars.next();
        }
        break;
    }
}

fn skip_ansi_osc(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    chars.next();
    while let Some(c) = chars.next() {
        if c == '\x07' {
            break;
        }
        if c == '\x1b' && chars.peek() == Some(&'\\') {
            chars.next();
            break;
        }
    }
}

fn skip_ansi_escape(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    match chars.peek().copied() {
        Some('[') => skip_ansi_csi(chars),
        Some(']') => skip_ansi_osc(chars),
        Some(c) if ('@'..='_').contains(&c) => {
            chars.next();
        }
        _ => {}
    }
}

/// Strip ANSI CSI/OSC escape sequences and C0/C1 control characters from `raw`,
/// normalizing `\r`/`\n`/`\t` to single spaces and capping output at [`MAX_MESSAGE_BYTES`]
/// on a valid UTF-8 character boundary.
#[must_use]
pub fn sanitize_message(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_MESSAGE_BYTES));
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            skip_ansi_escape(&mut chars);
        } else if matches!(ch, '\r' | '\n' | '\t') {
            out.push(' ');
        } else if !ch.is_control() {
            out.push(ch);
        }
    }
    if out.len() > MAX_MESSAGE_BYTES {
        let mut cut = MAX_MESSAGE_BYTES - 3;
        while cut > 0 && !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
        out.push_str("...");
    }
    out
}

/// Deterministic human-readable message for a [`ValidationResult`]: returns its sanitized
/// explicit `sh:message` when non-empty, otherwise synthesizes a concise description naming the
/// constraint component, path (if present), and offending value (if present).
#[must_use]
pub fn default_violation_message(r: &ValidationResult) -> String {
    if let Some(msg) = r.message.as_deref().filter(|m| !m.is_empty()) {
        return sanitize_message(msg);
    }
    let comp = r
        .source_constraint_component
        .strip_prefix(SHACL_NS)
        .unwrap_or(&r.source_constraint_component);
    let mut out = format!("violated {comp}");
    if let Some(path) = &r.result_path {
        let _ = write!(out, " on path {path}");
    }
    if let Some(val) = &r.value {
        let _ = write!(out, " (value {val})");
    }
    sanitize_message(&out)
}

#[cfg(test)]
#[path = "shacl_report_tests.rs"]
mod tests;
