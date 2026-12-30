//! PVSHACL-001 B3a — W3C SHACL 1.0 §3.6 `sh:ValidationReport` model and deterministic serializers.

use crate::ontology::index::RDF_NS;
use crate::ontology::rdf::{escape_literal, Term, RDF_TYPE, XSD_STRING};
use crate::ontology::shacl_known::SH_NS as SHACL_NS;
use crate::ontology::shapes::XSD_NS;
use std::collections::BTreeSet;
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
    /// `sh:detail`: nested validation results explaining composite constraint failures.
    pub details: Vec<ValidationResult>,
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
    format!("<{iri}>")
}
fn ttl_term(term: &Term) -> String {
    match term {
        Term::Blank(id) => format!("_:b{id}"),
        Term::Iri(s) => ttl_iri(s),
        Term::Literal {
            value,
            lang: Some(tag),
            ..
        } => format!("\"{}\"@{tag}", escape_literal(value)),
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
fn emit_ntriples_result(lines: &mut BTreeSet<String>, node_id: &str, r: &ValidationResult) {
    lines.insert(format!(
        "{node_id} <{RDF_TYPE}> <{SHACL_NS}ValidationResult> ."
    ));
    for (pred, obj) in result_fields(r) {
        lines.insert(format!("{node_id} <{SHACL_NS}{pred}> {obj} ."));
    }
    for (j, d) in r.details.iter().enumerate() {
        let child = format!("{node_id}_d{j}");
        lines.insert(format!("{node_id} <{SHACL_NS}detail> {child} ."));
        emit_ntriples_result(lines, &child, d);
    }
}

fn emit_turtle_result(out: &mut String, node_id: &str, r: &ValidationResult) {
    let fields = result_fields(r);
    let _ = writeln!(out, "\n{node_id} a sh:ValidationResult ;");
    let has_details = !r.details.is_empty();
    for (idx, (pred, obj)) in fields.iter().enumerate() {
        let sep = if idx + 1 == fields.len() && !has_details {
            "."
        } else {
            ";"
        };
        let _ = writeln!(out, "    sh:{pred} {} {sep}", ttl_term(obj));
    }
    if has_details {
        let refs = (0..r.details.len())
            .map(|j| format!("{node_id}_d{j}"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "    sh:detail {refs} .");
        for (j, d) in r.details.iter().enumerate() {
            emit_turtle_result(out, &format!("{node_id}_d{j}"), d);
        }
    }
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
            emit_ntriples_result(&mut lines, &v, r);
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
            emit_turtle_result(&mut out, &format!("_:v{i}"), r);
        }
        out
    }
    /// Serialize as deterministic JSON with `conforms`, `exit_code`, and sorted `results`.
    #[must_use]
    pub fn to_json(&self) -> String {
        #[derive(serde::Serialize)]
        struct JsonResult {
            focus_node: String,
            result_path: Option<String>,
            value: Option<String>,
            source_shape: String,
            source_constraint_component: String,
            severity: &'static str,
            message: Option<String>,
            #[serde(skip_serializing_if = "Vec::is_empty")]
            details: Vec<JsonResult>,
        }
        fn to_json_result(r: &ValidationResult) -> JsonResult {
            JsonResult {
                focus_node: r.focus_node.to_string(),
                result_path: r.result_path.as_ref().map(ToString::to_string),
                value: r.value.as_ref().map(ToString::to_string),
                source_shape: r.source_shape.to_string(),
                source_constraint_component: r.source_constraint_component.clone(),
                severity: r.severity.iri(),
                message: r.message.clone(),
                details: r.details.iter().map(to_json_result).collect(),
            }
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
            .map(to_json_result)
            .collect();
        let report = JsonReport {
            conforms: self.conforms(),
            exit_code: self.exit_code(false),
            results,
        };
        serde_json::to_string_pretty(&report).unwrap_or_default()
    }
}

#[cfg(test)]
#[path = "shacl_report_tests.rs"]
mod tests;
