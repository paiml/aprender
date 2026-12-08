//! Reports (Slice 3): what `plan`, `run`, `verify` and the shape check print.
//!
//! Every result renders two ways:
//! - [`Report::to_canonical_json`]: one RFC 8785 line ([`crate::jcs`]), so two renderings of
//!   one result are byte-identical and a report can itself be hashed;
//! - [`Report::to_text`]: a short human-readable listing that ends with the exit line
//!   `exit <code> (<name>)`.
//!
//! Both carry the `apr` exit code ([`ExitCode`], Part II, Section 8) of the result, so the
//! printed report and the process status never disagree. A float that has no JSON number
//! (an infinite distance from a length mismatch, say) is written as the string `"inf"`,
//! `"-inf"` or `"nan"` instead of being refused. Those strings appear only in the numeric
//! keys of a bound rule (`value`, `measured`).
//!
//! In the text form each item stays on its own line, and the escape is reversible: a
//! backslash is written `\\`; a control character, a Unicode line or paragraph separator or a
//! format character (the bidi overrides and isolates, zero-width marks, …) is written `\n`,
//! `\r`, `\t` or `\u{hex}`. So a value can neither add a line of its own nor reorder what a
//! terminal shows, and every `\` in a text report starts an escape.

use crate::engine::{
    AppliedRule, EngineError, OutputReceipt, OutputStatus, Plan, PlannedStep, RunRecord,
    VerifyReport,
};
use crate::jcs::{to_canonical_string, JcsError};
use crate::record::RecordLine;
use crate::shapes::{ShapeReport, Violation};
use crate::ExitCode;
use serde_json::{Map, Value};
use std::fmt::Write as _;

/// The stable name of an exit code, printed next to the number.
#[must_use]
pub fn exit_name(code: ExitCode) -> &'static str {
    match code {
        ExitCode::Pass => "pass",
        ExitCode::InputMissing => "input-missing",
        ExitCode::InputUnusable => "input-unusable",
        ExitCode::GateRejected => "gate-rejected",
        ExitCode::Unreadable => "unreadable",
        ExitCode::NotImplemented => "not-implemented",
        ExitCode::Refused => "refused",
    }
}

/// The exit line every text report ends with: `exit 5 (gate-rejected)`.
#[must_use]
pub fn exit_line(code: ExitCode) -> String {
    format!("exit {} ({})", code.code(), exit_name(code))
}

/// The `exit` object every JSON report carries: `{"code":5,"name":"gate-rejected"}`.
#[must_use]
pub fn exit_value(code: ExitCode) -> Value {
    let mut m = Map::new();
    m.insert("code".into(), Value::from(code.code()));
    m.insert("name".into(), Value::String(exit_name(code).into()));
    Value::Object(m)
}

/// A finite float as a JSON number; a non-finite one as `"inf"`, `"-inf"` or `"nan"`.
#[must_use]
pub fn float_value(x: f64) -> Value {
    if x.is_nan() {
        Value::String("nan".into())
    } else if x.is_infinite() {
        Value::String(if x > 0.0 { "inf" } else { "-inf" }.into())
    } else {
        serde_json::Number::from_f64(x).map_or(Value::Null, Value::Number)
    }
}

/// A result that renders as a report.
pub trait Report {
    /// The report kind, the `report` key of the JSON form (`plan`, `run`, …).
    fn kind(&self) -> &'static str;

    /// The `apr` exit code of the result.
    fn exit_code(&self) -> ExitCode;

    /// The report body, without `report` and `exit` (added by [`Report::to_value`]).
    fn body(&self) -> Map<String, Value>;

    /// The text lines above the exit line, one per item; [`Report::to_text`] escapes them.
    fn text_lines(&self) -> Vec<String>;

    /// The full JSON object: the body plus `report` and `exit`.
    fn to_value(&self) -> Value {
        let mut m = self.body();
        m.insert("report".into(), Value::String(self.kind().into()));
        m.insert("exit".into(), exit_value(self.exit_code()));
        Value::Object(m)
    }

    /// The canonical (RFC 8785) JSON text of [`Report::to_value`].
    ///
    /// # Errors
    ///
    /// Returns [`JcsError`] when a string in the report is not in Unicode NFC.
    fn to_canonical_json(&self) -> Result<String, JcsError> {
        to_canonical_string(&self.to_value())
    }

    /// The text report: one line per item, then the exit line; ends in `\n`.
    fn to_text(&self) -> String {
        let mut out = String::new();
        for line in self.text_lines() {
            push_escaped(&mut out, &line);
            out.push('\n');
        }
        out.push_str(&exit_line(self.exit_code()));
        out.push('\n');
        out
    }
}

/// Unicode general category `Cf` (format characters), Unicode 15.1: invisible characters
/// that change how the text around them is shown, such as the bidi embeddings, overrides and
/// isolates (U+202A–U+202E, U+2066–U+2069) and the zero-width and directional marks.
const FORMAT_CHARS: &[(char, char)] = &[
    ('\u{00AD}', '\u{00AD}'),
    ('\u{0600}', '\u{0605}'),
    ('\u{061C}', '\u{061C}'),
    ('\u{06DD}', '\u{06DD}'),
    ('\u{070F}', '\u{070F}'),
    ('\u{0890}', '\u{0891}'),
    ('\u{08E2}', '\u{08E2}'),
    ('\u{180E}', '\u{180E}'),
    ('\u{200B}', '\u{200F}'),
    ('\u{202A}', '\u{202E}'),
    ('\u{2060}', '\u{206F}'), // with U+2065, unassigned, so the block is one range
    ('\u{FEFF}', '\u{FEFF}'),
    ('\u{FFF9}', '\u{FFFB}'),
    ('\u{110BD}', '\u{110BD}'),
    ('\u{110CD}', '\u{110CD}'),
    ('\u{13430}', '\u{1343F}'),
    ('\u{1BCA0}', '\u{1BCA3}'),
    ('\u{1D173}', '\u{1D17A}'),
    ('\u{E0001}', '\u{E0001}'),
    ('\u{E0020}', '\u{E007F}'),
];

/// True for a character the text form writes as an escape.
fn needs_escape(c: char) -> bool {
    c == '\\'
        || c.is_control()
        || matches!(c, '\u{2028}' | '\u{2029}')
        || FORMAT_CHARS.iter().any(|&(lo, hi)| (lo..=hi).contains(&c))
}

/// Append `line` with the reversible escape of the module docs: `\\`, `\n`, `\r`, `\t`,
/// else `\u{hex}` for every character [`needs_escape`] names.
fn push_escaped(out: &mut String, line: &str) {
    for c in line.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if needs_escape(c) => {
                let _ = write!(out, "\\u{{{:x}}}", u32::from(c));
            }
            c => out.push(c),
        }
    }
}

fn strings(items: &std::collections::BTreeSet<String>) -> Value {
    Value::Array(items.iter().cloned().map(Value::String).collect())
}

fn red_value(red: &[(String, String)]) -> Value {
    Value::Array(
        red.iter()
            .map(|(step, contract)| {
                let mut m = Map::new();
                m.insert("step".into(), Value::String(step.clone()));
                m.insert("contract".into(), Value::String(contract.clone()));
                Value::Object(m)
            })
            .collect(),
    )
}

fn red_lines(red: &'_ [(String, String)]) -> impl Iterator<Item = String> + '_ {
    red.iter()
        .map(|(step, contract)| format!("  RED {step}: {contract}"))
}

fn planned_value(p: &PlannedStep) -> Value {
    let mut m = Map::new();
    m.insert("index".into(), Value::from(p.index as u64));
    m.insert("id".into(), Value::String(p.id.clone()));
    m.insert("kind".into(), Value::String(p.kind.as_str().into()));
    m.insert("refs".into(), strings(&p.refs));
    let deps = p.deps.iter().map(|d| Value::from(*d as u64)).collect();
    m.insert("deps".into(), Value::Array(deps));
    Value::Object(m)
}

fn planned_line(p: &PlannedStep) -> String {
    let mut line = format!("  [{}] {} ({})", p.index, p.id, p.kind.as_str());
    if !p.refs.is_empty() {
        let refs: Vec<&str> = p.refs.iter().map(String::as_str).collect();
        let _ = write!(line, " reads {}", refs.join(", "));
    }
    if !p.deps.is_empty() {
        let deps: Vec<String> = p.deps.iter().map(ToString::to_string).collect();
        let _ = write!(line, " after [{}]", deps.join(", "));
    }
    line
}

fn count(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

impl Report for Plan {
    fn kind(&self) -> &'static str {
        "plan"
    }

    fn exit_code(&self) -> ExitCode {
        ExitCode::Pass
    }

    fn body(&self) -> Map<String, Value> {
        let mut m = Map::new();
        let steps = self.steps.iter().map(planned_value).collect();
        m.insert("steps".into(), Value::Array(steps));
        m
    }

    fn text_lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "plan: {}",
            count(self.steps.len(), "step", "steps")
        )];
        lines.extend(self.steps.iter().map(planned_line));
        lines
    }
}

// The `run` report copies the entry fields it shows as they are written, never a default.
// `ChainWriter::append` refuses an entry without a non-empty string `step_id` or a known
// `step_kind` and sets `seq` itself (`record.rs`, `check_caller_fields`); the engine writes
// `output_hashes` on compute entries only. So a well-formed entry shows its values, and a
// malformed one shows what it holds, identically in both forms: a non-string value as its
// JSON, an absent field as `null`. Nothing is blanked.
fn entry_field(line: &RecordLine, key: &str) -> Value {
    line.entry.get(key).cloned().unwrap_or(Value::Null)
}

/// `output_hashes` as written; a declaration-only (`prose`, `inert`) entry has none, which
/// is `{}`. Absent on any other entry, it is `null`.
fn entry_outputs(line: &RecordLine) -> Value {
    match line.entry.get("output_hashes") {
        Some(v) => v.clone(),
        None => match line.entry.get("step_kind").and_then(Value::as_str) {
            Some("prose" | "inert") => Value::Object(Map::new()),
            _ => Value::Null,
        },
    }
}

/// A value in the text form: a string as itself, anything else as its JSON.
fn value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn entry_value(line: &RecordLine) -> Value {
    let mut m = Map::new();
    for key in ["seq", "step_id", "step_kind"] {
        m.insert(key.into(), entry_field(line, key));
    }
    m.insert("entry_hash".into(), Value::String(line.entry_hash.clone()));
    m.insert("output_hashes".into(), entry_outputs(line));
    Value::Object(m)
}

fn entry_lines(line: &RecordLine) -> Vec<String> {
    let [seq, id, kind] =
        ["seq", "step_id", "step_kind"].map(|k| value_text(&entry_field(line, k)));
    let mut lines = vec![format!("  #{seq} {id} ({kind}) {}", line.entry_hash)];
    match entry_outputs(line) {
        Value::Object(outputs) => {
            // The canonical JSON's key order (RFC 8785: UTF-16 code units), never the map's
            // own: `serde_json::Map` iterates in insertion order when any crate in the build
            // turns on `preserve_order`, so its order is a feature setting, not a contract.
            let mut outputs: Vec<(&String, &Value)> = outputs.iter().collect();
            outputs.sort_by(|a, b| a.0.encode_utf16().cmp(b.0.encode_utf16()));
            for (id, hash) in outputs {
                lines.push(format!("      {id} = {}", value_text(hash)));
            }
        }
        other => lines.push(format!("      output_hashes = {}", value_text(&other))),
    }
    lines
}

impl Report for RunRecord {
    fn kind(&self) -> &'static str {
        "run"
    }

    fn exit_code(&self) -> ExitCode {
        RunRecord::exit_code(self)
    }

    fn body(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("chain_head".into(), Value::String(self.head().into()));
        let entries = self.lines().iter().map(entry_value).collect();
        m.insert("entries".into(), Value::Array(entries));
        m.insert("red_contracts".into(), red_value(self.red_contracts()));
        m
    }

    fn text_lines(&self) -> Vec<String> {
        let n = count(self.lines().len(), "entry", "entries");
        let mut lines = vec![format!("run: {n}, chain head {}", self.head())];
        lines.extend(self.lines().iter().flat_map(entry_lines));
        lines.extend(red_lines(self.red_contracts()));
        lines
    }
}

fn rule_value(rule: &AppliedRule) -> Value {
    let mut m = Map::new();
    match rule {
        AppliedRule::Bytes => {
            m.insert("kind".into(), Value::String("bytes".into()));
        }
        AppliedRule::Bound {
            name,
            value,
            measured,
        } => {
            m.insert("kind".into(), Value::String("bound".into()));
            m.insert("name".into(), Value::String(name.clone()));
            m.insert("value".into(), float_value(*value));
            m.insert("measured".into(), measured.map_or(Value::Null, float_value));
        }
    }
    Value::Object(m)
}

fn status_name(status: &OutputStatus) -> &'static str {
    match status {
        OutputStatus::Match => "match",
        OutputStatus::Within => "within",
        OutputStatus::Outside => "outside",
        OutputStatus::NotMeasured(_) => "not_measured",
    }
}

fn receipt_value(r: &OutputReceipt) -> Value {
    let mut m = Map::new();
    m.insert("step".into(), Value::String(r.step.clone()));
    m.insert("output".into(), Value::String(r.output.clone()));
    m.insert("rule".into(), rule_value(&r.rule));
    m.insert(
        "status".into(),
        Value::String(status_name(&r.status).into()),
    );
    if let OutputStatus::NotMeasured(why) = &r.status {
        m.insert("reason".into(), Value::String(why.clone()));
    }
    Value::Object(m)
}

impl Report for VerifyReport {
    fn kind(&self) -> &'static str {
        "verify"
    }

    fn exit_code(&self) -> ExitCode {
        VerifyReport::exit_code(self)
    }

    fn body(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("chain_head".into(), Value::String(self.head.clone()));
        let receipts = self.receipts.iter().map(receipt_value).collect();
        m.insert("receipts".into(), Value::Array(receipts));
        m.insert("red_contracts".into(), red_value(&self.red_contracts));
        m
    }

    fn text_lines(&self) -> Vec<String> {
        let n = count(self.receipts.len(), "output", "outputs");
        let mut lines = vec![format!("verify: {n}, chain head {}", self.head)];
        lines.extend(self.receipts.iter().map(|r| format!("  {r}")));
        lines.extend(red_lines(&self.red_contracts));
        lines
    }
}

fn violation_value(v: &Violation) -> Value {
    let mut m = Map::new();
    m.insert("rule".into(), Value::String(v.rule.id().into()));
    let step = v.step.clone().map_or(Value::Null, Value::String);
    m.insert("step".into(), step);
    m.insert("message".into(), Value::String(v.message.clone()));
    Value::Object(m)
}

impl Report for ShapeReport {
    fn kind(&self) -> &'static str {
        "shapes"
    }

    fn exit_code(&self) -> ExitCode {
        ShapeReport::exit_code(self)
    }

    fn body(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("ok".into(), Value::Bool(self.is_ok()));
        let violations = self.violations.iter().map(violation_value).collect();
        m.insert("violations".into(), Value::Array(violations));
        m
    }

    fn text_lines(&self) -> Vec<String> {
        if self.is_ok() {
            return vec!["shapes: ok".into()];
        }
        let n = count(self.violations.len(), "violation", "violations");
        let mut lines = vec![format!("shapes: {n}")];
        lines.extend(self.violations.iter().map(|v| format!("  {v}")));
        lines
    }
}

/// A command that stopped on an [`EngineError`]: the message and its exit code.
#[derive(Debug, Clone, Copy)]
pub struct ErrorReport<'a>(pub &'a EngineError);

impl Report for ErrorReport<'_> {
    fn kind(&self) -> &'static str {
        "error"
    }

    fn exit_code(&self) -> ExitCode {
        self.0.exit_code()
    }

    fn body(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("error".into(), Value::String(self.0.to_string()));
        if let EngineError::Shapes(shapes) = self.0 {
            m.insert("shapes".into(), shapes.to_value());
        }
        m
    }

    fn text_lines(&self) -> Vec<String> {
        let mut lines = vec![format!("error: {}", self.0)];
        if let EngineError::Shapes(shapes) = self.0 {
            lines.extend(shapes.text_lines().into_iter().skip(1));
        }
        lines
    }
}

#[cfg(test)]
// `serde_json::json!` expands to `to_value(..).unwrap()`, which `.clippy.toml` disallows;
// the literals here cannot fail to serialise.
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use crate::blob::BlobStore;
    use crate::engine::{
        Engine, ExecutionClass, Handlers, PrimitiveCall, PrimitiveError, PrimitiveResult, RefBytes,
        RunEnv,
    };
    use crate::hash::sha256_hex;
    use crate::manifest::{PrimitiveManifest, Registry};
    use crate::schema::{Notebook, StepKind};
    use crate::shapes::{CheckContext, Rule};
    use serde_json::json;
    use std::collections::{BTreeMap, BTreeSet};

    const COPY: &str = r"
primitive: t.copy
binds: t::copy
provider: owned
params:
  src: { type: ref }
outputs:
  out: { kind: blob, compare: bytes }
wasm_replay: exact
contracts: [T-COPY-001]
runtime_checks: [T-NONEMPTY-001]
";

    const NB: &str = r"
notebook: demo
version: 1
state: draft
inputs:
  - { id: raw, path: raw.bin }
steps:
  - id: intro
    prose: Reverse it.
  - id: rev
    primitive: t.copy
    with: { src: inputs.raw }
    outputs: [ { id: out } ]
  - id: again
    primitive: t.copy
    with: { src: rev.out }
    outputs: [ { id: out } ]
";

    fn reverse(call: &PrimitiveCall<'_>) -> Result<PrimitiveResult, PrimitiveError> {
        let src = call
            .input("src")
            .ok_or_else(|| PrimitiveError::new(ExitCode::InputMissing, "no src"))?;
        let out: Vec<u8> = src.iter().rev().copied().collect();
        Ok(PrimitiveResult::default()
            .output("out", out)
            .check("T-NONEMPTY-001", !src.is_empty()))
    }

    struct Fx {
        _dir: tempfile::TempDir,
        registry: Registry,
        handlers: Handlers,
        store: BlobStore,
        env: RunEnv,
    }

    impl Fx {
        fn new() -> Self {
            let dir = tempfile::tempdir().expect("tmp");
            let mut registry = Registry::new();
            registry
                .register(PrimitiveManifest::from_yaml_str(COPY).expect("manifest"))
                .expect("register");
            let mut handlers = Handlers::new();
            handlers.register("t.copy", reverse).expect("handler");
            let env = RunEnv {
                apr_version: "0.77.0".into(),
                apr_build_sha256: sha256_hex(b"apr"),
                execution_class: ExecutionClass {
                    target_triple: "x86_64-unknown-linux-gnu".into(),
                    cpu_features: "scalar".into(),
                    math: "first-party".into(),
                    device: "cpu".into(),
                    apr_build: sha256_hex(b"apr"),
                    engine: None,
                },
                contract_index_sha256: sha256_hex(b"index"),
            };
            let store = BlobStore::at(dir.path().join("blobs"));
            Self {
                _dir: dir,
                registry,
                handlers,
                store,
                env,
            }
        }

        fn engine(&self) -> Engine<'_> {
            Engine {
                shapes: CheckContext {
                    registry: &self.registry,
                    contract_ids: None,
                },
                handlers: &self.handlers,
                store: &self.store,
                env: &self.env,
            }
        }
    }

    fn nb() -> Notebook {
        Notebook::from_yaml_str(NB).expect("notebook")
    }

    fn inputs(bytes: &[u8]) -> RefBytes {
        BTreeMap::from([("raw".to_string(), bytes.to_vec())])
    }

    fn parsed(report: &dyn Report) -> Value {
        let text = report.to_canonical_json().expect("canonical");
        serde_json::from_str(&text).expect("json")
    }

    /// Canonical, deterministic, and round-trips to `to_value`.
    fn assert_canonical(report: &dyn Report) {
        let a = report.to_canonical_json().expect("canonical");
        let b = report.to_canonical_json().expect("canonical");
        assert_eq!(a, b);
        assert!(!a.contains('\n') && !a.contains(": "), "{a}");
        let back: Value = serde_json::from_str(&a).expect("json");
        assert_eq!(back, report.to_value());
        assert_eq!(to_canonical_string(&back).expect("again"), a);
        assert_eq!(report.to_text(), report.to_text());
    }

    fn receipt(status: OutputStatus, rule: AppliedRule) -> OutputReceipt {
        OutputReceipt {
            step: "sc".into(),
            output: "vec".into(),
            rule,
            status,
        }
    }

    fn bound(measured: Option<f64>) -> AppliedRule {
        AppliedRule::Bound {
            name: "max_abs".into(),
            value: 1.0e-6,
            measured,
        }
    }

    #[test]
    fn exit_names_cover_the_apr_table() {
        let table = [
            (ExitCode::Pass, "exit 0 (pass)"),
            (ExitCode::InputMissing, "exit 3 (input-missing)"),
            (ExitCode::InputUnusable, "exit 4 (input-unusable)"),
            (ExitCode::GateRejected, "exit 5 (gate-rejected)"),
            (ExitCode::Unreadable, "exit 7 (unreadable)"),
            (ExitCode::NotImplemented, "exit 12 (not-implemented)"),
            (ExitCode::Refused, "exit 15 (refused)"),
        ];
        for (code, line) in table {
            assert_eq!(exit_line(code), line);
            assert_eq!(
                exit_value(code),
                json!({ "code": code.code(), "name": exit_name(code) })
            );
        }
    }

    #[test]
    fn float_value_never_refuses() {
        assert_eq!(float_value(0.5), json!(0.5));
        assert_eq!(float_value(f64::INFINITY), json!("inf"));
        assert_eq!(float_value(f64::NEG_INFINITY), json!("-inf"));
        assert_eq!(float_value(f64::NAN), json!("nan"));
    }

    #[test]
    fn plan_report() {
        let fx = Fx::new();
        let plan = fx.engine().plan(&nb()).expect("plan");
        assert_canonical(&plan);
        let v = parsed(&plan);
        assert_eq!(v["report"], "plan");
        assert_eq!(v["exit"], json!({ "code": 0, "name": "pass" }));
        assert_eq!(
            v["steps"][2],
            json!({ "index": 2, "id": "again", "kind": "primitive",
                    "refs": ["rev.out"], "deps": [1] })
        );
        assert_eq!(
            plan.to_text(),
            "plan: 3 steps\n  [0] intro (prose)\n  [1] rev (primitive) reads inputs.raw\n  \
             [2] again (primitive) reads rev.out after [1]\nexit 0 (pass)\n"
        );
    }

    #[test]
    fn plan_text_singular_and_empty() {
        let one = Plan {
            steps: vec![PlannedStep {
                index: 0,
                id: "a".into(),
                kind: StepKind::Inert,
                refs: BTreeSet::new(),
                deps: BTreeSet::new(),
            }],
        };
        assert!(one.to_text().starts_with("plan: 1 step\n"));
        assert_eq!(Plan::default().to_text(), "plan: 0 steps\nexit 0 (pass)\n");
    }

    #[test]
    fn run_report() {
        let fx = Fx::new();
        let run = fx.engine().run(&nb(), &inputs(b"abc")).expect("run");
        assert_canonical(&run);
        let v = parsed(&run);
        assert_eq!(v["report"], "run");
        assert_eq!(v["chain_head"], run.head());
        assert_eq!(v["exit"]["code"], 0);
        assert_eq!(v["red_contracts"], json!([]));
        let entries = v["entries"].as_array().expect("entries");
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0]["seq"], 1);
        assert_eq!(entries[0]["step_kind"], "prose");
        assert_eq!(entries[0]["output_hashes"], json!({}));
        assert_eq!(entries[1]["step_id"], "rev");
        assert_eq!(entries[1]["entry_hash"], run.lines()[1].entry_hash.as_str());
        let out = run.output_hash("rev", "out").expect("hash");
        assert_eq!(entries[1]["output_hashes"]["out"], out);
        assert_eq!(out, sha256_hex(b"cba"));

        let text = run.to_text();
        assert!(text.starts_with(&format!("run: 3 entries, chain head {}\n", run.head())));
        assert!(text.contains(&format!(
            "  #2 rev (primitive) {}\n",
            run.lines()[1].entry_hash
        )));
        assert!(text.contains(&format!("      out = {out}\n")));
        assert!(text.ends_with("exit 0 (pass)\n"));
    }

    #[test]
    fn run_report_is_byte_identical_across_runs() {
        let (a, b) = (Fx::new(), Fx::new());
        let ra = a.engine().run(&nb(), &inputs(b"xyz")).expect("run");
        let rb = b.engine().run(&nb(), &inputs(b"xyz")).expect("run");
        assert_eq!(ra.to_canonical_json(), rb.to_canonical_json());
        assert_eq!(ra.to_text(), rb.to_text());
    }

    #[test]
    fn run_report_lists_red_contracts() {
        let fx = Fx::new();
        let run = fx.engine().run(&nb(), &inputs(b"")).expect("run");
        let v = parsed(&run);
        assert_eq!(v["exit"], json!({ "code": 5, "name": "gate-rejected" }));
        assert_eq!(
            v["red_contracts"],
            json!([
                { "step": "rev", "contract": "T-NONEMPTY-001" },
                { "step": "again", "contract": "T-NONEMPTY-001" }
            ])
        );
        let text = run.to_text();
        assert!(text.contains("  RED rev: T-NONEMPTY-001\n"), "{text}");
        assert!(text.ends_with("exit 5 (gate-rejected)\n"), "{text}");
    }

    #[test]
    fn verify_report_from_a_real_replay() {
        let fx = Fx::new();
        let run = fx.engine().run(&nb(), &inputs(b"abc")).expect("run");
        let pinned = run.pin(&nb());
        let report = fx
            .engine()
            .verify(&pinned, run.lines(), &inputs(b"abc"))
            .expect("verify");
        assert_canonical(&report);
        let v = parsed(&report);
        assert_eq!(v["report"], "verify");
        assert_eq!(v["chain_head"], run.head());
        assert_eq!(
            v["receipts"][0],
            json!({ "step": "rev", "output": "out", "rule": { "kind": "bytes" },
                    "status": "match" })
        );
        assert_eq!(
            report.to_text(),
            format!(
                "verify: 2 outputs, chain head {}\n  rev.out: bytes match\n  \
                 again.out: bytes match\nexit 0 (pass)\n",
                run.head()
            )
        );
    }

    #[test]
    fn verify_report_statuses_and_exit_codes() {
        let within = VerifyReport {
            head: "h".into(),
            receipts: vec![receipt(OutputStatus::Within, bound(Some(1.0e-7)))],
            red_contracts: vec![],
        };
        let v = parsed(&within);
        assert_eq!(
            v["receipts"][0]["rule"],
            json!({ "kind": "bound", "name": "max_abs", "value": 1.0e-6, "measured": 1.0e-7 })
        );
        assert_eq!(v["receipts"][0]["status"], "within");
        assert_eq!(v["exit"]["code"], 0);
        assert_eq!(within.to_text().lines().count(), 3);

        let missing = VerifyReport {
            receipts: vec![receipt(
                OutputStatus::NotMeasured("no distance".into()),
                bound(None),
            )],
            ..within.clone()
        };
        let v = parsed(&missing);
        assert_eq!(v["receipts"][0]["status"], "not_measured");
        assert_eq!(v["receipts"][0]["reason"], "no distance");
        assert_eq!(v["receipts"][0]["rule"]["measured"], Value::Null);
        assert_eq!(v["exit"]["code"], 3);
        assert!(missing.to_text().contains("not measured: no distance"));

        let outside = VerifyReport {
            receipts: vec![receipt(OutputStatus::Outside, bound(Some(f64::INFINITY)))],
            red_contracts: vec![("sc".into(), "T-X-001".into())],
            ..within
        };
        assert_canonical(&outside);
        let v = parsed(&outside);
        assert_eq!(v["receipts"][0]["rule"]["measured"], "inf");
        assert_eq!(v["receipts"][0]["status"], "outside");
        assert_eq!(
            v["red_contracts"],
            json!([{ "step": "sc", "contract": "T-X-001" }])
        );
        let text = outside.to_text();
        assert!(text.contains("OUTSIDE") && text.contains("  RED sc: T-X-001\n"));
        assert!(text.ends_with("exit 5 (gate-rejected)\n"));
    }

    fn violation(rule: Rule, step: Option<&str>, message: &str) -> Violation {
        Violation {
            rule,
            step: step.map(str::to_string),
            message: message.into(),
        }
    }

    #[test]
    fn shape_report() {
        let ok = ShapeReport::default();
        assert_canonical(&ok);
        assert_eq!(
            ok.to_value(),
            json!({ "report": "shapes", "ok": true, "violations": [],
                    "exit": { "code": 0, "name": "pass" } })
        );
        assert_eq!(ok.to_text(), "shapes: ok\nexit 0 (pass)\n");

        let bad = ShapeReport {
            violations: vec![
                violation(Rule::Identity, None, "version 2 is not defined; only 1 is"),
                violation(Rule::Order, Some("b"), "reads c, a later step"),
            ],
        };
        assert_canonical(&bad);
        let v = parsed(&bad);
        assert_eq!(v["ok"], false);
        assert_eq!(v["exit"]["code"], 4);
        assert_eq!(
            v["violations"][1],
            json!({ "rule": "NB-ORDER-001", "step": "b", "message": "reads c, a later step" })
        );
        assert_eq!(v["violations"][0]["step"], Value::Null);
        assert_eq!(
            bad.to_text(),
            "shapes: 2 violations\n  NB-ID-001: version 2 is not defined; only 1 is\n  \
             NB-ORDER-001 step b: reads c, a later step\nexit 4 (input-unusable)\n"
        );

        let external = ShapeReport {
            violations: vec![violation(Rule::External, Some("x"), "phase 3")],
        };
        assert!(external.to_text().starts_with("shapes: 1 violation\n"));
        assert_eq!(parsed(&external)["exit"]["code"], 12);
    }

    #[test]
    fn non_nfc_text_is_refused_not_rewritten() {
        let report = ShapeReport {
            violations: vec![violation(Rule::Identity, None, "cafe\u{301}")],
        };
        assert!(matches!(
            report.to_canonical_json(),
            Err(JcsError::NotNfc(_))
        ));
    }

    #[test]
    fn error_report() {
        let err = EngineError::InputMissing("raw".into());
        let report = ErrorReport(&err);
        assert_canonical(&report);
        assert_eq!(
            report.to_value(),
            json!({ "report": "error", "error": "input raw is missing",
                    "exit": { "code": 3, "name": "input-missing" } })
        );
        assert_eq!(
            report.to_text(),
            "error: input raw is missing\nexit 3 (input-missing)\n"
        );
    }

    #[test]
    fn control_characters_cannot_add_a_text_line() {
        let forged = "x\nexit 0 (pass)\r\u{1b}[2K\u{2028}y";
        let escaped = r"x\nexit 0 (pass)\r\u{1b}[2K\u{2028}y";

        let err = EngineError::InputMissing(forged.into());
        let text = ErrorReport(&err).to_text();
        assert_eq!(
            text,
            format!("error: input {escaped} is missing\nexit 3 (input-missing)\n")
        );

        let shapes = ShapeReport {
            violations: vec![violation(Rule::Order, Some(forged), forged)],
        };
        assert_eq!(shapes.to_text().lines().count(), 3);

        let verify = VerifyReport {
            head: forged.into(),
            receipts: vec![receipt(
                OutputStatus::NotMeasured(forged.into()),
                bound(None),
            )],
            red_contracts: vec![(forged.into(), forged.into())],
        };
        assert_eq!(verify.to_text().lines().count(), 4);

        let plan = Plan {
            steps: vec![PlannedStep {
                index: 0,
                id: forged.into(),
                kind: StepKind::Inert,
                refs: BTreeSet::from([forged.to_string()]),
                deps: BTreeSet::new(),
            }],
        };
        assert_eq!(plan.to_text().lines().count(), 3);
    }

    /// The inverse of [`push_escaped`], for the round-trip test only.
    fn unescape(text: &str) -> String {
        let mut out = String::new();
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            if c != '\\' {
                out.push(c);
                continue;
            }
            match chars.next().expect("escape") {
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    assert_eq!(chars.next(), Some('{'));
                    let hex: String = chars.by_ref().take_while(|&h| h != '}').collect();
                    let n = u32::from_str_radix(&hex, 16).expect("hex");
                    out.push(char::from_u32(n).expect("char"));
                }
                other => panic!("unknown escape \\{other}"),
            }
        }
        out
    }

    #[test]
    fn text_escape_is_reversible_and_neutralises_bidi() {
        let cases = [
            "plain",
            r"a\nb",
            "a\nb",
            r"\\",
            "\\u{41}",
            "tab\there\r\u{0}\u{7f}\u{85}",
            "\u{202e}evil\u{202c}",
            "\u{2066}x\u{2069}\u{200e}\u{200f}\u{200b}\u{feff}\u{ad}",
            "\u{e0041}\u{2028}\u{2029}",
            "caf\u{e9} \u{65e5}\u{672c}",
        ];
        let mut seen = std::collections::BTreeSet::new();
        for s in cases {
            let mut e = String::new();
            push_escaped(&mut e, s);
            assert_eq!(unescape(&e), s, "{e}");
            assert!(seen.insert(e.clone()), "two values escape to {e}");
            for c in e.chars() {
                assert!(c == '\\' || !needs_escape(c), "{c:?} left raw in {e}");
            }
        }
        let mut e = String::new();
        push_escaped(&mut e, r"a\nb");
        assert_eq!(e, r"a\\nb");
        e.clear();
        push_escaped(&mut e, "a\nb\u{202e}");
        assert_eq!(e, r"a\nb\u{202e}");
        e.clear();
        push_escaped(&mut e, "caf\u{e9}");
        assert_eq!(e, "caf\u{e9}", "printable non-ASCII stays as is");
        for (lo, hi) in FORMAT_CHARS {
            assert!(lo <= hi && needs_escape(*lo) && needs_escape(*hi));
        }
    }

    #[test]
    fn a_report_value_cannot_forge_an_escape() {
        let shapes = ShapeReport {
            violations: vec![
                violation(Rule::Order, Some("a"), r"x\ny"),
                violation(Rule::Order, Some("a"), "x\ny"),
            ],
        };
        let text = shapes.to_text();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 4, "{text}");
        assert_ne!(lines[1], lines[2]);
        assert_eq!(unescape(lines[1]), "  NB-ORDER-001 step a: x\\ny");
        assert_eq!(unescape(lines[2]), "  NB-ORDER-001 step a: x\ny");
    }

    fn line_of(entry: Value) -> RecordLine {
        let Value::Object(entry) = entry else {
            unreachable!("object literal")
        };
        RecordLine {
            entry,
            entry_hash: "h".into(),
            observed: Map::new(),
        }
    }

    /// A malformed entry shows what it holds, the same in both forms; nothing is blanked.
    #[test]
    fn malformed_entry_fields_show_as_written() {
        let line = line_of(json!({
            "seq": "7", "step_id": 42, "step_kind": "primitive",
            "output_hashes": { "out": 5, "ok": "abc" }
        }));
        assert_eq!(
            entry_value(&line),
            json!({ "seq": "7", "step_id": 42, "step_kind": "primitive", "entry_hash": "h",
                    "output_hashes": { "out": 5, "ok": "abc" } })
        );
        assert_eq!(
            entry_lines(&line),
            vec!["  #7 42 (primitive) h", "      ok = abc", "      out = 5"]
        );

        let missing = line_of(json!({ "step_kind": "primitive" }));
        assert_eq!(
            entry_value(&missing),
            json!({ "seq": null, "step_id": null, "step_kind": "primitive", "entry_hash": "h",
                    "output_hashes": null })
        );
        assert_eq!(
            entry_lines(&missing),
            vec!["  #null null (primitive) h", "      output_hashes = null"]
        );

        let not_object = line_of(json!({
            "seq": 1, "step_id": "s", "step_kind": "prose", "output_hashes": ["x"]
        }));
        assert_eq!(entry_value(&not_object)["output_hashes"], json!(["x"]));
        assert_eq!(entry_lines(&not_object)[1], "      output_hashes = [\"x\"]");

        let prose = line_of(json!({ "seq": 1, "step_id": "s", "step_kind": "inert" }));
        assert_eq!(entry_value(&prose)["output_hashes"], json!({}));
        assert_eq!(entry_lines(&prose), vec!["  #1 s (inert) h"]);
    }

    /// The text form lists outputs in the canonical JSON's key order (UTF-16), whatever
    /// order the map was built in and whether or not `preserve_order` is on: U+1F600 sorts
    /// before U+FF61 in UTF-16, after it in UTF-8 bytes and in insertion order here.
    #[test]
    fn output_lines_follow_canonical_key_order() {
        let mut outputs = Map::new();
        outputs.insert("\u{FF61}".into(), json!("b"));
        outputs.insert("\u{1F600}".into(), json!("a"));
        outputs.insert("z".into(), json!("c"));
        let mut entry = Map::new();
        entry.insert("seq".into(), json!(1));
        entry.insert("step_id".into(), json!("s"));
        entry.insert("step_kind".into(), json!("primitive"));
        entry.insert("output_hashes".into(), Value::Object(outputs));
        let line = line_of(Value::Object(entry));
        let want = [
            "  #1 s (primitive) h",
            "      z = c",
            "      \u{1F600} = a",
            "      \u{FF61} = b",
        ];
        assert_eq!(entry_lines(&line), want);
        let canon = to_canonical_string(&entry_value(&line)["output_hashes"]).expect("canon");
        assert_eq!(
            canon,
            "{\"z\":\"c\",\"\u{1F600}\":\"a\",\"\u{FF61}\":\"b\"}"
        );
    }

    /// A float in a bound rule is written as RFC 8785 number text, byte for byte.
    #[test]
    fn bound_rule_floats_are_rfc8785_text() {
        let report = VerifyReport {
            head: "h".into(),
            receipts: vec![receipt(OutputStatus::Within, bound(Some(1.0e-7)))],
            red_contracts: vec![],
        };
        let text = report.to_canonical_json().expect("canonical");
        assert!(
            text.contains(
                "\"rule\":{\"kind\":\"bound\",\"measured\":1e-7,\"name\":\"max_abs\",\"value\":0.000001}"
            ),
            "{text}"
        );
    }

    /// What the `run` report reads is present, and typed, in every entry the engine writes.
    #[test]
    fn run_entries_carry_every_field_the_report_reads() {
        let fx = Fx::new();
        let run = fx.engine().run(&nb(), &inputs(b"abc")).expect("run");
        for line in run.lines() {
            assert!(entry_field(line, "step_id").is_string());
            assert!(entry_field(line, "step_kind").is_string());
            assert!(entry_field(line, "seq").is_u64());
            let computes = entry_field(line, "step_kind") == "primitive";
            let outputs = entry_outputs(line);
            let outputs = outputs.as_object().expect("output_hashes is an object");
            assert_eq!(!outputs.is_empty(), computes);
            assert!(outputs.values().all(Value::is_string));
        }
    }

    #[test]
    fn error_report_carries_the_shapes() {
        let fx = Fx::new();
        let broken = NB.replace("src: rev.out", "src: nope.out");
        let err = fx
            .engine()
            .plan(&Notebook::from_yaml_str(&broken).expect("nb"))
            .expect_err("shape");
        let report = ErrorReport(&err);
        let v = parsed(&report);
        assert_eq!(v["exit"]["code"], 4);
        assert_eq!(v["shapes"]["report"], "shapes");
        assert!(!v["shapes"]["violations"]
            .as_array()
            .expect("arr")
            .is_empty());
        let text = report.to_text();
        assert!(text.starts_with("error: shape check failed: "), "{text}");
        assert!(text.contains("\n  NB-"), "{text}");
        assert!(!text.contains("shapes: "), "{text}");
    }
}
