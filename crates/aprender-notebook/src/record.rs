//! The record: an append-only SHA-256 hash chain (Part II, Section 7).
//!
//! One line of the log is one JSON object with exactly three keys: `entry` (the hashed
//! object `E_i`), `entry_hash` (`SHA256(JCS(E_i))`, 64 lowercase hex) and `observed`
//! (unhashed: times, host, durations; never compared).
//!
//! `entry_hash_0 = SHA256("APR-NB-001-GENESIS:" ‖ notebook name)`. Each `E_i` carries
//! `prev_hash = entry_hash_{i-1}` and `seq = i`, from 1. Changing any hashed field breaks
//! every later link up to `record.chain_head` (`NB-CHAIN-001`).

use crate::hash::{is_sha256_hex, sha256_hex};
use crate::jcs::{canonical_sha256, to_canonical_string, JcsError};
use crate::manifest::{typed_value, PrimitiveManifest};
use crate::schema::{Step, StepKind};
use serde_json::{Map, Value};
use thiserror::Error;

/// Prefix of the genesis preimage.
pub const GENESIS_PREFIX: &str = "APR-NB-001-GENESIS:";

/// `entry_hash_0` for a notebook named `name`.
#[must_use]
pub fn genesis_hash(name: &str) -> String {
    sha256_hex(format!("{GENESIS_PREFIX}{name}").as_bytes())
}

/// Why an entry cannot be appended or a log cannot be read.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RecordError {
    /// The caller set a field the chain owns.
    #[error("field {0} is set by the chain, not the caller")]
    Reserved(&'static str),
    /// A required entry field is absent or of the wrong type.
    #[error("entry field {0} is missing or malformed")]
    Field(&'static str),
    /// The entry has no canonical form.
    #[error(transparent)]
    Jcs(#[from] JcsError),
    /// A log line is not a record line.
    #[error("record line {line}: {reason}")]
    Line {
        /// 1-based line number.
        line: usize,
        /// What is wrong.
        reason: String,
    },
}

/// One line of the record log.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordLine {
    /// The hashed object `E_i`.
    pub entry: Map<String, Value>,
    /// `SHA256(JCS(entry))`.
    pub entry_hash: String,
    /// Unhashed observations.
    pub observed: Map<String, Value>,
}

impl RecordLine {
    /// The line's JSON text, itself canonical so a log is byte-deterministic.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError::Jcs`] when `observed` has no canonical form.
    pub fn to_json_line(&self) -> Result<String, RecordError> {
        let mut obj = Map::new();
        obj.insert("entry".into(), Value::Object(self.entry.clone()));
        obj.insert("entry_hash".into(), Value::String(self.entry_hash.clone()));
        obj.insert("observed".into(), Value::Object(self.observed.clone()));
        Ok(to_canonical_string(&Value::Object(obj))?)
    }
}

fn require_str(entry: &Map<String, Value>, key: &'static str) -> Result<(), RecordError> {
    match entry.get(key) {
        Some(Value::String(s)) if !s.is_empty() => Ok(()),
        _ => Err(RecordError::Field(key)),
    }
}

fn check_caller_fields(fields: &Map<String, Value>) -> Result<(), RecordError> {
    for reserved in ["prev_hash", "seq"] {
        if fields.contains_key(reserved) {
            return Err(RecordError::Reserved(reserved));
        }
    }
    require_str(fields, "step_id")?;
    let kind_ok = matches!(
        fields.get("step_kind").and_then(Value::as_str),
        Some("prose" | "primitive" | "external" | "inert")
    );
    if !kind_ok {
        return Err(RecordError::Field("step_kind"));
    }
    match fields.get("step_decl_sha256").and_then(Value::as_str) {
        Some(h) if is_sha256_hex(h) => Ok(()),
        _ => Err(RecordError::Field("step_decl_sha256")),
    }
}

/// Builds a record by appending entries in file order.
#[derive(Debug, Clone)]
pub struct ChainWriter {
    head: String,
    lines: Vec<RecordLine>,
}

impl ChainWriter {
    /// Start a chain at the genesis hash of `notebook_name`.
    #[must_use]
    pub fn new(notebook_name: &str) -> Self {
        Self {
            head: genesis_hash(notebook_name),
            lines: Vec::new(),
        }
    }

    /// Append one entry. The writer sets `prev_hash` and `seq`; the caller gives every
    /// other field, including `step_id`, `step_kind` and `step_decl_sha256`.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError`] when the caller sets `prev_hash` or `seq`, omits a required
    /// field, or gives a value with no canonical form. The chain is unchanged on error.
    ///
    /// Limit: a non-finite float is already `Value::Null` here and hashes as `null`; step
    /// output bounds are refused upstream in `step_decl_value`.
    pub fn append(
        &mut self,
        fields: Map<String, Value>,
        observed: Map<String, Value>,
    ) -> Result<&RecordLine, RecordError> {
        check_caller_fields(&fields)?;
        let mut entry = fields;
        entry.insert("prev_hash".into(), Value::String(self.head.clone()));
        entry.insert("seq".into(), Value::from(self.lines.len() as u64 + 1));
        let entry_hash = canonical_sha256(&Value::Object(entry.clone()))?;
        to_canonical_string(&Value::Object(observed.clone()))?;
        self.head.clone_from(&entry_hash);
        self.lines.push(RecordLine {
            entry,
            entry_hash,
            observed,
        });
        Ok(self
            .lines
            .last()
            .unwrap_or_else(|| unreachable!("just pushed")))
    }

    /// The current chain head: the genesis hash before any entry.
    #[must_use]
    pub fn head(&self) -> &str {
        &self.head
    }

    /// The appended lines.
    #[must_use]
    pub fn lines(&self) -> &[RecordLine] {
        &self.lines
    }

    /// The JSON-lines log, one canonical line per entry, each ending in `\n`.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError::Jcs`] if a line has no canonical form.
    pub fn to_jsonl(&self) -> Result<String, RecordError> {
        let mut out = String::new();
        for line in &self.lines {
            out.push_str(&line.to_json_line()?);
            out.push('\n');
        }
        Ok(out)
    }
}

fn line_err(line: usize, reason: impl Into<String>) -> RecordError {
    RecordError::Line {
        line,
        reason: reason.into(),
    }
}

struct NoDupValue(Value);

impl<'de> serde::Deserialize<'de> for NoDupValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ValueVisitor;

        impl<'de> serde::de::Visitor<'de> for ValueVisitor {
            type Value = NoDupValue;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON value without duplicate object keys")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(NoDupValue(Value::Bool(v)))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(NoDupValue(Value::from(v)))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(NoDupValue(Value::from(v)))
            }

            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                serde_json::Number::from_f64(v)
                    .map(|n| NoDupValue(Value::Number(n)))
                    .ok_or_else(|| E::custom("non-finite float"))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(NoDupValue(Value::String(v.to_owned())))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(NoDupValue(Value::String(v)))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(NoDupValue(Value::Null))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut items = Vec::new();
                while let Some(NoDupValue(v)) = seq.next_element()? {
                    items.push(v);
                }
                Ok(NoDupValue(Value::Array(items)))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut obj = Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    if obj.contains_key(&key) {
                        return Err(serde::de::Error::custom(format!("duplicate key {key:?}")));
                    }
                    let NoDupValue(val) = map.next_value()?;
                    obj.insert(key, val);
                }
                Ok(NoDupValue(Value::Object(obj)))
            }
        }

        deserializer.deserialize_any(ValueVisitor)
    }
}

fn parse_line(n: usize, text: &str) -> Result<RecordLine, RecordError> {
    let NoDupValue(value) = serde_json::from_str(text).map_err(|e| line_err(n, e.to_string()))?;
    let Value::Object(mut obj) = value else {
        return Err(line_err(n, "not a JSON object"));
    };
    if obj.len() != 3 {
        return Err(line_err(
            n,
            "a record line has exactly the keys entry, entry_hash, observed",
        ));
    }
    let entry = match obj.remove("entry") {
        Some(Value::Object(m)) => m,
        _ => return Err(line_err(n, "entry is not an object")),
    };
    let entry_hash = match obj.remove("entry_hash") {
        Some(Value::String(s)) => s,
        _ => return Err(line_err(n, "entry_hash is not a string")),
    };
    let observed = match obj.remove("observed") {
        Some(Value::Object(m)) => m,
        _ => return Err(line_err(n, "observed is not an object")),
    };
    Ok(RecordLine {
        entry,
        entry_hash,
        observed,
    })
}

/// Parse a JSON-lines record log. Blank lines are refused: the log is machine-written.
///
/// # Errors
///
/// Returns [`RecordError::Line`] naming the first line that is not a record line.
pub fn parse_log(text: &str) -> Result<Vec<RecordLine>, RecordError> {
    let body = text.strip_suffix('\n').unwrap_or(text);
    if body.is_empty() {
        return Ok(Vec::new());
    }
    body.split('\n')
        .enumerate()
        .map(|(i, line)| parse_line(i + 1, line))
        .collect()
}

/// Why a chain does not verify (`NB-CHAIN-001`).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ChainError {
    /// `seq` is not `i`.
    #[error("entry {index}: seq is not {index}")]
    Seq {
        /// 1-based position.
        index: usize,
    },
    /// `prev_hash` does not name the previous entry.
    #[error("entry {index}: prev_hash does not link to the previous entry")]
    Link {
        /// 1-based position.
        index: usize,
    },
    /// `entry_hash` is not `SHA256(JCS(entry))`.
    #[error("entry {index}: entry_hash does not match the entry")]
    Hash {
        /// 1-based position.
        index: usize,
    },
    /// The entry has no canonical form.
    #[error("entry {index}: {source}")]
    Canonical {
        /// 1-based position.
        index: usize,
        /// Why.
        source: JcsError,
    },
    /// The last hash is not the declared head.
    #[error("chain ends at {actual}, record.chain_head is {expected}")]
    Head {
        /// `record.chain_head`.
        expected: String,
        /// The computed head.
        actual: String,
    },
}

impl ChainError {
    /// `5`: a broken chain is a gate rejection.
    #[must_use]
    pub fn exit_code(&self) -> crate::ExitCode {
        crate::ExitCode::GateRejected
    }
}

/// Verify a chain from genesis; when `expected_head` is given, the last hash must equal it.
/// Returns the computed head.
///
/// # Errors
///
/// Returns the first [`ChainError`], in chain order.
pub fn verify_chain(
    notebook_name: &str,
    lines: &[RecordLine],
    expected_head: Option<&str>,
) -> Result<String, ChainError> {
    let mut prev = genesis_hash(notebook_name);
    for (i, line) in lines.iter().enumerate() {
        let index = i + 1;
        if line.entry.get("seq").and_then(Value::as_u64) != Some(index as u64) {
            return Err(ChainError::Seq { index });
        }
        if line.entry.get("prev_hash").and_then(Value::as_str) != Some(prev.as_str()) {
            return Err(ChainError::Link { index });
        }
        let computed = canonical_sha256(&Value::Object(line.entry.clone()))
            .map_err(|source| ChainError::Canonical { index, source })?;
        if computed != line.entry_hash {
            return Err(ChainError::Hash { index });
        }
        prev = computed;
    }
    match expected_head {
        Some(expected) if expected != prev => Err(ChainError::Head {
            expected: expected.to_string(),
            actual: prev,
        }),
        _ => Ok(prev),
    }
}

/// The step's declaration in canonical-JSON form: recorded output hashes left out, and,
/// when the manifest is known, `u64`/`i64` parameters written as decimal strings.
///
/// # Errors
///
/// Returns [`JcsError`] when the step has no canonical form.
pub fn step_decl_value(
    step: &Step,
    manifest: Option<&PrimitiveManifest>,
) -> Result<Value, JcsError> {
    // Every step hash goes through here. `to_value` writes a non-finite bound as `null`,
    // so each output bound is refused before serialisation.
    for out in &step.outputs {
        if let Some(bound) = &out.bound {
            crate::jcs::check_finite(bound.value)?;
        }
    }
    let mut decl = step.clone();
    for out in &mut decl.outputs {
        out.sha256 = None;
    }
    if let Some(m) = manifest {
        for (name, value) in &mut decl.params {
            if let Some(spec) = m.params.get(name) {
                *value = typed_value(spec, value);
            }
        }
    }
    serde_json::to_value(&decl).map_err(|_| JcsError::NonFinite)
}

/// `step_decl_sha256`.
///
/// # Errors
///
/// Returns [`JcsError`] when the step has no canonical form.
pub fn step_decl_sha256(
    step: &Step,
    manifest: Option<&PrimitiveManifest>,
) -> Result<String, JcsError> {
    canonical_sha256(&step_decl_value(step, manifest)?)
}

/// The declaration-only entry fields of a `prose` or `inert` step.
///
/// # Errors
///
/// Returns [`RecordError::Field`] for a compute step, or [`RecordError::Jcs`] when the step
/// has no canonical form.
pub fn declaration_fields(step: &Step) -> Result<Map<String, Value>, RecordError> {
    let kind = match step.kind() {
        Some(k @ (StepKind::Prose | StepKind::Inert)) => k,
        _ => return Err(RecordError::Field("step_kind")),
    };
    let mut fields = Map::new();
    fields.insert("step_id".into(), Value::String(step.id.clone()));
    fields.insert("step_kind".into(), Value::String(kind.as_str().into()));
    fields.insert(
        "step_decl_sha256".into(),
        Value::String(step_decl_sha256(step, None)?),
    );
    Ok(fields)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)] // `json!` expands to `to_value(..).unwrap()`
mod tests {
    use super::*;
    use crate::manifest::tests::registry;
    use crate::schema::tests::EXAMPLE;

    /// A non-finite output bound must be refused before the step is hashed: `to_value`
    /// writes NaN and the infinities as `null`, so two different steps hashed equal.
    #[test]
    fn non_finite_output_bound_is_refused_not_hashed() {
        let nb = crate::schema::Notebook::from_yaml_str(EXAMPLE).expect("parse");
        let pca = nb.step("pca").expect("pca").clone();
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut step = pca.clone();
            step.outputs[0].bound.as_mut().expect("bound").value = x;
            let err =
                step_decl_sha256(&step, None).expect_err("a non-finite bound must be refused");
            assert_eq!(err, JcsError::NonFiniteFloat(format!("{x}")));
        }
        // -0.0 is finite (canonical form `0`), so it must still hash.
        let mut zero = pca.clone();
        zero.outputs[0].bound.as_mut().expect("bound").value = -0.0;
        assert!(
            step_decl_sha256(&zero, None).is_ok(),
            "-0.0 must be accepted"
        );
    }

    /// `append` takes a `Map<String, Value>`, and serde_json has already written NaN and the
    /// infinities as `null` by then, so `append` cannot refuse them. This pins that limit:
    /// a non-finite float in an extra field hashes exactly as `null`.
    #[test]
    fn append_sees_a_non_finite_float_only_as_null() {
        assert!(Value::from(f64::NAN).is_null());
        let mut as_nan = decl("a");
        as_nan.insert("note".into(), Value::from(f64::NAN));
        let mut as_null = decl("a");
        as_null.insert("note".into(), Value::Null);
        let nan_hash = ChainWriter::new("nb")
            .append(as_nan, Map::new())
            .expect("append")
            .entry_hash
            .clone();
        let null_hash = ChainWriter::new("nb")
            .append(as_null, Map::new())
            .expect("append")
            .entry_hash
            .clone();
        assert_eq!(nan_hash, null_hash);
    }

    use crate::schema::Notebook;
    use serde_json::json;

    fn obj(v: Value) -> Map<String, Value> {
        match v {
            Value::Object(m) => m,
            _ => unreachable!("object literal"),
        }
    }

    fn decl(step: &str) -> Map<String, Value> {
        obj(json!({
            "step_id": step,
            "step_kind": "primitive",
            "step_decl_sha256": sha256_hex(step.as_bytes()),
            "output_hashes": { "o": sha256_hex(b"out") },
        }))
    }

    fn three_entry_chain() -> ChainWriter {
        let mut w = ChainWriter::new("nb");
        for (i, s) in ["a", "b", "c"].iter().enumerate() {
            w.append(decl(s), obj(json!({ "host": "h", "ms": i })))
                .expect("append");
        }
        w
    }

    #[test]
    fn genesis_is_sha256_of_prefixed_name() {
        assert_eq!(genesis_hash("x"), sha256_hex(b"APR-NB-001-GENESIS:x"));
        assert_ne!(genesis_hash("x"), genesis_hash("y"));
        assert_eq!(ChainWriter::new("x").head(), genesis_hash("x"));
    }

    #[test]
    fn writer_links_and_numbers_entries() {
        let w = three_entry_chain();
        let lines = w.lines();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0].entry["prev_hash"], json!(genesis_hash("nb")));
        assert_eq!(lines[1].entry["prev_hash"], json!(lines[0].entry_hash));
        assert_eq!(lines[2].entry["seq"], json!(3));
        assert_eq!(w.head(), lines[2].entry_hash);
        assert_eq!(
            verify_chain("nb", lines, Some(w.head())),
            Ok(w.head().to_string())
        );
    }

    #[test]
    fn jsonl_round_trips_and_is_deterministic() {
        let a = three_entry_chain().to_jsonl().expect("jsonl");
        let b = three_entry_chain().to_jsonl().expect("jsonl");
        assert_eq!(a, b);
        assert_eq!(a.lines().count(), 3);
        let parsed = parse_log(&a).expect("parse");
        assert_eq!(parsed, three_entry_chain().lines());
        assert!(verify_chain("nb", &parsed, None).is_ok());
    }

    #[test]
    fn observed_is_not_hashed() {
        let mut w = three_entry_chain();
        let head = w.head().to_string();
        let mut lines = w.lines().to_vec();
        lines[1].observed.insert("host".into(), json!("other"));
        assert_eq!(verify_chain("nb", &lines, Some(&head)), Ok(head));
        w.append(decl("d"), Map::new()).expect("append");
    }

    /// NB-CHAIN-001: one mutation per hashed field breaks verification.
    #[test]
    fn every_hashed_field_mutation_is_caught() {
        let w = three_entry_chain();
        let head = w.head().to_string();
        let keys: Vec<String> = w.lines()[1].entry.keys().cloned().collect();
        assert!(keys.len() >= 6);
        for key in keys {
            let mut lines = w.lines().to_vec();
            let field = lines[1].entry.get_mut(&key).expect("field");
            *field = match field {
                Value::String(s) => json!(format!("{s}x")),
                Value::Number(_) => json!(99),
                _ => json!({"o": "tampered"}),
            };
            assert!(
                verify_chain("nb", &lines, Some(&head)).is_err(),
                "mutating {key} went unnoticed"
            );
        }
    }

    #[test]
    fn breakage_table() {
        let w = three_entry_chain();
        let head = w.head().to_string();
        let base = w.lines().to_vec();

        let mut reordered = base.clone();
        reordered.swap(0, 1);
        assert_eq!(
            verify_chain("nb", &reordered, None),
            Err(ChainError::Seq { index: 1 })
        );

        let mut removed = base.clone();
        removed.remove(1);
        assert_eq!(
            verify_chain("nb", &removed, None),
            Err(ChainError::Seq { index: 2 })
        );

        let mut rehashed = base.clone();
        rehashed[1].entry_hash = sha256_hex(b"forged");
        assert_eq!(
            verify_chain("nb", &rehashed, None),
            Err(ChainError::Hash { index: 2 })
        );

        // Recompute entry 2's hash after editing it: the link from entry 3 still breaks.
        let mut relinked = base.clone();
        relinked[1].entry.insert("step_id".into(), json!("z"));
        relinked[1].entry_hash =
            canonical_sha256(&Value::Object(relinked[1].entry.clone())).expect("h");
        assert_eq!(
            verify_chain("nb", &relinked, None),
            Err(ChainError::Link { index: 3 })
        );

        let truncated = &base[..2];
        let err = verify_chain("nb", truncated, Some(&head)).expect_err("short chain");
        assert!(matches!(err, ChainError::Head { .. }));
        assert_eq!(err.exit_code(), crate::ExitCode::GateRejected);

        assert_eq!(
            verify_chain("renamed", &base, None),
            Err(ChainError::Link { index: 1 })
        );
    }

    #[test]
    fn appending_reserved_or_missing_fields_is_refused() {
        let mut w = ChainWriter::new("nb");
        let mut with_seq = decl("a");
        with_seq.insert("seq".into(), json!(7));
        assert_eq!(
            w.append(with_seq, Map::new()).map(|_| ()),
            Err(RecordError::Reserved("seq"))
        );
        let mut with_prev = decl("a");
        with_prev.insert("prev_hash".into(), json!("x"));
        assert_eq!(
            w.append(with_prev, Map::new()).map(|_| ()),
            Err(RecordError::Reserved("prev_hash"))
        );
        for (key, bad) in [
            ("step_id", json!("")),
            ("step_kind", json!("code")),
            ("step_decl_sha256", json!("abc")),
        ] {
            let mut f = decl("a");
            f.insert(key.into(), bad);
            assert!(
                matches!(w.append(f, Map::new()), Err(RecordError::Field(_))),
                "{key}"
            );
        }
        let mut non_nfc = decl("a");
        non_nfc.insert("note".into(), json!("e\u{301}"));
        assert!(matches!(
            w.append(non_nfc, Map::new()),
            Err(RecordError::Jcs(_))
        ));
        assert!(matches!(
            w.append(decl("a"), obj(json!({"t": "e\u{301}"}))),
            Err(RecordError::Jcs(_))
        ));
        assert!(
            w.lines().is_empty(),
            "a refused append must not change the chain"
        );
        assert_eq!(w.head(), genesis_hash("nb"));
    }

    #[test]
    fn parse_log_refuses_malformed_lines() {
        let good = three_entry_chain().to_jsonl().expect("jsonl");
        assert_eq!(parse_log("").expect("empty"), vec![]);
        let cases = [
            "not json\n".to_string(),
            "[1]\n".to_string(),
            "{\"entry\":{},\"entry_hash\":\"x\"}\n".to_string(),
            "{\"entry\":{},\"entry_hash\":\"x\",\"observed\":{},\"extra\":1}\n".to_string(),
            "{\"entry\":[],\"entry_hash\":\"x\",\"observed\":{}}\n".to_string(),
            "{\"entry\":{},\"entry_hash\":1,\"observed\":{}}\n".to_string(),
            "{\"entry\":{},\"entry_hash\":\"x\",\"observed\":null}\n".to_string(),
            "{\"entry\":{},\"hash\":\"x\",\"observed\":{}}\n".to_string(),
            format!("{good}\n"),
        ];
        for text in cases {
            assert!(
                matches!(parse_log(&text), Err(RecordError::Line { .. })),
                "accepted: {text}"
            );
        }
    }

    #[test]
    fn parse_log_refuses_duplicate_keys() {
        let mut w = ChainWriter::new("nb");
        let line = w
            .append(decl("a"), obj(json!({"k": 1})))
            .expect("append")
            .clone();
        let canonical = line.to_json_line().expect("json");
        let fake_hash = sha256_hex(b"forged");

        // Duplicate top-level key (`entry_hash`, `entry`, `observed`, and escaped key).
        let dup_entry_hash = canonical.replacen(
            "\"entry_hash\":",
            &format!("\"entry_hash\":\"{fake_hash}\",\"entry_hash\":"),
            1,
        );
        let dup_escaped_top = canonical.replacen(
            "\"entry_hash\":",
            &format!("\"\\u0065ntry_hash\":\"{fake_hash}\",\"entry_hash\":"),
            1,
        );
        let dup_entry = canonical.replacen(
            "\"entry\":{",
            "\"entry\":{\"step_id\":\"evil\"},\"entry\":{",
            1,
        );
        let dup_observed = canonical.replacen(
            "\"observed\":{",
            "\"observed\":{\"tampered\":1},\"observed\":{",
            1,
        );
        // Duplicate key inside `entry`, nested object in `entry`, and inside `observed`.
        let dup_in_entry = canonical.replacen(
            "\"step_id\":\"a\"",
            "\"step_id\":\"evil\",\"step_id\":\"a\"",
            1,
        );
        let dup_escaped_in_entry = canonical.replacen(
            "\"step_id\":\"a\"",
            "\"\\u0073tep_id\":\"evil\",\"step_id\":\"a\"",
            1,
        );
        let dup_nested_entry = canonical.replacen(
            "\"output_hashes\":{\"o\":",
            &format!("\"output_hashes\":{{\"o\":\"{fake_hash}\",\"o\":"),
            1,
        );
        let dup_in_observed = canonical.replacen("\"k\":1", "\"k\":99,\"k\":1", 1);

        for bad in [
            dup_entry_hash,
            dup_escaped_top,
            dup_entry,
            dup_observed,
            dup_in_entry,
            dup_escaped_in_entry,
            dup_nested_entry,
            dup_in_observed,
        ] {
            assert!(
                matches!(parse_log(&bad), Err(RecordError::Line { line: 1, .. })),
                "accepted duplicate key: {bad}"
            );
        }
    }

    #[test]
    fn decl_hash_ignores_recorded_output_hashes_and_types_big_ints() {
        let nb = Notebook::from_yaml_str(EXAMPLE).expect("parse");
        let reg = registry();
        let pca = nb.step("pca").expect("pca");
        let m = reg.get("sparse.pca");
        let before = step_decl_sha256(pca, m).expect("h");
        let mut recorded = pca.clone();
        recorded.outputs[0].sha256 = Some(sha256_hex(b"pcs"));
        assert_eq!(step_decl_sha256(&recorded, m).expect("h"), before);
        let value = step_decl_value(pca, m).expect("v");
        assert_eq!(value["with"]["seed"], json!("42"));
        assert_eq!(value["with"]["components"], json!(20));
        let mut edited = pca.clone();
        edited.params.insert("seed".into(), json!(43));
        assert_ne!(step_decl_sha256(&edited, m).expect("h"), before);
    }

    #[test]
    fn decl_hash_ignores_yaml_spelling() {
        let a = Notebook::from_yaml_str("notebook: a\nversion: 1\nstate: draft\nsteps: [{id: s, primitive: x.y, with: {b: 1.0, a: 2}}]\n").expect("a");
        let b = Notebook::from_yaml_str("notebook: a\nversion: 1\nstate: draft\nsteps:\n  - id: s\n    with: { a: 2, b: 1 }\n    primitive: x.y\n").expect("b");
        assert_eq!(
            step_decl_sha256(&a.steps[0], None),
            step_decl_sha256(&b.steps[0], None)
        );
    }

    #[test]
    fn prose_edit_changes_the_chain_head() {
        let nb = Notebook::from_yaml_str(EXAMPLE).expect("parse");
        let head_of = |nb: &Notebook| {
            let mut w = ChainWriter::new(&nb.notebook);
            for step in nb
                .steps
                .iter()
                .filter(|s| s.kind() == Some(StepKind::Prose))
            {
                w.append(declaration_fields(step).expect("fields"), Map::new())
                    .expect("append");
            }
            w.head().to_string()
        };
        let mut edited = nb.clone();
        let note = edited
            .steps
            .iter_mut()
            .find(|s| s.id == "note-qc")
            .expect("note");
        note.prose = Some("Edited.".into());
        assert_ne!(head_of(&nb), head_of(&edited));
        assert_eq!(head_of(&nb), head_of(&nb.clone()));
    }

    #[test]
    fn declaration_fields_refuse_compute_steps() {
        let nb = Notebook::from_yaml_str(EXAMPLE).expect("parse");
        let pca = nb.step("pca").expect("pca");
        assert_eq!(
            declaration_fields(pca),
            Err(RecordError::Field("step_kind"))
        );
        let fields = declaration_fields(nb.step("note-qc").expect("note")).expect("fields");
        assert_eq!(fields["step_kind"], json!("prose"));
    }
}
