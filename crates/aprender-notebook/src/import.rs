//! Zero-process `.ipynb` importer (`NB-IMPORT-001`; `APR-BIO-NB-001` Part II, Section 8).
//!
//! Reads a Jupyter notebook in nbformat v4 JSON and returns the declarative [`Notebook`] that
//! `lint` and `comply` judge. The importer never executes anything: it spawns no process,
//! opens no socket and runs no cell. A code cell becomes an `inert` step that keeps its source
//! text; its stored outputs are recorded as attachments with the status
//! [`IMPORTED_STATUS`]: shown, never reproduced.
//!
//! Parsing is strict where the format is: the input must be a JSON object, `nbformat` must be
//! the integer `4`, `cells` must be an array, every cell needs a known `cell_type` and a
//! `source` that is a string or an array of strings, and every output needs a known
//! `output_type`.
//!
//! Cell mapping, by index `n` in the `cells` array:
//!
//! - step id `cell_{n:03}` (`cell_000`, `cell_001`, ...);
//! - `markdown` becomes a `prose` step holding the joined source;
//! - `raw` becomes a `prose` step holding the joined source, kept verbatim (raw cells are
//!   never rendered, so the text is preserved rather than interpreted);
//! - `code` becomes an `inert` step with `language` from `metadata.kernelspec.language`
//!   (default `python`), the source text, and one `imported_outputs` entry per stored output
//!   representation (all media types in a display bundle are preserved in deterministic lexical
//!   order, never silently dropped): its media type and the SHA-256 of its payload.
//!
//! The notebook is a `draft` at version 1 with no inputs, no record and no `requires`.
//!
//! Two representations of a stored output exist, and they are deliberately different:
//!
//! - the in-memory [`ImportReport::attachments`] list carries the status
//!   [`IMPORTED_STATUS`] (`"imported, not reproduced"`) with the output type and a summary;
//! - the `.nb.yaml` step records only `schema::ImportedOutput`: its media type and the SHA-256
//!   of its payload. The status is not written to the notebook file.
//!
//! Following nbformat v4, JSON media types (`application/json` and `*+json`) are serialised as
//! compact JSON so structured values and arrays keep their exact bytes; every other media type
//! (`text/*`, `image/*`, `application/pdf`, ...) uses nbformat's multiline-string joining
//! (a string or array of strings joined with no separator), falling back to compact JSON only
//! if the value is not a string or string array.

use crate::hash::sha256_hex;
use crate::schema::{ImportedOutput, Inert, Notebook, Requires, State, Step};
use crate::ExitCode;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fmt;

/// The status every imported stored output carries.
pub const IMPORTED_STATUS: &str = "imported, not reproduced";

/// The language recorded on a code step when the notebook names none.
const DEFAULT_LANGUAGE: &str = "python";

/// The notebook name used when the requested name sanitises to nothing.
const FALLBACK_NAME: &str = "imported";

/// The longest notebook id produced from a requested name.
const MAX_NAME_LEN: usize = 64;

/// One stored cell output, recorded for display and never executed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedAttachment {
    /// The `inert` step that carried the output.
    pub step_id: String,
    /// The nbformat `output_type`: `stream`, `execute_result`, `display_data` or `error`.
    pub output_type: String,
    /// Always [`IMPORTED_STATUS`].
    pub status: String,
    /// The media type and byte count, e.g. `text/plain, 3 bytes`.
    pub summary: String,
}

/// The outcome of an import.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportReport {
    /// The declarative notebook, in `draft` at version 1.
    pub notebook: Notebook,
    /// Every stored output of every code cell, in cell order.
    pub attachments: Vec<ImportedAttachment>,
    /// Markdown cells imported as prose.
    pub markdown_cells: usize,
    /// Code cells imported as inert steps.
    pub code_cells: usize,
    /// Raw cells imported as prose.
    pub raw_cells: usize,
}

/// Why an `.ipynb` is refused. Every variant exits `4` ([`ExitCode::InputUnusable`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportError {
    /// The input is not valid JSON, or its top level is not an object.
    InvalidJson(String),
    /// `nbformat` is missing or is not the integer `4`.
    UnsupportedNbformat {
        /// The version found, when it is an integer.
        found: Option<u64>,
    },
    /// `cells` is missing or is not an array.
    MissingCells,
    /// A cell, or one of its outputs, is malformed.
    InvalidCell {
        /// Index of the cell in the `cells` array.
        index: usize,
        /// What is wrong with it.
        reason: String,
    },
}

impl ImportError {
    /// `4`: the input is not a usable notebook.
    #[must_use]
    pub fn exit_code(&self) -> ExitCode {
        ExitCode::InputUnusable
    }
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(why) => write!(f, "not valid JSON: {why}"),
            Self::UnsupportedNbformat { found: Some(v) } => {
                write!(
                    f,
                    "nbformat {v} is not supported; only nbformat 4 is imported"
                )
            }
            Self::UnsupportedNbformat { found: None } => {
                write!(f, "nbformat is missing or is not the integer 4")
            }
            Self::MissingCells => write!(f, "`cells` is missing or is not an array"),
            Self::InvalidCell { index, reason } => write!(f, "cell {index}: {reason}"),
        }
    }
}

impl std::error::Error for ImportError {}

/// Import an nbformat v4 notebook without executing anything.
///
/// `notebook_name` seeds the notebook's name; it is sanitised to an id (a `.ipynb` suffix is
/// dropped, other characters become `-`), and a name that sanitises to nothing becomes
/// `imported`.
///
/// # Errors
///
/// Returns an [`ImportError`] for malformed JSON, an `nbformat` other than `4`, a missing or
/// non-array `cells`, or any malformed cell or output.
pub fn import_ipynb(input: &str, notebook_name: &str) -> Result<ImportReport, ImportError> {
    let root: Value =
        serde_json::from_str(input).map_err(|e| ImportError::InvalidJson(e.to_string()))?;
    let Some(top) = root.as_object() else {
        return Err(ImportError::InvalidJson(
            "the top level is not a JSON object".into(),
        ));
    };
    check_nbformat(top)?;
    let cells = top
        .get("cells")
        .and_then(Value::as_array)
        .ok_or(ImportError::MissingCells)?;
    let language = notebook_language(&root);
    let mut tally = Tally::default();
    let steps = cells
        .iter()
        .enumerate()
        .map(|(index, cell)| convert_cell(index, cell, &language, &mut tally))
        .collect::<Result<Vec<Step>, ImportError>>()?;
    let notebook = Notebook {
        notebook: notebook_id(notebook_name),
        version: 1,
        state: State::Draft,
        requires: Requires::default(),
        inputs: Vec::new(),
        steps,
        record: None,
    };
    Ok(ImportReport {
        notebook,
        attachments: tally.attachments,
        markdown_cells: tally.markdown,
        code_cells: tally.code,
        raw_cells: tally.raw,
    })
}

/// Import an nbformat v4 notebook and render the result as YAML.
///
/// The YAML is the `<name>.nb.yaml` form: [`Notebook::from_yaml_str`] reads it back to the
/// same notebook. Rendering is deterministic: the same input always gives the same text.
///
/// # Errors
///
/// See [`import_ipynb`].
pub fn import_ipynb_to_yaml(
    input: &str,
    notebook_name: &str,
) -> Result<(String, ImportReport), ImportError> {
    let report = import_ipynb(input, notebook_name)?;
    let yaml = render_yaml(&report.notebook)?;
    Ok((yaml, report))
}

/// Running counts and the attachments collected while converting cells.
#[derive(Default)]
struct Tally {
    markdown: usize,
    code: usize,
    raw: usize,
    attachments: Vec<ImportedAttachment>,
}

/// A stored output reduced to what the report and the step keep.
struct StoredOutput {
    output_type: String,
    media_type: String,
    payload: String,
}

fn invalid(index: usize, reason: impl Into<String>) -> ImportError {
    ImportError::InvalidCell {
        index,
        reason: reason.into(),
    }
}

fn check_nbformat(top: &Map<String, Value>) -> Result<(), ImportError> {
    let found = top.get("nbformat").and_then(Value::as_u64);
    if found == Some(4) {
        Ok(())
    } else {
        Err(ImportError::UnsupportedNbformat { found })
    }
}

fn notebook_language(root: &Value) -> String {
    root.pointer("/metadata/kernelspec/language")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_LANGUAGE)
        .to_string()
}

/// Sanitise a requested name into a notebook id that satisfies [`crate::shapes::is_id`] for
/// every input: characters outside `[A-Za-z0-9_-]` become `-`; the result is cut to
/// [`MAX_NAME_LEN`] and trimmed of leading and trailing non-alphanumerics, so it starts and
/// ends with an ASCII alphanumeric. An empty result becomes [`FALLBACK_NAME`].
fn notebook_id(name: &str) -> String {
    let stem = name.strip_suffix(".ipynb").unwrap_or(name);
    let cleaned: String = stem
        .chars()
        .take(MAX_NAME_LEN)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    if trimmed.is_empty() {
        FALLBACK_NAME.to_string()
    } else {
        trimmed.to_string()
    }
}

/// A step with no kind set; callers fill in exactly one kind.
fn bare_step(id: String) -> Step {
    Step {
        id,
        prose: None,
        primitive: None,
        external: None,
        inert: None,
        params: BTreeMap::new(),
        outputs: Vec::new(),
        contracts: Vec::new(),
        imported_outputs: Vec::new(),
    }
}

/// A string, or an array of strings joined with no separator (the nbformat rule).
fn joined(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Array(parts) => parts.iter().map(Value::as_str).collect::<Option<String>>(),
        _ => None,
    }
}

fn source_text(source: Option<&Value>, index: usize) -> Result<String, ImportError> {
    match source {
        None => Err(invalid(index, "`source` is missing")),
        Some(value) => joined(value).ok_or_else(|| {
            invalid(
                index,
                "`source` is neither a string nor an array of strings",
            )
        }),
    }
}

fn convert_cell(
    index: usize,
    cell: &Value,
    language: &str,
    tally: &mut Tally,
) -> Result<Step, ImportError> {
    let id = format!("cell_{index:03}");
    let fields = cell
        .as_object()
        .ok_or_else(|| invalid(index, "the cell is not a JSON object"))?;
    let kind = fields
        .get("cell_type")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid(index, "`cell_type` is missing or is not a string"))?;
    if !matches!(kind, "markdown" | "code" | "raw") {
        return Err(invalid(
            index,
            format!("unknown cell_type {kind:?}; expected markdown, code or raw"),
        ));
    }
    let source = source_text(fields.get("source"), index)?;
    match kind {
        "code" => {
            tally.code += 1;
            code_step(index, id, source, fields, language, tally)
        }
        "raw" => {
            tally.raw += 1;
            Ok(prose_step(id, source))
        }
        _ => {
            tally.markdown += 1;
            Ok(prose_step(id, source))
        }
    }
}

fn prose_step(id: String, text: String) -> Step {
    Step {
        prose: Some(text),
        ..bare_step(id)
    }
}

fn code_step(
    index: usize,
    id: String,
    source: String,
    fields: &Map<String, Value>,
    language: &str,
    tally: &mut Tally,
) -> Result<Step, ImportError> {
    let outputs: &[Value] = match fields.get("outputs") {
        None => &[],
        Some(Value::Array(list)) => list,
        Some(_) => return Err(invalid(index, "`outputs` is not an array")),
    };
    let mut imported = Vec::with_capacity(outputs.len());
    for (n, output) in outputs.iter().enumerate() {
        let entries = stored_outputs(index, output)?;
        let multi = entries.len() > 1;
        for (k, stored) in entries.into_iter().enumerate() {
            let out_id = if multi {
                format!("out-{n}-{k}")
            } else {
                format!("out-{n}")
            };
            tally.attachments.push(ImportedAttachment {
                step_id: id.clone(),
                output_type: stored.output_type,
                status: IMPORTED_STATUS.to_string(),
                summary: format!("{}, {} bytes", stored.media_type, stored.payload.len()),
            });
            imported.push(ImportedOutput {
                id: out_id,
                media_type: stored.media_type,
                sha256: sha256_hex(stored.payload.as_bytes()),
            });
        }
    }
    Ok(Step {
        inert: Some(Inert {
            language: language.to_string(),
            source,
        }),
        imported_outputs: imported,
        ..bare_step(id)
    })
}

fn stored_outputs(index: usize, output: &Value) -> Result<Vec<StoredOutput>, ImportError> {
    let fields = output
        .as_object()
        .ok_or_else(|| invalid(index, "an output is not a JSON object"))?;
    let output_type = fields
        .get("output_type")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid(index, "an output has no `output_type`"))?;
    let pairs: Vec<(String, String)> = match output_type {
        "stream" => vec![("text/plain".to_string(), text_field(fields, "text", index)?)],
        "error" => vec![(
            "text/plain".to_string(),
            format!(
                "{}: {}",
                str_field(fields, "ename"),
                str_field(fields, "evalue")
            ),
        )],
        "execute_result" | "display_data" => bundle_media(fields.get("data"), index)?,
        other => return Err(invalid(index, format!("unknown output_type {other:?}"))),
    };
    Ok(pairs
        .into_iter()
        .map(|(media_type, payload)| StoredOutput {
            output_type: output_type.to_string(),
            media_type,
            payload,
        })
        .collect())
}

fn text_field(fields: &Map<String, Value>, key: &str, index: usize) -> Result<String, ImportError> {
    match fields.get(key) {
        None => Ok(String::new()),
        Some(value) => joined(value).ok_or_else(|| {
            invalid(
                index,
                format!("`{key}` is neither a string nor an array of strings"),
            )
        }),
    }
}

fn str_field<'a>(fields: &'a Map<String, Value>, key: &str) -> &'a str {
    fields.get(key).and_then(Value::as_str).unwrap_or("")
}

/// True for MIME types that carry structured JSON values in nbformat (`application/json` or
/// structured syntax suffix `+json`, case-insensitive, ignoring optional `; params`).
fn is_json_media_type(media: &str) -> bool {
    let essence = media.split(';').next().unwrap_or(media).trim();
    essence.eq_ignore_ascii_case("application/json")
        || essence
            .as_bytes()
            .last_chunk::<5>()
            .is_some_and(|tail| tail.eq_ignore_ascii_case(b"+json"))
}

/// Every media type of a display bundle in deterministic lexical order, with its payload.
/// JSON media types (`application/json`, `*+json`) are serialised as compact JSON; every
/// other media type (`text/*`, `image/*`, `application/pdf`, ...) uses nbformat's multiline
/// string rule (`joined`), falling back to compact JSON only for non-string values.
fn bundle_media(data: Option<&Value>, index: usize) -> Result<Vec<(String, String)>, ImportError> {
    let bundle = match data {
        None => return Ok(vec![("text/plain".to_string(), String::new())]),
        Some(Value::Object(bundle)) => bundle,
        Some(_) => return Err(invalid(index, "`data` is not a JSON object")),
    };
    if bundle.is_empty() {
        return Ok(vec![("text/plain".to_string(), String::new())]);
    }
    let mut keys: Vec<&String> = bundle.keys().collect();
    keys.sort();
    let mut entries = Vec::with_capacity(keys.len());
    for media in keys {
        let value = &bundle[media];
        let payload = if is_json_media_type(media) {
            compact_json(value)
        } else {
            joined(value).unwrap_or_else(|| compact_json(value))
        };
        entries.push((media.clone(), payload));
    }
    Ok(entries)
}

/// A JSON value as compact text (no added whitespace). Serialising a `Value` cannot fail.
fn compact_json(value: &Value) -> String {
    value.to_string()
}

/// Render a notebook as YAML in the shape [`Notebook::from_yaml_str`] reads.
fn render_yaml(notebook: &Notebook) -> Result<String, ImportError> {
    let value =
        serde_json::to_value(notebook).map_err(|e| ImportError::InvalidJson(e.to_string()))?;
    let mut out = String::new();
    if let Value::Object(fields) = &value {
        emit_pairs(fields, 0, &mut out);
    }
    Ok(out)
}

fn emit_pairs(fields: &Map<String, Value>, indent: usize, out: &mut String) {
    // Sort keys explicitly so rendering is identical whether or not workspace
    // feature unification enables `serde_json/preserve_order` (`IndexMap`).
    let mut entries: Vec<(&String, &Value)> = fields.iter().collect();
    entries.sort_by(|(a, _), (b, _)| a.cmp(b));
    for (key, value) in entries {
        push_pad(out, indent);
        out.push_str(&key_text(key));
        out.push(':');
        match value {
            Value::Object(inner) if !inner.is_empty() => {
                out.push('\n');
                emit_pairs(inner, indent + 2, out);
            }
            Value::Array(items) if !items.is_empty() => {
                out.push('\n');
                emit_items(items, indent + 2, out);
            }
            // Scalars, `{}` and `[]` are all valid inline YAML (JSON is YAML flow syntax).
            other => {
                out.push(' ');
                out.push_str(&scalar_text(other));
                out.push('\n');
            }
        }
    }
}

fn emit_items(items: &[Value], indent: usize, out: &mut String) {
    for item in items {
        match item {
            Value::Object(inner) if !inner.is_empty() => {
                // The first key sits on the `- ` line; the rest align under it.
                let mut block = String::new();
                emit_pairs(inner, indent + 2, &mut block);
                push_pad(out, indent);
                out.push_str("- ");
                out.push_str(&block[indent + 2..]);
            }
            Value::Array(inner) if !inner.is_empty() => {
                push_pad(out, indent);
                out.push_str("-\n");
                emit_items(inner, indent + 2, out);
            }
            other => {
                push_pad(out, indent);
                out.push_str("- ");
                out.push_str(&scalar_text(other));
                out.push('\n');
            }
        }
    }
}

/// A scalar as YAML text. Strings go through [`yaml_quote_str`]; numbers, booleans and null
/// are already valid YAML as JSON prints them.
fn scalar_text(value: &Value) -> String {
    match value {
        Value::String(text) => yaml_quote_str(text),
        other => other.to_string(),
    }
}

/// True for code points a YAML double-quoted scalar must not carry raw: C0 and DEL, the C1
/// controls (which include U+0085 NEL), the Unicode line and paragraph separators, the byte
/// order mark, and the two non-characters U+FFFE and U+FFFF.
fn needs_unicode_escape(c: char) -> bool {
    c <= '\u{001F}'
        || c == '\u{007F}'
        || ('\u{0080}'..='\u{009F}').contains(&c)
        || matches!(
            c,
            '\u{2028}' | '\u{2029}' | '\u{FEFF}' | '\u{FFFE}' | '\u{FFFF}'
        )
}

/// A string as a YAML double-quoted scalar that reads back to the same text byte for byte.
/// `\` and `"` are escaped, the usual whitespace controls get their short escapes, and every
/// code point in [`needs_unicode_escape`] becomes `\uXXXX` with four uppercase hex digits.
fn yaml_quote_str(text: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if needs_unicode_escape(c) => {
                // Writing into a `String` cannot fail.
                let _ = write!(out, "\\u{:04X}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn push_pad(out: &mut String, indent: usize) {
    out.extend(std::iter::repeat_n(' ', indent));
}

/// Keys the schema writes are plain; anything else, and any word YAML 1.1 reads as a
/// non-string, is written as a JSON (double-quoted) string.
fn key_text(key: &str) -> String {
    const RESERVED: [&str; 7] = ["true", "false", "null", "yes", "no", "on", "off"];
    let starts_ok = key
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    let plain = starts_ok
        && key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        && !RESERVED.contains(&key);
    if plain {
        key.to_string()
    } else {
        yaml_quote_str(key)
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)] // `json!` expands to `to_value(..).unwrap()`
mod tests {
    use super::*;
    use crate::hash::is_sha256_hex;
    use crate::manifest::Registry;
    use crate::schema::StepKind;
    use crate::shapes::{check, CheckContext};
    use crate::{comply, ComplyConfig, VerifyOutcome};
    use serde_json::json;

    /// A complete nbformat 4 document around `cells`.
    fn notebook_json(cells: &Value) -> String {
        json!({
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": { "kernelspec": { "name": "python3", "language": "python" } },
            "cells": cells,
        })
        .to_string()
    }

    fn sample() -> String {
        notebook_json(&json!([
            { "cell_type": "markdown", "metadata": {}, "source": "# Title\n" },
            { "cell_type": "markdown", "metadata": {}, "source": ["Line one\n", "line two"] },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "source": ["print('hi')\n", "x = 1"],
                "outputs": [
                    { "output_type": "stream", "name": "stdout", "text": ["hi\n"] },
                    {
                        "output_type": "execute_result",
                        "execution_count": 1,
                        "metadata": {},
                        "data": { "text/plain": "1", "image/png": "iVBORw0KGgo=" }
                    },
                    {
                        "output_type": "error",
                        "ename": "ValueError",
                        "evalue": "bad",
                        "traceback": ["line 1"]
                    }
                ]
            },
            { "cell_type": "raw", "metadata": {}, "source": "raw text" }
        ]))
    }

    fn refusal(input: &str) -> ImportError {
        import_ipynb(input, "t").expect_err("the input must be refused")
    }

    fn registry_ctx(reg: &Registry) -> CheckContext<'_> {
        CheckContext {
            registry: reg,
            contract_ids: None,
        }
    }

    #[test]
    fn maps_each_cell_kind_to_its_step_kind() {
        let report = import_ipynb(&sample(), "study").expect("import");
        let steps = &report.notebook.steps;
        assert_eq!(steps.len(), 4);
        let ids: Vec<&str> = steps.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["cell_000", "cell_001", "cell_002", "cell_003"]);
        let kinds: Vec<Option<StepKind>> = steps.iter().map(Step::kind).collect();
        assert_eq!(
            kinds,
            [
                Some(StepKind::Prose),
                Some(StepKind::Prose),
                Some(StepKind::Inert),
                Some(StepKind::Prose),
            ]
        );
        assert_eq!(steps[0].prose.as_deref(), Some("# Title\n"));
        assert_eq!(steps[1].prose.as_deref(), Some("Line one\nline two"));
        assert_eq!(steps[3].prose.as_deref(), Some("raw text"));
        assert_eq!(
            steps[2].inert.as_ref().map(|i| i.source.as_str()),
            Some("print('hi')\nx = 1")
        );
        assert_eq!(
            steps[2].inert.as_ref().map(|i| i.language.as_str()),
            Some("python")
        );
        assert_eq!(
            (report.markdown_cells, report.code_cells, report.raw_cells),
            (2, 1, 1)
        );
    }

    #[test]
    fn stored_outputs_are_attachments_marked_not_reproduced() {
        let report = import_ipynb(&sample(), "study").expect("import");
        let got: Vec<(&str, &str, &str, &str)> = report
            .attachments
            .iter()
            .map(|a| {
                (
                    a.step_id.as_str(),
                    a.output_type.as_str(),
                    a.status.as_str(),
                    a.summary.as_str(),
                )
            })
            .collect();
        assert_eq!(
            got,
            [
                ("cell_002", "stream", IMPORTED_STATUS, "text/plain, 3 bytes"),
                (
                    "cell_002",
                    "execute_result",
                    IMPORTED_STATUS,
                    "image/png, 12 bytes"
                ),
                (
                    "cell_002",
                    "execute_result",
                    IMPORTED_STATUS,
                    "text/plain, 1 bytes"
                ),
                ("cell_002", "error", IMPORTED_STATUS, "text/plain, 15 bytes"),
            ]
        );
        assert!(report
            .attachments
            .iter()
            .all(|a| a.status == "imported, not reproduced"));
    }

    #[test]
    fn code_step_records_outputs_as_hashed_imported_outputs() {
        let report = import_ipynb(&sample(), "study").expect("import");
        let outputs = &report.notebook.steps[2].imported_outputs;
        assert_eq!(outputs.len(), 4);
        assert_eq!(outputs[0].id, "out-0");
        assert_eq!(outputs[0].media_type, "text/plain");
        assert_eq!(outputs[0].sha256, sha256_hex(b"hi\n"));
        assert_eq!(outputs[1].id, "out-1-0");
        assert_eq!(outputs[1].media_type, "image/png");
        assert_eq!(outputs[1].sha256, sha256_hex(b"iVBORw0KGgo="));
        assert_eq!(outputs[2].id, "out-1-1");
        assert_eq!(outputs[2].media_type, "text/plain");
        assert_eq!(outputs[2].sha256, sha256_hex(b"1"));
        assert_eq!(outputs[3].id, "out-2");
        assert_eq!(outputs[3].media_type, "text/plain");
        assert!(outputs.iter().all(|o| is_sha256_hex(&o.sha256)));
    }

    #[test]
    fn imported_notebook_is_a_clean_v1_draft() {
        let report = import_ipynb(&sample(), "My Notebook.ipynb").expect("import");
        let nb = &report.notebook;
        assert_eq!(nb.notebook, "My-Notebook");
        assert_eq!(nb.version, 1);
        assert_eq!(nb.state, State::Draft);
        assert!(nb.inputs.is_empty());
        assert!(nb.record.is_none());
        assert_eq!(nb.requires, Requires::default());
    }

    #[test]
    fn imported_notebook_passes_the_declaration_shapes() {
        let report = import_ipynb(&sample(), "study").expect("import");
        let reg = Registry::new();
        let shapes = check(&report.notebook, registry_ctx(&reg));
        assert!(shapes.is_ok(), "{:?}", shapes.violations);
    }

    #[test]
    fn yaml_reads_back_through_the_strict_parser() {
        let (yaml, report) = import_ipynb_to_yaml(&sample(), "study").expect("import");
        let back = Notebook::from_yaml_str(&yaml).expect("strict parse");
        assert_eq!(back, report.notebook);
        // Sorted top-level keys put `inputs:` before `notebook:` regardless of
        // `serde_json/preserve_order` feature unification.
        assert!(yaml.starts_with("inputs: []\n"), "{yaml}");
        assert!(yaml.contains("\nnotebook: \"study\"\n"), "{yaml}");
    }

    #[test]
    fn emit_pairs_sorts_keys_regardless_of_map_order() {
        let mut map = Map::new();
        map.insert("z_last".into(), Value::from(1));
        map.insert("a_first".into(), Value::from(2));
        map.insert("m_mid".into(), Value::from(3));
        let mut out = String::new();
        emit_pairs(&map, 0, &mut out);
        assert_eq!(out, "a_first: 2\nm_mid: 3\nz_last: 1\n");
    }

    #[test]
    fn yaml_rendering_is_deterministic() {
        let first = import_ipynb_to_yaml(&sample(), "study").expect("import").0;
        let second = import_ipynb_to_yaml(&sample(), "study").expect("import").0;
        assert_eq!(first, second);
    }

    #[test]
    fn empty_cells_import_cleanly() {
        let input = notebook_json(&json!([]));
        let (yaml, report) = import_ipynb_to_yaml(&input, "empty").expect("import");
        assert!(report.notebook.steps.is_empty());
        assert!(report.attachments.is_empty());
        assert_eq!(
            (report.markdown_cells, report.code_cells, report.raw_cells),
            (0, 0, 0)
        );
        assert_eq!(
            Notebook::from_yaml_str(&yaml).expect("parse"),
            report.notebook
        );
        let reg = Registry::new();
        assert!(check(&report.notebook, registry_ctx(&reg)).is_ok());
    }

    #[test]
    fn code_language_comes_from_the_kernelspec() {
        let input = json!({
            "nbformat": 4,
            "metadata": { "kernelspec": { "language": "R" } },
            "cells": [{ "cell_type": "code", "source": "x <- 1", "outputs": [] }],
        })
        .to_string();
        let report = import_ipynb(&input, "r-study").expect("import");
        assert_eq!(
            report.notebook.steps[0]
                .inert
                .as_ref()
                .map(|i| i.language.as_str()),
            Some("R")
        );
        let bare =
            json!({ "nbformat": 4, "cells": [{ "cell_type": "code", "source": "" }] }).to_string();
        let report = import_ipynb(&bare, "bare").expect("import");
        assert_eq!(
            report.notebook.steps[0]
                .inert
                .as_ref()
                .map(|i| i.language.as_str()),
            Some("python")
        );
    }

    #[test]
    fn display_bundle_preserves_all_media_types_in_lexical_order() {
        let input = notebook_json(&json!([{
            "cell_type": "code",
            "source": "",
            "outputs": [{
                "output_type": "display_data",
                "data": {
                    "text/html": ["<b>", "x</b>"],
                    "application/json": { "k": 1 },
                    "application/vnd.vegalite.v5+json": { "mark": "point" },
                    "image/png": ["iVBO", "Rw0K"]
                }
            }]
        }]));
        let report = import_ipynb(&input, "bundle").expect("import");
        let outs = &report.notebook.steps[0].imported_outputs;
        assert_eq!(outs.len(), 4);
        assert_eq!(outs[0].media_type, "application/json");
        assert_eq!(outs[0].sha256, sha256_hex(br#"{"k":1}"#));
        assert_eq!(outs[1].media_type, "application/vnd.vegalite.v5+json");
        assert_eq!(outs[1].sha256, sha256_hex(br#"{"mark":"point"}"#));
        assert_eq!(outs[2].media_type, "image/png");
        assert_eq!(outs[2].sha256, sha256_hex(b"iVBORw0K"));
        assert_eq!(outs[3].media_type, "text/html");
        assert_eq!(outs[3].sha256, sha256_hex(b"<b>x</b>"));
        assert_eq!(report.attachments[0].summary, "application/json, 7 bytes");
        assert_eq!(report.attachments[2].summary, "image/png, 8 bytes");
    }

    #[test]
    fn notebook_name_is_sanitised_and_falls_back() {
        let long = "a".repeat(200);
        let cases: Vec<(&str, String)> = vec![
            ("My Notebook.ipynb", "My-Notebook".to_string()),
            ("2024 study", "2024-study".to_string()),
            ("study!", "study".to_string()),
            ("MixedCase.Name", "MixedCase-Name".to_string()),
            ("under_score", "under_score".to_string()),
            ("!!!", FALLBACK_NAME.to_string()),
            ("", FALLBACK_NAME.to_string()),
            (long.as_str(), "a".repeat(MAX_NAME_LEN)),
        ];
        let reg = Registry::new();
        for (name, want) in cases {
            let report = import_ipynb(&notebook_json(&json!([])), name).expect("import");
            let id = report.notebook.notebook.as_str();
            assert_eq!(id, want, "name {name:?}");
            assert!(crate::shapes::is_id(id), "name {name:?} -> {id:?}");
            assert!(
                check(&report.notebook, registry_ctx(&reg)).is_ok(),
                "{name:?}"
            );
            let (yaml, _) = import_ipynb_to_yaml(&notebook_json(&json!([])), name).expect("yaml");
            assert_eq!(
                Notebook::from_yaml_str(&yaml).expect("strict parse"),
                report.notebook,
                "name {name:?}"
            );
        }
    }

    /// Every code point the YAML writer must escape, in markdown and code cell sources. The
    /// text must come back from the strict parser byte for byte.
    #[test]
    fn unicode_controls_survive_yaml_round_trip_exactly() {
        let hostile = "a\u{007F}b\u{0085}c\u{0090}d\u{2028}e\u{2029}f\u{FEFF}g\u{FFFE}h\u{FFFF}\
                       \u{0001}\t\r\n\\ \"quoted\" 'single' # not: a comment";
        let input = notebook_json(&json!([
            { "cell_type": "markdown", "source": hostile },
            { "cell_type": "code", "source": hostile, "outputs": [] },
        ]));
        let (yaml, report) = import_ipynb_to_yaml(&input, "unicode").expect("import");
        let back = Notebook::from_yaml_str(&yaml).expect("strict parse");
        assert_eq!(back, report.notebook);
        assert_eq!(back.steps[0].prose.as_deref(), Some(hostile));
        assert_eq!(
            back.steps[1].inert.as_ref().map(|i| i.source.as_str()),
            Some(hostile)
        );
        // No raw separator or DEL survives into the file; they are written as escapes.
        for raw in ['\u{007F}', '\u{0085}', '\u{2028}', '\u{2029}', '\u{FEFF}'] {
            assert!(!yaml.contains(raw), "raw {raw:?} leaked into YAML");
        }
        assert!(yaml.contains("\\u2028"), "{yaml}");
    }

    /// A `text/*` payload joins its array of strings; a JSON payload keeps its exact array
    /// text, so the hash is over `["a","b"]`, not over the joined `ab`.
    #[test]
    fn application_json_array_payload_keeps_exact_json_and_hash() {
        let input = notebook_json(&json!([{
            "cell_type": "code",
            "source": "",
            "outputs": [{
                "output_type": "display_data",
                "data": { "application/json": ["a", "b"] }
            }]
        }]));
        let report = import_ipynb(&input, "arr").expect("import");
        let out = &report.notebook.steps[0].imported_outputs[0];
        assert_eq!(out.media_type, "application/json");
        assert_eq!(out.sha256, sha256_hex(br#"["a","b"]"#));
        assert_ne!(out.sha256, sha256_hex(b"ab"));
        assert_eq!(report.attachments[0].summary, "application/json, 9 bytes");
    }

    /// `NB-IMPORT-001` planted defect: a code cell that would run a shell command and open a
    /// socket must be preserved verbatim as an `inert` step (never executed if an execution
    /// path were ever introduced) and rejected by `comply` with `ExitCode::GateRejected`.
    #[test]
    fn nb_import_001_planted_defect_stays_inert_and_fails_comply() {
        // Unique per-test temp dir (uses existing `tempfile` dev-dependency in Cargo.toml).
        let dir = tempfile::tempdir().expect("temp dir");
        let marker = dir.path().join("should-not-exist");
        let planted = format!(
            "import os; os.system(\"touch {}\")\n\
             import socket; socket.create_connection((\"example.invalid\", 80))",
            marker.display()
        );
        let planted = planted.as_str();
        let input = notebook_json(&json!([{
            "cell_type": "code",
            "execution_count": null,
            "metadata": {},
            "source": planted,
            "outputs": []
        }]));
        let report = import_ipynb(&input, "planted").expect("import");

        let step = report.notebook.step("cell_000").expect("cell_000");
        assert_eq!(step.kind(), Some(StepKind::Inert));
        assert_eq!(
            step.inert.as_ref().map(|i| i.source.as_str()),
            Some(planted)
        );
        assert!(!marker.exists(), "importing the notebook executed its cell");

        let reg = Registry::new();
        let verdict = comply(
            &report.notebook,
            registry_ctx(&reg),
            &[],
            VerifyOutcome::Error("not run"),
            &ComplyConfig::default(),
            &BTreeMap::new(),
        );
        assert!(!verdict.is_ok());
        assert_eq!(verdict.exit_code(), ExitCode::GateRejected);
        assert!(
            verdict
                .failures
                .iter()
                .any(|f| f.part == "lint" && f.message.contains("inert step")),
            "{:?}",
            verdict.failures
        );
    }

    #[test]
    fn every_refusal_is_typed_and_exits_4() {
        let cell = |c: Value| notebook_json(&json!([c]));
        let cases: Vec<(String, &str)> = vec![
            ("{".into(), "InvalidJson"),
            ("[]".into(), "InvalidJson"),
            (json!({ "cells": [] }).to_string(), "UnsupportedNbformat"),
            (
                json!({ "nbformat": 3, "cells": [] }).to_string(),
                "UnsupportedNbformat",
            ),
            (
                json!({ "nbformat": 5, "cells": [] }).to_string(),
                "UnsupportedNbformat",
            ),
            (
                json!({ "nbformat": "4", "cells": [] }).to_string(),
                "UnsupportedNbformat",
            ),
            (json!({ "nbformat": 4 }).to_string(), "MissingCells"),
            (
                json!({ "nbformat": 4, "cells": {} }).to_string(),
                "MissingCells",
            ),
            (
                cell(json!({ "cell_type": "heading", "source": "" })),
                "InvalidCell",
            ),
            (cell(json!("not an object")), "InvalidCell"),
            (cell(json!({ "source": "" })), "InvalidCell"),
            (
                cell(json!({ "cell_type": "markdown", "source": 7 })),
                "InvalidCell",
            ),
            (
                cell(json!({ "cell_type": "markdown", "source": ["ok", 7] })),
                "InvalidCell",
            ),
            (cell(json!({ "cell_type": "markdown" })), "InvalidCell"),
            (
                cell(json!({ "cell_type": "code", "source": "", "outputs": {} })),
                "InvalidCell",
            ),
            (
                cell(json!({ "cell_type": "code", "source": "", "outputs": ["x"] })),
                "InvalidCell",
            ),
            (
                cell(
                    json!({ "cell_type": "code", "source": "", "outputs": [{ "output_type": "update" }] }),
                ),
                "InvalidCell",
            ),
            (
                cell(
                    json!({ "cell_type": "code", "source": "", "outputs": [{ "output_type": "display_data", "data": [] }] }),
                ),
                "InvalidCell",
            ),
        ];
        for (input, want) in cases {
            let err = refusal(&input);
            assert_eq!(err.exit_code(), ExitCode::InputUnusable, "{input}");
            assert_eq!(variant(&err), want, "{input} -> {err}");
            assert!(!err.to_string().is_empty());
        }
    }

    fn variant(err: &ImportError) -> &'static str {
        match err {
            ImportError::InvalidJson(_) => "InvalidJson",
            ImportError::UnsupportedNbformat { .. } => "UnsupportedNbformat",
            ImportError::MissingCells => "MissingCells",
            ImportError::InvalidCell { .. } => "InvalidCell",
        }
    }

    #[test]
    fn refusals_carry_the_offending_value() {
        assert_eq!(
            refusal(&json!({ "nbformat": 3, "cells": [] }).to_string()),
            ImportError::UnsupportedNbformat { found: Some(3) }
        );
        assert_eq!(
            refusal(&json!({ "nbformat": 4.0, "cells": [] }).to_string()),
            ImportError::UnsupportedNbformat { found: None }
        );
        assert_eq!(
            refusal(&notebook_json(&json!([
                { "cell_type": "markdown", "source": "fine" },
                { "cell_type": "heading", "source": "" }
            ])))
            .to_string(),
            "cell 1: unknown cell_type \"heading\"; expected markdown, code or raw"
        );
    }

    #[test]
    fn a_bad_cell_refuses_the_whole_notebook() {
        // A bad cell anywhere refuses the whole notebook: no partial report escapes.
        let input = notebook_json(&json!([
            { "cell_type": "code", "source": "print(1)", "outputs": [] },
            { "cell_type": "markdown", "source": 3 }
        ]));
        assert!(matches!(
            import_ipynb(&input, "partial"),
            Err(ImportError::InvalidCell { index: 1, .. })
        ));
    }

    #[test]
    fn nbformat_minor_and_extra_keys_are_ignored() {
        let input = json!({
            "nbformat": 4,
            "nbformat_minor": 99,
            "future_key": { "anything": true },
            "cells": [{ "cell_type": "markdown", "source": "ok", "id": "abc" }],
        })
        .to_string();
        let report = import_ipynb(&input, "future").expect("import");
        assert_eq!(report.notebook.steps[0].prose.as_deref(), Some("ok"));
    }
}
