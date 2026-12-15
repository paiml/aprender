//! PVG-S5: Artifact/config evidence runner parsing YAML, JSON, and TOML into typed RDF triples
//! with exact `file:line:col` parse error reporting (zero extra crate dependencies).

use provable_contracts::ontology::rdf::{iri_path, Graph, Term, RDF_TYPE};
use serde_json::Value;

use crate::{GradeError, GRADE_NS};

fn iri(local: &str) -> String {
    format!("{GRADE_NS}{local}")
}

/// Supported artifact/configuration document formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactFormat {
    Json,
    Yaml,
    Toml,
}

/// Parse a YAML, JSON, or TOML artifact into a deterministic typed RDF graph.
///
/// Parse failures return `GradeError::Malformed` prefixed with `file:line:col:`.
pub fn parse_artifact_to_rdf(
    file: &str,
    content: &str,
    format: ArtifactFormat,
) -> Result<Graph, GradeError> {
    if file.trim().is_empty() {
        return Err(GradeError::Malformed(
            "artifact file name must be non-empty".into(),
        ));
    }
    let root_val = match format {
        ArtifactFormat::Json => serde_json::from_str::<Value>(content).map_err(|e| {
            GradeError::Malformed(format!("{file}:{}:{}: {e}", e.line(), e.column()))
        })?,
        ArtifactFormat::Yaml => serde_yaml::from_str::<Value>(content).map_err(|e| {
            let (line, col) = e.location().map_or((1, 1), |l| (l.line(), l.column()));
            GradeError::Malformed(format!("{file}:{line}:{col}: {e}"))
        })?,
        ArtifactFormat::Toml => parse_toml_value(file, content)?,
    };
    let mut g = Graph::new();
    let root = iri_path("grade/artifact", &[file]);
    g.insert(&root, RDF_TYPE, Term::iri(iri("ArtifactEvidence")));
    g.insert(&root, iri("sourceFile"), Term::string(file));
    emit_value(&mut g, &root, file, &[], &root_val);
    Ok(g)
}

/// Parse an artifact and emit canonical sorted N-Triples.
pub fn artifact_to_ntriples(
    file: &str,
    content: &str,
    format: ArtifactFormat,
) -> Result<String, GradeError> {
    let g = parse_artifact_to_rdf(file, content, format)?;
    Ok(g.to_ntriples())
}

fn escape_pointer_token(token: &str) -> String {
    token.replace('~', "~0").replace('/', "~1")
}

fn format_key_path(segments: &[String]) -> String {
    if segments.is_empty() {
        return "/".to_owned();
    }
    let mut out = String::new();
    for seg in segments {
        out.push('/');
        out.push_str(&escape_pointer_token(seg));
    }
    out
}

fn emit_value(g: &mut Graph, parent: &str, file: &str, segments: &[String], val: &Value) {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                let mut next = segments.to_vec();
                next.push(k.clone());
                emit_value(g, parent, file, &next, v);
            }
        }
        Value::Array(items) => {
            for (idx, v) in items.iter().enumerate() {
                let mut next = segments.to_vec();
                next.push(idx.to_string());
                emit_value(g, parent, file, &next, v);
            }
        }
        scalar => {
            let key_path = format_key_path(segments);
            let mut iri_segs: Vec<&str> = Vec::with_capacity(segments.len() + 1);
            iri_segs.push(file);
            for seg in segments {
                iri_segs.push(seg.as_str());
            }
            let entry = iri_path("grade/artifact/entry", &iri_segs);
            g.insert(parent, iri("entry"), Term::iri(&entry));
            g.insert(&entry, iri("keyPath"), Term::string(&key_path));
            let term = match scalar {
                Value::Bool(b) => Term::boolean(*b),
                Value::Number(n) => {
                    if let Some(u) = n.as_u64() {
                        Term::integer(u)
                    } else if let Some(i) = n.as_i64() {
                        Term::Literal {
                            value: i.to_string(),
                            datatype: "http://www.w3.org/2001/XMLSchema#integer".into(),
                        }
                    } else if let Some(f) = n.as_f64() {
                        Term::double(f)
                    } else {
                        Term::string(n.to_string())
                    }
                }
                Value::String(s) => Term::string(s),
                Value::Null => Term::iri(iri("Null")),
                Value::Array(_) | Value::Object(_) => unreachable!(),
            };
            g.insert(&entry, iri("value"), term);
        }
    }
}

fn parse_toml_value(file: &str, input: &str) -> Result<Value, GradeError> {
    let mut root = serde_json::Map::new();
    let mut section: Option<String> = None;
    for (idx, raw) in input.lines().enumerate() {
        parse_toml_line(file, idx + 1, raw.trim(), &mut section, &mut root)?;
    }
    Ok(Value::Object(root))
}

fn parse_toml_line(
    file: &str,
    line_no: usize,
    line: &str,
    section: &mut Option<String>,
    root: &mut serde_json::Map<String, Value>,
) -> Result<(), GradeError> {
    if line.is_empty() || line.starts_with('#') {
        return Ok(());
    }
    if let Some(rest) = line.strip_prefix('[') {
        let sec = rest
            .strip_suffix(']')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                GradeError::Malformed(format!("{file}:{line_no}:1: invalid table header"))
            })?;
        *section = Some(sec.to_owned());
        root.entry(sec.to_owned())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
        return Ok(());
    }
    let eq = line.find('=').ok_or_else(|| {
        GradeError::Malformed(format!("{file}:{line_no}:1: expected `key = value`"))
    })?;
    let (key, val_str) = (line[..eq].trim(), line[eq + 1..].trim());
    if key.is_empty() || val_str.is_empty() {
        return Err(GradeError::Malformed(format!(
            "{file}:{line_no}:{}: empty key or value",
            eq + 1
        )));
    }
    let val = parse_toml_scalar(file, line_no, eq + 2, val_str)?;
    insert_toml_entry(file, line_no, section.as_deref(), root, key, val)?;
    Ok(())
}

fn insert_toml_entry(
    file: &str,
    line_no: usize,
    section: Option<&str>,
    root: &mut serde_json::Map<String, Value>,
    key: &str,
    val: Value,
) -> Result<(), GradeError> {
    let target = if let Some(Value::Object(map)) = section.and_then(|s| root.get_mut(s)) {
        map
    } else {
        root
    };
    if target.contains_key(key) {
        return Err(GradeError::Malformed(format!(
            "{file}:{line_no}:1: duplicate TOML key `{key}`"
        )));
    }
    target.insert(key.to_owned(), val);
    Ok(())
}

fn parse_toml_scalar(file: &str, line: usize, col: usize, s: &str) -> Result<Value, GradeError> {
    if s == "true" {
        return Ok(Value::Bool(true));
    }
    if s == "false" {
        return Ok(Value::Bool(false));
    }
    if let Some(inner) = s.strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
        return Ok(Value::String(inner.to_owned()));
    }
    if let Ok(u) = s.parse::<u64>() {
        return Ok(Value::Number(u.into()));
    }
    if let Ok(i) = s.parse::<i64>() {
        return Ok(Value::Number(i.into()));
    }
    if let Ok(f) = s.parse::<f64>() {
        if let Some(num) = serde_json::Number::from_f64(f) {
            return Ok(Value::Number(num));
        }
    }
    Err(GradeError::Malformed(format!(
        "{file}:{line}:{col}: invalid TOML value `{s}`"
    )))
}
