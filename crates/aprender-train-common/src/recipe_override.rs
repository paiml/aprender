//! Dotted `--set key=value` recipe overrides and `--secret` redaction (`#8662` Track A PR 8–9).

use serde_json::{Map, Number, Value};
use std::fmt;

/// Secret string wrapper that always renders as `<redacted>` in `Debug` and `Display`.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretValue(String);

impl SecretValue {
    /// Creates a new secret value, refusing empty secrets.
    pub fn new(raw: impl Into<String>) -> Result<Self, String> {
        let s = raw.into();
        if s.is_empty() {
            return Err("secret value must not be empty".into());
        }
        Ok(Self(s))
    }

    /// Exposes the underlying secret bytes strictly for controlled sink usage.
    #[must_use]
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for SecretValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

impl fmt::Display for SecretValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

/// Redacts every secret value from `text` by replacing it with `<redacted>`.
#[must_use]
pub fn redact_secrets(text: &str, secrets: &[&SecretValue]) -> String {
    let mut out = text.to_string();
    let mut ordered: Vec<&str> = secrets.iter().map(|s| s.expose()).collect();
    ordered.sort_by_key(|s| std::cmp::Reverse(s.len()));
    for secret in ordered {
        if !secret.is_empty() {
            out = out.replace(secret, "<redacted>");
        }
    }
    out
}

fn is_valid_segment(seg: &str) -> bool {
    !seg.is_empty()
        && !seg.contains('\0')
        && !seg.chars().any(char::is_whitespace)
        && !matches!(seg, "__proto__" | "constructor" | "prototype")
}

/// Parses a single `--set dotted.path=value` expression into validated path segments and a typed JSON value.
pub fn parse_set_override(raw: &str) -> Result<(Vec<String>, Value), String> {
    let (lhs, rhs) = raw
        .split_once('=')
        .ok_or_else(|| format!("--set override must have 'key=value' form: '{raw}'"))?;
    if lhs.is_empty() {
        return Err("override key path must not be empty".into());
    }
    let path: Result<Vec<String>, String> = lhs
        .split('.')
        .map(|seg| {
            if is_valid_segment(seg) {
                Ok(seg.to_string())
            } else {
                Err(format!("invalid override path segment '{seg}' in '{lhs}'"))
            }
        })
        .collect();
    Ok((path?, parse_typed_value(rhs)?))
}

fn is_integer_literal(s: &str) -> bool {
    let digits = s
        .strip_prefix('-')
        .or_else(|| s.strip_prefix('+'))
        .unwrap_or(s);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn parse_int_literal(trimmed: &str, raw: &str) -> Result<Value, String> {
    if let Ok(i) = trimmed.parse::<i64>() {
        return Ok(Value::Number(Number::from(i)));
    }
    if let Ok(u) = trimmed.parse::<u64>() {
        return Ok(Value::Number(Number::from(u)));
    }
    Err(format!(
        "integer overflow refused in --set override: '{raw}'"
    ))
}

fn parse_float_literal(trimmed: &str, raw: &str) -> Option<Result<Value, String>> {
    let f = trimmed.parse::<f64>().ok()?;
    if !f.is_finite() {
        return Some(Err(format!(
            "non-finite float refused in --set override: '{raw}'"
        )));
    }
    Some(
        Number::from_f64(f)
            .map(Value::Number)
            .ok_or_else(|| format!("unrepresentable float in --set override: '{raw}'")),
    )
}

fn parse_numeric_or_literal(trimmed: &str, raw: &str) -> Option<Result<Value, String>> {
    match trimmed {
        "true" => return Some(Ok(Value::Bool(true))),
        "false" => return Some(Ok(Value::Bool(false))),
        "null" => return Some(Ok(Value::Null)),
        _ => {}
    }
    if is_integer_literal(trimmed) {
        return Some(parse_int_literal(trimmed, raw));
    }
    parse_float_literal(trimmed, raw)
}

fn looks_like_json_container(s: &str) -> bool {
    (s.starts_with('"') && s.ends_with('"'))
        || (s.starts_with('[') && s.ends_with(']'))
        || (s.starts_with('{') && s.ends_with('}'))
}

fn parse_typed_value(rhs: &str) -> Result<Value, String> {
    let trimmed = rhs.trim();
    if let Some(res) = parse_numeric_or_literal(trimmed, rhs) {
        return res;
    }
    if looks_like_json_container(trimmed) {
        return serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON literal in --set override '{rhs}': {e}"));
    }
    Ok(Value::String(rhs.to_string()))
}

/// Applies `--set key=value` overrides onto a mutable JSON recipe document.
pub fn apply_set_overrides(root: &mut Value, overrides: &[String]) -> Result<(), String> {
    if !root.is_object() {
        return Err("recipe root must be a JSON object".into());
    }
    for raw in overrides {
        let (path, val) = parse_set_override(raw)?;
        let mut cursor = root as &mut Value;
        for (idx, seg) in path.iter().enumerate() {
            let is_last = idx + 1 == path.len();
            let map = cursor
                .as_object_mut()
                .ok_or_else(|| format!("cannot traverse non-object at segment '{seg}'"))?;
            if is_last {
                map.insert(seg.clone(), val);
                break;
            }
            cursor = map
                .entry(seg.clone())
                .or_insert_with(|| Value::Object(Map::new()));
        }
    }
    Ok(())
}
