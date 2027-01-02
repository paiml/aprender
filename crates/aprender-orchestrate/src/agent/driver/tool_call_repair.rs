//! Lexer-based deterministic tool-call JSON repair and whole-batch JSON Schema validation.
//!
//! Security invariants:
//! - Pure-Rust lexical token scanner (zero regex, zero speculative brace insertion).
//! - Rejects duplicate JSON object keys fail-closed before deserialization.
//! - Idempotent (`repair(repair(x)) == repair(x)`), size-bounded, depth-bounded,
//!   with BLAKE3 audit digest of both original and repaired bytes.
//! - Fail-closed JSON Schema subset compiler (`compile_schema`) rejecting unsupported
//!   keywords (`$ref`, `$dynamicRef`, `if`/`then`/`else`, `patternProperties`, etc.).
//! - Whole-batch atomic validation before executing any tool: rejects duplicate
//!   `tool_call_id`s, sets `all_accepted = false` if any call fails, and emits a
//!   deterministic verdict for every `tool_call_id`.

use crate::agent::driver::ToolDefinition;
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Maximum raw JSON input bytes accepted by [`repair_tool_json`].
pub const MAX_REPAIR_INPUT_BYTES: usize = 256 * 1024;

/// Maximum raw JSON input bytes accepted by [`reject_duplicate_json_keys`].
pub const MAX_JSON_KEY_SCAN_BYTES: usize = 1024 * 1024;

/// Maximum JSON container nesting depth permitted during validation.
pub const MAX_JSON_DEPTH: usize = 64;

/// Maximum JSON Schema nesting depth permitted by [`compile_schema`].
pub const MAX_SCHEMA_DEPTH: usize = 32;

const ALLOWED_SCHEMA_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "const",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "minItems",
    "maxItems",
    "anyOf",
    "oneOf",
    "description",
    "title",
    "default",
];

const VALID_JSON_SCHEMA_TYPES: &[&str] =
    &["object", "array", "string", "integer", "number", "boolean", "null"];

/// Audit record capturing exact original vs repaired input digests and transforms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairAudit {
    /// BLAKE3 hex digest of original raw bytes.
    pub original_blake3: String,
    /// BLAKE3 hex digest of repaired bytes.
    pub repaired_blake3: String,
    /// Ordered list of lexical transformations applied.
    pub transformations: Vec<String>,
    /// True iff repaired bytes differ from original.
    pub modified: bool,
}

/// Output of [`repair_tool_json`].
#[derive(Debug, Clone, PartialEq)]
pub struct RepairedJson {
    /// Parsed JSON value.
    pub value: Value,
    /// Canonical repaired JSON text.
    pub repaired_text: String,
    /// Audit trail of lexical transforms applied.
    pub audit: RepairAudit,
}

/// Errors returned by [`repair_tool_json`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RepairError {
    /// Input exceeded size limit.
    InputTooLarge(usize),
    /// Nesting depth exceeded [`MAX_JSON_DEPTH`].
    DepthExceeded(usize),
    /// Duplicate key detected in a JSON object.
    DuplicateKey(String),
    /// Lexical repair could not yield valid JSON.
    InvalidJson(String),
}

impl fmt::Display for RepairError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooLarge(n) => {
                write!(f, "tool-call JSON length {n} exceeds limit {MAX_REPAIR_INPUT_BYTES}")
            }
            Self::DepthExceeded(d) => {
                write!(f, "tool-call JSON nesting depth {d} exceeds limit {MAX_JSON_DEPTH}")
            }
            Self::DuplicateKey(k) => write!(f, "duplicate JSON object key '{k}'"),
            Self::InvalidJson(msg) => write!(f, "invalid tool-call JSON: {msg}"),
        }
    }
}

impl std::error::Error for RepairError {}

fn strip_markdown_fence(raw: &str) -> (&str, bool) {
    let trimmed = raw.trim();
    if !trimmed.starts_with("```") {
        return (raw, false);
    }
    let Some(first_nl) = trimmed.find('\n') else {
        return (raw, false);
    };
    let after_open = &trimmed[first_nl + 1..];
    let Some(stripped) = after_open.trim_end().strip_suffix("```") else {
        return (raw, false);
    };
    (stripped.trim(), true)
}

fn push_escaped_ctrl(out: &mut String, ch: char) {
    match ch {
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        c => {
            use std::fmt::Write as _;
            let _ = write!(out, "\\u{:04x}", c as u32);
        }
    }
}

/// Lexer pass 1: escape raw unescaped control chars strictly inside JSON string literals.
fn escape_controls_in_strings(input: &str) -> (String, bool) {
    let mut out = String::with_capacity(input.len());
    let mut in_string = false;
    let mut escaped = false;
    let mut changed = false;

    for ch in input.chars() {
        if !in_string {
            if ch == '"' {
                in_string = true;
            }
            out.push(ch);
            continue;
        }
        if escaped {
            escaped = false;
            out.push(ch);
        } else if ch == '\\' {
            escaped = true;
            out.push(ch);
        } else if ch == '"' {
            in_string = false;
            out.push(ch);
        } else if (ch as u32) < 0x20 {
            push_escaped_ctrl(&mut out, ch);
            changed = true;
        } else {
            out.push(ch);
        }
    }
    (out, changed)
}

fn next_non_ws_byte(bytes: &[u8], start: usize) -> Option<u8> {
    bytes[start..].iter().copied().find(|b| !b.is_ascii_whitespace())
}

fn advance_string_byte(b: u8, in_string: &mut bool, escaped: &mut bool) {
    if *escaped {
        *escaped = false;
    } else if b == b'\\' {
        *escaped = true;
    } else if b == b'"' {
        *in_string = false;
    }
}

/// Lexer pass 2: strip trailing commas immediately preceding `}` or `]` outside strings.
fn strip_trailing_commas(input: &str) -> (String, bool) {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut in_string = false;
    let mut escaped = false;
    let mut changed = false;

    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            advance_string_byte(b, &mut in_string, &mut escaped);
            out.push(b);
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push(b);
        } else if b == b',' && matches!(next_non_ws_byte(bytes, i + 1), Some(b'}' | b']')) {
            changed = true;
        } else {
            out.push(b);
        }
    }
    let text = String::from_utf8(out).unwrap_or_else(|_| input.to_string());
    (text, changed)
}

fn scan_json_string(bytes: &[u8], pos: &mut usize) -> Result<String, RepairError> {
    let start = *pos;
    *pos += 1; // skip opening '"'
    let mut escaped = false;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        *pos += 1;
        if escaped {
            escaped = false;
        } else if b == b'\\' {
            escaped = true;
        } else if b == b'"' {
            let slice = std::str::from_utf8(&bytes[start..*pos])
                .map_err(|e| RepairError::InvalidJson(e.to_string()))?;
            return serde_json::from_str::<String>(slice)
                .map_err(|e| RepairError::InvalidJson(e.to_string()));
        }
    }
    Err(RepairError::InvalidJson("unterminated string".to_string()))
}

enum Frame {
    Object { keys: BTreeSet<String>, expect_key: bool },
    Array,
}

fn handle_frame_punct(b: u8, stack: &mut Vec<Frame>) -> Result<(), RepairError> {
    match b {
        b'{' => {
            if stack.len() >= MAX_JSON_DEPTH {
                return Err(RepairError::DepthExceeded(stack.len() + 1));
            }
            stack.push(Frame::Object { keys: BTreeSet::new(), expect_key: true });
        }
        b'[' => {
            if stack.len() >= MAX_JSON_DEPTH {
                return Err(RepairError::DepthExceeded(stack.len() + 1));
            }
            stack.push(Frame::Array);
        }
        b'}' | b']' => {
            stack.pop();
        }
        b',' => {
            if let Some(Frame::Object { expect_key, .. }) = stack.last_mut() {
                *expect_key = true;
            }
        }
        b':' => {
            if let Some(Frame::Object { expect_key, .. }) = stack.last_mut() {
                *expect_key = false;
            }
        }
        _ => {}
    }
    Ok(())
}

fn record_object_key(stack: &mut [Frame], key: String) -> Result<(), RepairError> {
    if let Some(Frame::Object { keys, expect_key }) = stack.last_mut() {
        if *expect_key && !keys.insert(key.clone()) {
            return Err(RepairError::DuplicateKey(key));
        }
    }
    Ok(())
}

/// Pure-Rust single-pass JSON duplicate-object-key checker (size- and depth-bounded).
pub fn reject_duplicate_json_keys(raw: &str) -> Result<(), RepairError> {
    if raw.len() > MAX_JSON_KEY_SCAN_BYTES {
        return Err(RepairError::InputTooLarge(raw.len()));
    }
    let bytes = raw.as_bytes();
    let mut pos = 0usize;
    let mut stack: Vec<Frame> = Vec::new();
    while pos < bytes.len() {
        let b = bytes[pos];
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if b == b'"' {
            let s = scan_json_string(bytes, &mut pos)?;
            record_object_key(&mut stack, s)?;
            continue;
        }
        handle_frame_punct(b, &mut stack)?;
        pos += 1;
    }
    Ok(())
}

fn check_depth(val: &Value, container_depth: usize) -> Result<(), RepairError> {
    match val {
        Value::Array(items) => {
            let next = container_depth + 1;
            if next > MAX_JSON_DEPTH {
                return Err(RepairError::DepthExceeded(next));
            }
            for item in items {
                check_depth(item, next)?;
            }
        }
        Value::Object(map) => {
            let next = container_depth + 1;
            if next > MAX_JSON_DEPTH {
                return Err(RepairError::DepthExceeded(next));
            }
            for v in map.values() {
                check_depth(v, next)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Deterministically repair bounded syntactic flaws in tool-call JSON without
/// mutating decoded string values or inserting speculative braces.
pub fn repair_tool_json(raw: &str) -> Result<RepairedJson, RepairError> {
    if raw.len() > MAX_REPAIR_INPUT_BYTES {
        return Err(RepairError::InputTooLarge(raw.len()));
    }
    let original_blake3 = blake3::hash(raw.as_bytes()).to_hex().to_string();
    let mut transforms = Vec::new();

    let (step1, stripped_fence) = strip_markdown_fence(raw);
    if stripped_fence {
        transforms.push("strip_markdown_fence".to_string());
    }
    let (step2, escaped_ctrl) = escape_controls_in_strings(step1);
    if escaped_ctrl {
        transforms.push("escape_string_controls".to_string());
    }
    let (step3, stripped_comma) = strip_trailing_commas(&step2);
    if stripped_comma {
        transforms.push("strip_trailing_comma".to_string());
    }

    reject_duplicate_json_keys(&step3)?;
    let value: Value =
        serde_json::from_str(&step3).map_err(|e| RepairError::InvalidJson(e.to_string()))?;
    check_depth(&value, 0)?;

    let repaired_blake3 = blake3::hash(step3.as_bytes()).to_hex().to_string();
    let modified = step3 != raw;
    Ok(RepairedJson {
        value,
        repaired_text: step3,
        audit: RepairAudit {
            original_blake3,
            repaired_blake3,
            transformations: transforms,
            modified,
        },
    })
}

fn validate_schema_type_keyword(type_val: &Value, path: &str) -> Result<(), String> {
    match type_val {
        Value::String(s) => {
            if !VALID_JSON_SCHEMA_TYPES.contains(&s.as_str()) {
                return Err(format!("{path}.type: invalid JSON Schema type '{s}'"));
            }
            Ok(())
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err(format!("{path}.type: type array must not be empty"));
            }
            for (i, item) in arr.iter().enumerate() {
                let Some(s) = item.as_str() else {
                    return Err(format!("{path}.type[{i}]: must be a type name string"));
                };
                if !VALID_JSON_SCHEMA_TYPES.contains(&s) {
                    return Err(format!("{path}.type[{i}]: invalid JSON Schema type '{s}'"));
                }
            }
            Ok(())
        }
        _ => Err(format!("{path}.type: must be a string or array of type strings")),
    }
}

fn compile_required_and_enum(
    obj: &serde_json::Map<String, Value>,
    path: &str,
) -> Result<(), String> {
    if let Some(req) = obj.get("required") {
        let arr = req.as_array().ok_or_else(|| format!("{path}.required: must be an array"))?;
        if let Some((i, _)) = arr.iter().enumerate().find(|(_, item)| !item.is_string()) {
            return Err(format!("{path}.required[{i}]: must be a string"));
        }
    }
    if let Some(en) = obj.get("enum") {
        let arr = en.as_array().ok_or_else(|| format!("{path}.enum: must be an array"))?;
        if arr.is_empty() {
            return Err(format!("{path}.enum: must not be empty"));
        }
    }
    Ok(())
}

fn compile_bound_and_meta_keywords(
    obj: &serde_json::Map<String, Value>,
    path: &str,
) -> Result<(), String> {
    for kw in ["minLength", "maxLength", "minItems", "maxItems"] {
        if obj.get(kw).is_some_and(|v| v.as_u64().is_none()) {
            return Err(format!("{path}.{kw}: must be a non-negative integer"));
        }
    }
    for kw in ["minimum", "maximum"] {
        if obj.get(kw).is_some_and(|v| !v.is_number() || v.as_f64().is_none()) {
            return Err(format!("{path}.{kw}: must be a finite number"));
        }
    }
    for kw in ["description", "title"] {
        if obj.get(kw).is_some_and(|v| !v.is_string()) {
            return Err(format!("{path}.{kw}: must be a string"));
        }
    }
    Ok(())
}

fn compile_schema_keywords(obj: &serde_json::Map<String, Value>, path: &str) -> Result<(), String> {
    if let Some(type_val) = obj.get("type") {
        validate_schema_type_keyword(type_val, path)?;
    }
    compile_required_and_enum(obj, path)?;
    compile_bound_and_meta_keywords(obj, path)
}

fn compile_schema_subnodes(
    obj: &serde_json::Map<String, Value>,
    depth: usize,
    path: &str,
) -> Result<(), String> {
    if let Some(props) = obj.get("properties") {
        let map =
            props.as_object().ok_or_else(|| format!("{path}.properties: must be an object"))?;
        for (k, sub) in map {
            compile_schema_at(sub, depth + 1, &format!("{path}.properties.{k}"))?;
        }
    }
    if let Some(add_props) = obj.get("additionalProperties") {
        match add_props {
            Value::Bool(_) => {}
            Value::Object(_) => {
                compile_schema_at(add_props, depth + 1, &format!("{path}.additionalProperties"))?;
            }
            _ => {
                return Err(format!(
                    "{path}.additionalProperties: must be a boolean or schema object"
                ));
            }
        }
    }
    if let Some(items) = obj.get("items") {
        compile_schema_at(items, depth + 1, &format!("{path}.items"))?;
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(branches) = obj.get(kw) {
            let arr =
                branches.as_array().ok_or_else(|| format!("{path}.{kw}: must be an array"))?;
            if arr.is_empty() {
                return Err(format!("{path}.{kw}: must not be empty"));
            }
            for (i, sub) in arr.iter().enumerate() {
                compile_schema_at(sub, depth + 1, &format!("{path}.{kw}[{i}]"))?;
            }
        }
    }
    Ok(())
}

fn compile_schema_at(schema: &Value, depth: usize, path: &str) -> Result<(), String> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(format!(
            "{path}: schema nesting depth {depth} exceeds limit {MAX_SCHEMA_DEPTH}"
        ));
    }
    let obj =
        schema.as_object().ok_or_else(|| format!("{path}: schema node must be a JSON object"))?;
    for key in obj.keys() {
        if !ALLOWED_SCHEMA_KEYWORDS.contains(&key.as_str()) {
            return Err(format!("{path}: unsupported JSON Schema keyword '{key}'"));
        }
    }
    compile_schema_keywords(obj, path)?;
    compile_schema_subnodes(obj, depth, path)
}

/// Fail-closed JSON Schema subset preflight compiler.
pub fn compile_schema(schema: &Value) -> Result<(), String> {
    compile_schema_at(schema, 1, "$")
}

fn matches_json_type(val: &Value, expected: &str) -> bool {
    match expected {
        "object" => val.is_object(),
        "array" => val.is_array(),
        "string" => val.is_string(),
        "integer" => val.as_i64().is_some() || val.as_u64().is_some(),
        "number" => val.is_number(),
        "boolean" => val.is_boolean(),
        "null" => val.is_null(),
        _ => false,
    }
}

fn validate_type_array(val: &Value, types: &[Value], path: &str) -> Result<(), String> {
    if types.is_empty() {
        return Err(format!("{path}.type: type array must not be empty"));
    }
    for item in types {
        let s =
            item.as_str().ok_or_else(|| format!("{path}.type: non-string entry in type array"))?;
        if !VALID_JSON_SCHEMA_TYPES.contains(&s) {
            return Err(format!("{path}.type: invalid JSON Schema type '{s}'"));
        }
    }
    let matched = types.iter().any(|t| t.as_str().is_some_and(|s| matches_json_type(val, s)));
    if !matched {
        return Err(format!("{path}: value did not match any expected type in {types:?}"));
    }
    Ok(())
}

fn validate_type_constraint(val: &Value, type_val: &Value, path: &str) -> Result<(), String> {
    match type_val {
        Value::String(expected_type) => {
            if !matches_json_type(val, expected_type) {
                return Err(format!("{path}: expected type '{expected_type}'"));
            }
            Ok(())
        }
        Value::Array(types) => validate_type_array(val, types, path),
        _ => Err(format!("{path}.type: invalid type specification")),
    }
}

fn validate_string_bounds(s: &str, schema: &Value, path: &str) -> Result<(), String> {
    let len = s.chars().count() as u64;
    if let Some(min_l) = schema.get("minLength").and_then(Value::as_u64) {
        if len < min_l {
            return Err(format!("{path}: string length {len} < minLength {min_l}"));
        }
    }
    if let Some(max_l) = schema.get("maxLength").and_then(Value::as_u64) {
        if len > max_l {
            return Err(format!("{path}: string length {len} > maxLength {max_l}"));
        }
    }
    Ok(())
}

fn compare_json_numbers(a: &Number, b: &Number) -> Option<Ordering> {
    if let (Some(ai), Some(bi)) = (a.as_i64(), b.as_i64()) {
        return Some(ai.cmp(&bi));
    }
    if let (Some(au), Some(bu)) = (a.as_u64(), b.as_u64()) {
        return Some(au.cmp(&bu));
    }
    if let (Some(ai), Some(bu)) = (a.as_i64(), b.as_u64()) {
        return if ai < 0 { Some(Ordering::Less) } else { Some((ai as u64).cmp(&bu)) };
    }
    if let (Some(au), Some(bi)) = (a.as_u64(), b.as_i64()) {
        return if bi < 0 { Some(Ordering::Greater) } else { Some(au.cmp(&(bi as u64))) };
    }
    a.as_f64().zip(b.as_f64()).and_then(|(af, bf)| af.partial_cmp(&bf))
}

fn validate_number_bounds(n: &Number, schema: &Value, path: &str) -> Result<(), String> {
    if let Some(Value::Number(min_v)) = schema.get("minimum") {
        if matches!(compare_json_numbers(n, min_v), Some(Ordering::Less) | None) {
            return Err(format!("{path}: number {n} < minimum {min_v}"));
        }
    }
    if let Some(Value::Number(max_v)) = schema.get("maximum") {
        if matches!(compare_json_numbers(n, max_v), Some(Ordering::Greater) | None) {
            return Err(format!("{path}: number {n} > maximum {max_v}"));
        }
    }
    Ok(())
}

fn validate_scalar_bounds(val: &Value, schema: &Value, path: &str) -> Result<(), String> {
    if let Some(s) = val.as_str() {
        validate_string_bounds(s, schema, path)?;
    }
    if let Value::Number(n) = val {
        validate_number_bounds(n, schema, path)?;
    }
    Ok(())
}

fn validate_combinators(val: &Value, schema: &Value, path: &str) -> Result<(), String> {
    if let Some(any_of) = schema.get("anyOf").and_then(Value::as_array) {
        let matched = any_of.iter().any(|sub| validate_node(val, sub, path).is_ok());
        if !matched {
            return Err(format!("{path}: value matched no branch of anyOf"));
        }
    }
    if let Some(one_of) = schema.get("oneOf").and_then(Value::as_array) {
        let count = one_of.iter().filter(|sub| validate_node(val, sub, path).is_ok()).count();
        if count != 1 {
            return Err(format!(
                "{path}: value matched {count} branches of oneOf (expected exactly 1)"
            ));
        }
    }
    Ok(())
}

fn validate_object_schema(
    val: &serde_json::Map<String, Value>,
    schema: &Value,
    path: &str,
) -> Result<(), String> {
    if let Some(req) = schema.get("required").and_then(Value::as_array) {
        for key in req.iter().filter_map(Value::as_str) {
            if !val.contains_key(key) {
                return Err(format!("{path}: missing required property '{key}'"));
            }
        }
    }
    let props = schema.get("properties").and_then(Value::as_object);
    let add_props = schema.get("additionalProperties");
    for (k, v) in val {
        let child_path = format!("{path}.{k}");
        if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
            validate_node(v, prop_schema, &child_path)?;
        } else {
            match add_props {
                None | Some(Value::Bool(true)) => {}
                Some(Value::Bool(false)) => {
                    return Err(format!("{child_path}: additional property '{k}' is forbidden"));
                }
                Some(sub @ Value::Object(_)) => {
                    validate_node(v, sub, &child_path)?;
                }
                Some(_) => {
                    return Err(format!(
                        "{path}.additionalProperties: must be a boolean or schema object"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn validate_array_items(items: &[Value], schema: &Value, path: &str) -> Result<(), String> {
    if let Some(min_i) = schema.get("minItems").and_then(Value::as_u64) {
        if (items.len() as u64) < min_i {
            return Err(format!("{path}: array len {} < minItems {min_i}", items.len()));
        }
    }
    if let Some(max_i) = schema.get("maxItems").and_then(Value::as_u64) {
        if (items.len() as u64) > max_i {
            return Err(format!("{path}: array len {} > maxItems {max_i}", items.len()));
        }
    }
    let Some(item_schema) = schema.get("items") else {
        return Ok(());
    };
    for (idx, item) in items.iter().enumerate() {
        validate_node(item, item_schema, &format!("{path}[{idx}]"))?;
    }
    Ok(())
}

fn validate_node(val: &Value, schema: &Value, path: &str) -> Result<(), String> {
    if let Some(type_val) = schema.get("type") {
        validate_type_constraint(val, type_val, path)?;
    }
    if let Some(const_val) = schema.get("const") {
        if val != const_val {
            return Err(format!("{path}: value does not equal required const"));
        }
    }
    if let Some(enum_vals) = schema.get("enum").and_then(Value::as_array) {
        if !enum_vals.iter().any(|allowed| allowed == val) {
            return Err(format!("{path}: value is not in allowed enum"));
        }
    }
    validate_scalar_bounds(val, schema, path)?;
    validate_combinators(val, schema, path)?;
    match val {
        Value::Object(map) => validate_object_schema(map, schema, path),
        Value::Array(items) => validate_array_items(items, schema, path),
        _ => Ok(()),
    }
}

/// Fail-closed preflight compilation + recursive validation of `val` against `schema`.
pub fn validate_value_against_schema(
    val: &Value,
    schema: &Value,
    path: &str,
) -> Result<(), String> {
    compile_schema(schema)?;
    validate_node(val, schema, path)
}

/// Raw tool call emitted by a model before lexical repair and schema validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawToolCall {
    /// Tool call ID.
    pub id: String,
    /// Requested tool name.
    pub name: String,
    /// Raw JSON arguments string.
    pub raw_arguments: String,
}

/// Validation verdict for one tool call in a batch.
#[derive(Debug, Clone, PartialEq)]
pub enum CallVerdict {
    /// Validated and ready to execute.
    Accepted {
        /// Tool call ID.
        tool_call_id: String,
        /// Canonical tool name.
        tool_name: String,
        /// Repaired and schema-validated JSON value.
        arguments: Value,
        /// Repair audit trail.
        audit: RepairAudit,
    },
    /// Rejected before execution; must be emitted as an error tool result.
    Rejected {
        /// Tool call ID.
        tool_call_id: String,
        /// Requested tool name.
        tool_name: String,
        /// Structured rejection reason.
        reason: String,
    },
}

/// Outcome of whole-batch validation before executing any tool.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchValidationOutcome {
    /// One verdict per input call, in exact emitted order.
    pub verdicts: Vec<CallVerdict>,
    /// True iff EVERY call in the batch passed validation (atomic batch gate).
    pub all_accepted: bool,
    /// True iff validation budget reached 0 during this batch.
    pub budget_exhausted: bool,
}

fn reject_with_budget(
    call: &RawToolCall,
    reason: String,
    validation_remaining: &mut u32,
    budget_exhausted: &mut bool,
) -> CallVerdict {
    if *validation_remaining > 0 {
        *validation_remaining -= 1;
    }
    if *validation_remaining == 0 {
        *budget_exhausted = true;
    }
    CallVerdict::Rejected { tool_call_id: call.id.clone(), tool_name: call.name.clone(), reason }
}

fn validate_single_call(
    call: &RawToolCall,
    by_name: &BTreeMap<&str, &ToolDefinition>,
    valid_list: &[&str],
    seen_ids: &mut BTreeSet<String>,
    validation_remaining: &mut u32,
    budget_exhausted: &mut bool,
) -> CallVerdict {
    if !seen_ids.insert(call.id.clone()) {
        return reject_with_budget(
            call,
            format!("duplicate tool_call_id '{}' in batch", call.id),
            validation_remaining,
            budget_exhausted,
        );
    }
    let Some(def) = by_name.get(call.name.as_str()) else {
        let msg = format!("unknown tool '{}'; valid tools: [{}]", call.name, valid_list.join(", "));
        return reject_with_budget(call, msg, validation_remaining, budget_exhausted);
    };
    let repaired = match repair_tool_json(&call.raw_arguments) {
        Ok(r) => r,
        Err(e) => {
            return reject_with_budget(call, e.to_string(), validation_remaining, budget_exhausted);
        }
    };
    if let Err(schema_err) = validate_value_against_schema(&repaired.value, &def.input_schema, "$")
    {
        return reject_with_budget(
            call,
            format!("schema validation failed: {schema_err}"),
            validation_remaining,
            budget_exhausted,
        );
    }
    CallVerdict::Accepted {
        tool_call_id: call.id.clone(),
        tool_name: call.name.clone(),
        arguments: repaired.value,
        audit: repaired.audit,
    }
}

/// Validate an entire batch of tool calls before executing any of them.
pub fn validate_tool_batch(
    calls: &[RawToolCall],
    defs: &[ToolDefinition],
    validation_remaining: &mut u32,
) -> BatchValidationOutcome {
    let mut by_name: BTreeMap<&str, &ToolDefinition> = BTreeMap::new();
    for def in defs {
        by_name.entry(def.name.as_str()).or_insert(def);
    }
    let valid_list: Vec<&str> = by_name.keys().copied().collect();
    let mut seen_ids = BTreeSet::new();
    let mut verdicts = Vec::with_capacity(calls.len());
    let mut budget_exhausted = false;

    for call in calls {
        verdicts.push(validate_single_call(
            call,
            &by_name,
            &valid_list,
            &mut seen_ids,
            validation_remaining,
            &mut budget_exhausted,
        ));
    }

    let all_accepted = verdicts.iter().all(|v| matches!(v, CallVerdict::Accepted { .. }));
    BatchValidationOutcome { verdicts, all_accepted, budget_exhausted }
}

#[cfg(test)]
#[path = "tool_call_repair_tests.rs"]
mod tests;
