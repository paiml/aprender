use super::*;
use serde_json::json;

fn sample_defs() -> Vec<ToolDefinition> {
    vec![ToolDefinition {
        name: "read_file".to_string(),
        description: "Read a file".to_string(),
        input_schema: json!({
            "type": "object",
            "required": ["path"],
            "additionalProperties": false,
            "properties": {
                "path": { "type": "string", "minLength": 1 },
                "limit": { "type": "integer", "minimum": 1, "maximum": 1000 },
                "tags": {
                    "type": "array",
                    "minItems": 1,
                    "items": { "type": "string", "enum": ["src", "test"] }
                }
            }
        }),
    }]
}

#[test]
fn repair_strips_fence_trailing_comma_and_control_chars_idempotently() {
    let raw = "```json\n{\"path\": \"a\nb.rs\", \"limit\": 10,}\n```";
    let first = repair_tool_json(raw).expect("first repair");
    assert!(first.audit.modified);
    assert_eq!(first.value["path"], "a\nb.rs");
    assert_eq!(first.value["limit"], 10);

    let second = repair_tool_json(&first.repaired_text).expect("second repair");
    assert_eq!(second.repaired_text, first.repaired_text);
    assert!(!second.audit.modified);
}

#[test]
fn repair_whitespace_without_fence_is_not_marked_modified() {
    let raw = "  {\"path\": \"a.rs\"}  ";
    let res = repair_tool_json(raw).expect("repair");
    assert!(!res.audit.modified);
    assert!(res.audit.transformations.is_empty());
    assert_eq!(res.value["path"], "a.rs");
}

#[test]
fn repair_rejects_duplicate_json_keys_including_unicode_escapes() {
    let err = repair_tool_json(r#"{"path":"a.rs","path":"b.rs"}"#).unwrap_err();
    assert!(matches!(err, RepairError::DuplicateKey(ref k) if k == "path"));

    let uni_err = repair_tool_json(r#"{"\u0061":1,"a":2}"#).unwrap_err();
    assert!(matches!(uni_err, RepairError::DuplicateKey(ref k) if k == "a"));
}

#[test]
fn repair_never_inserts_missing_braces() {
    let err = repair_tool_json(r#"{"path": "a.rs""#).unwrap_err();
    assert!(matches!(err, RepairError::InvalidJson(_)));
}

#[test]
fn repair_enforces_input_size_and_aligned_json_depth_limits() {
    let huge = format!("{{\"x\":\"{}\"}}", "a".repeat(MAX_REPAIR_INPUT_BYTES));
    assert!(matches!(repair_tool_json(&huge), Err(RepairError::InputTooLarge(_))));

    let huge_scan = " ".repeat(MAX_JSON_KEY_SCAN_BYTES + 1);
    assert!(matches!(reject_duplicate_json_keys(&huge_scan), Err(RepairError::InputTooLarge(_))));

    // Exactly MAX_JSON_DEPTH (64) nested containers with a leaf scalar MUST pass both checks.
    let mut exact = String::new();
    for _ in 0..MAX_JSON_DEPTH {
        exact.push('[');
    }
    exact.push('1');
    for _ in 0..MAX_JSON_DEPTH {
        exact.push(']');
    }
    assert!(reject_duplicate_json_keys(&exact).is_ok());
    assert!(repair_tool_json(&exact).is_ok());

    // MAX_JSON_DEPTH + 1 (65) nested containers MUST fail both checks.
    let too_deep = format!("[{exact}]");
    assert!(matches!(reject_duplicate_json_keys(&too_deep), Err(RepairError::DepthExceeded(65))));
    assert!(matches!(repair_tool_json(&too_deep), Err(RepairError::DepthExceeded(65))));
}

#[test]
fn compile_schema_rejects_unsupported_keywords_depth_and_malformed_keyword_types() {
    let with_ref = json!({ "$ref": "https://evil.example/schema.json" });
    assert!(compile_schema(&with_ref).unwrap_err().contains("$ref"));

    let with_if = json!({ "type": "object", "if": { "type": "object" } });
    assert!(compile_schema(&with_if).unwrap_err().contains("if"));

    // Float-typed integer bounds and malformed keywords must fail closed.
    assert!(compile_schema(&json!({"type": "string", "minLength": 1.0})).is_err());
    assert!(compile_schema(&json!({"type": "string", "maxLength": -1})).is_err());
    assert!(compile_schema(&json!({"type": "array", "minItems": "2"})).is_err());
    assert!(compile_schema(&json!({"type": "object", "required": "path"})).is_err());
    assert!(compile_schema(&json!({"type": "object", "required": [123]})).is_err());
    assert!(compile_schema(&json!({"type": "string", "enum": []})).is_err());
    assert!(compile_schema(&json!({"type": "number", "minimum": "0"})).is_err());
    assert!(compile_schema(&json!({"type": "bogus"})).is_err());
    assert!(compile_schema(&json!({"type": []})).is_err());
    assert!(compile_schema(&json!({"type": ["string", "bogus"]})).is_err());
    assert!(compile_schema(&json!({"additionalProperties": 123})).is_err());

    // Schema depth limit (MAX_SCHEMA_DEPTH = 32): 32 ok, 33 rejected.
    let mut s32 = json!({"type": "string"});
    for _ in 1..MAX_SCHEMA_DEPTH {
        s32 = json!({"type": "array", "items": s32});
    }
    assert!(compile_schema(&s32).is_ok());
    let s33 = json!({"type": "array", "items": s32});
    assert!(compile_schema(&s33).unwrap_err().contains("depth"));
}

#[test]
fn schema_enforces_additional_properties_subschema_and_rejects_nested_ref() {
    let evil = json!({
        "type": "object",
        "additionalProperties": { "$ref": "https://evil.example/schema.json" }
    });
    assert!(compile_schema(&evil).unwrap_err().contains("$ref"));

    let schema = json!({
        "type": "object",
        "properties": {
            "count": { "type": "integer" }
        },
        "additionalProperties": { "type": "string", "minLength": 2 }
    });
    assert!(
        validate_value_against_schema(&json!({"count": 3, "extra": "ok"}), &schema, "$").is_ok()
    );
    // Extra property violating subschema type or bound MUST fail.
    assert!(validate_value_against_schema(&json!({"count": 3, "extra": 42}), &schema, "$").is_err());
    assert!(
        validate_value_against_schema(&json!({"count": 3, "extra": "x"}), &schema, "$").is_err()
    );
}

#[test]
fn schema_supports_type_arrays_and_exact_large_integer_bounds() {
    let schema = json!({
        "type": "object",
        "properties": {
            "opt": { "type": ["string", "null"] },
            "big": { "type": "integer", "minimum": 9007199254740993_u64 }
        }
    });
    assert!(validate_value_against_schema(
        &json!({"opt": null, "big": 9007199254740993_u64}),
        &schema,
        "$"
    )
    .is_ok());
    assert!(validate_value_against_schema(&json!({"opt": "hello"}), &schema, "$").is_ok());
    assert!(validate_value_against_schema(&json!({"opt": 123}), &schema, "$").is_err());
    // 2^53 = 9007199254740992 < 9007199254740993 (would collide in f64!).
    assert!(
        validate_value_against_schema(&json!({"big": 9007199254740992_u64}), &schema, "$").is_err()
    );
}

#[test]
fn schema_validates_const_anyof_oneof_and_bounds() {
    let schema = json!({
        "type": "object",
        "required": ["ver", "choice"],
        "properties": {
            "ver": { "const": 1 },
            "choice": {
                "oneOf": [
                    { "type": "string", "minLength": 2 },
                    { "type": "integer", "minimum": 10 }
                ]
            },
            "tag": {
                "anyOf": [
                    { "type": "null" },
                    { "type": "string", "maxLength": 4 }
                ]
            }
        }
    });
    assert!(validate_value_against_schema(
        &json!({"ver": 1, "choice": "ok", "tag": "abc"}),
        &schema,
        "$"
    )
    .is_ok());
    assert!(
        validate_value_against_schema(&json!({"ver": 2, "choice": "ok"}), &schema, "$").is_err()
    );
    assert!(validate_value_against_schema(&json!({"ver": 1, "choice": "a"}), &schema, "$").is_err());
    assert!(validate_value_against_schema(&json!({"ver": 1, "choice": 5}), &schema, "$").is_err());
    assert!(validate_value_against_schema(
        &json!({"ver": 1, "choice": 12, "tag": "toolong"}),
        &schema,
        "$"
    )
    .is_err());
}

#[test]
fn batch_validation_rejects_duplicate_tool_call_ids_and_sets_all_accepted_false() {
    let defs = sample_defs();
    let calls = vec![
        RawToolCall {
            id: "c1".to_string(),
            name: "read_file".to_string(),
            raw_arguments: r#"{"path":"a.rs"}"#.to_string(),
        },
        RawToolCall {
            id: "c1".to_string(),
            name: "read_file".to_string(),
            raw_arguments: r#"{"path":"b.rs"}"#.to_string(),
        },
    ];
    let mut budget = 3;
    let out = validate_tool_batch(&calls, &defs, &mut budget);
    assert!(!out.all_accepted);
    assert_eq!(out.verdicts.len(), 2);
    assert!(matches!(out.verdicts[0], CallVerdict::Accepted { .. }));
    assert!(matches!(
        &out.verdicts[1],
        CallVerdict::Rejected { reason, .. } if reason.contains("duplicate tool_call_id")
    ));
}

#[test]
fn batch_validation_budget_exhaustion_mid_batch_does_not_reject_valid_calls_or_skip_dup_check() {
    let defs = sample_defs();
    let calls = vec![
        RawToolCall {
            id: "c1".to_string(),
            name: "read_file".to_string(),
            raw_arguments: r#"{"path":"ok.rs","extra":true}"#.to_string(),
        },
        RawToolCall {
            id: "c2".to_string(),
            name: "read_file".to_string(),
            raw_arguments: r#"{"path":"valid.rs","limit":10}"#.to_string(),
        },
        RawToolCall {
            id: "c2".to_string(),
            name: "read_file".to_string(),
            raw_arguments: r#"{"path":"dup.rs"}"#.to_string(),
        },
    ];
    let mut budget = 1;
    let out = validate_tool_batch(&calls, &defs, &mut budget);
    assert!(!out.all_accepted);
    assert!(out.budget_exhausted);
    assert_eq!(budget, 0);
    assert!(matches!(out.verdicts[0], CallVerdict::Rejected { .. }));
    assert!(matches!(out.verdicts[1], CallVerdict::Accepted { .. }));
    assert!(matches!(
        &out.verdicts[2],
        CallVerdict::Rejected { reason, .. } if reason.contains("duplicate tool_call_id")
    ));
}

#[test]
fn batch_validation_atomic_mixed_valid_and_invalid_sets_all_accepted_false() {
    let defs = sample_defs();
    let calls = vec![
        RawToolCall {
            id: "c1".to_string(),
            name: "read_file".to_string(),
            raw_arguments: r#"{"path":"ok.rs","limit":10}"#.to_string(),
        },
        RawToolCall {
            id: "c2".to_string(),
            name: "read_file".to_string(),
            raw_arguments: r#"{"path":"ok.rs","extra":true}"#.to_string(),
        },
    ];
    let mut budget = 2;
    let out = validate_tool_batch(&calls, &defs, &mut budget);
    assert!(!out.all_accepted);
    assert_eq!(budget, 1);
    assert!(matches!(out.verdicts[0], CallVerdict::Accepted { .. }));
    assert!(matches!(out.verdicts[1], CallVerdict::Rejected { .. }));
}
