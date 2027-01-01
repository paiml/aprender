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
fn repair_rejects_duplicate_json_keys() {
    let err = repair_tool_json(r#"{"path":"a.rs","path":"b.rs"}"#).unwrap_err();
    assert!(matches!(err, RepairError::DuplicateKey(ref k) if k == "path"));
}

#[test]
fn repair_never_inserts_missing_braces() {
    let err = repair_tool_json(r#"{"path": "a.rs""#).unwrap_err();
    assert!(matches!(err, RepairError::InvalidJson(_)));
}

#[test]
fn compile_schema_rejects_unsupported_keywords_fail_closed() {
    let with_ref = json!({ "$ref": "https://evil.example/schema.json" });
    assert!(compile_schema(&with_ref).unwrap_err().contains("$ref"));

    let with_if = json!({ "type": "object", "if": { "type": "object" } });
    assert!(compile_schema(&with_if).unwrap_err().contains("if"));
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
