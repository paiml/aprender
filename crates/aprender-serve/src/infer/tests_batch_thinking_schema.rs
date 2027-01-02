//! #10159: `--thinking on|off` and `--json-schema` / `--grammar` on `run_batch_inference`.
//!
//! Uses real tiny executable GGUF models (`build_executable_pygmy_gguf_with`) so constrained
//! logit masking, `second_reader`, template thinking preflight, and fail-closed refusals are
//! exercised end-to-end on CPU without mocks.

use super::{extract_think_body, run_batch_inference, BatchInferenceConfig};
#[cfg(feature = "structured-output")]
use crate::constrain::second_reader;
use crate::constrain::{ConstraintError, ConstraintRequest};
use crate::error::RealizarError;
use crate::gguf::test_factory::build_executable_pygmy_gguf_with;
use std::io::Write;
use std::path::PathBuf;

/// Minimal 32-token JSON vocabulary (same layout as `session_constrained_tests.rs`).
const JSON_VOCAB: [&str; 32] = [
    "<unk>", "</s>", "{", "}", "\"", ":", ",", "[", "]", "a", "b", "0", "1", "2", "3", "4", "5",
    "6", "7", "8", "9", "-", ".", "t", "r", "u", "e", "f", "l", "s", "n", "x",
];
const EOS: u32 = 1;

const NO_THINK_TEMPLATE: &str =
    "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: ";

#[cfg(feature = "structured-output")]
const QWEN_THINK_TEMPLATE: &str = "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}assistant:\n{% if enable_thinking is defined and enable_thinking %}<think>\n{% else %}<think>\n</think>\n{% endif %}";

fn pygmy_gguf(chat_template: Option<&str>) -> tempfile::NamedTempFile {
    let types: Vec<i32> = JSON_VOCAB
        .iter()
        .map(|t| match *t {
            "<unk>" => 2,
            "</s>" => 3,
            _ => 1,
        })
        .collect();
    let bytes = build_executable_pygmy_gguf_with(|b| {
        let b = b
            .set_u32("llama.context_length", 256)
            .add_string("tokenizer.ggml.model", "llama")
            .add_string_array("tokenizer.ggml.tokens", &JSON_VOCAB)
            .add_i32_array("tokenizer.ggml.token_type", &types)
            .add_u32("tokenizer.ggml.eos_token_id", EOS);
        match chat_template {
            Some(tpl) => b.add_string("tokenizer.chat_template", tpl),
            None => b,
        }
    });
    let mut f = tempfile::NamedTempFile::with_suffix(".gguf").expect("temp gguf");
    f.write_all(&bytes).expect("write gguf");
    f
}

fn int_a_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": { "a": { "type": "integer" } },
        "required": ["a"],
        "additionalProperties": false
    })
}

fn batch_cfg(
    model_path: PathBuf,
    max_tokens: usize,
    thinking: Option<bool>,
    constraint: Option<ConstraintRequest>,
) -> BatchInferenceConfig {
    BatchInferenceConfig {
        model_path,
        max_tokens,
        temperature: 0.0,
        top_k: 1,
        no_gpu: true,
        verbose: false,
        stop_tokens: vec![EOS],
        thinking,
        constraint,
    }
}

#[cfg(feature = "structured-output")]
#[test]
fn batch_json_schema_constrains_every_prompt_to_valid_json_10159() {
    let file = pygmy_gguf(None);
    let schema = int_a_schema();
    let cfg = batch_cfg(
        file.path().to_path_buf(),
        32,
        None,
        Some(ConstraintRequest::JsonSchema(schema.clone())),
    );
    let input = concat!(
        "{\"prompt\":\"a\",\"task_id\":\"p1\"}\n",
        "{\"prompt\":\"b\",\"task_id\":\"p2\"}\n"
    );
    let mut out = Vec::new();
    let stats = run_batch_inference(&cfg, input.as_bytes(), &mut out).expect("batch ok");
    let text = String::from_utf8(out).expect("utf8");
    assert_eq!(
        (stats.total_prompts, stats.successful, stats.failed),
        (2, 2, 0),
        "{text}"
    );

    let rows: Vec<serde_json::Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid jsonl row"))
        .collect();
    assert_eq!(rows.len(), 2);
    for (idx, row) in rows.iter().enumerate() {
        assert!(row.get("error").is_none(), "row {idx} errored: {row}");
        let doc = row["text"].as_str().expect("text");
        second_reader(&schema, doc).unwrap_or_else(|e| panic!("row {idx} invalid ({doc:?}): {e}"));
    }
}

#[cfg(feature = "structured-output")]
#[test]
fn batch_json_schema_truncated_budget_emits_error_row_10159() {
    let file = pygmy_gguf(None);
    let schema = int_a_schema();
    let cfg = batch_cfg(
        file.path().to_path_buf(),
        1,
        None,
        Some(ConstraintRequest::JsonSchema(schema)),
    );
    let input = "{\"prompt\":\"a\",\"task_id\":\"short\"}\n";
    let mut out = Vec::new();
    let stats = run_batch_inference(&cfg, input.as_bytes(), &mut out).expect("batch runs");
    let text = String::from_utf8(out).expect("utf8");
    assert_eq!(
        (stats.total_prompts, stats.successful, stats.failed),
        (1, 0, 1),
        "{text}"
    );
    let row: serde_json::Value = serde_json::from_str(text.trim()).expect("row");
    assert_eq!(row["task_id"], "short");
    assert!(
        row["error"].as_str().unwrap_or("").contains("Truncated"),
        "expected Truncated error row: {row}"
    );
}

#[test]
fn batch_thinking_on_refuses_incompatible_model_template_fail_closed_10159() {
    let file = pygmy_gguf(Some(NO_THINK_TEMPLATE));
    let cfg = batch_cfg(file.path().to_path_buf(), 8, Some(true), None);
    let input = "{\"prompt\":\"a\",\"task_id\":\"t1\"}\n";
    let mut out = Vec::new();
    let err = run_batch_inference(&cfg, input.as_bytes(), &mut out)
        .expect_err("incompatible template must fail closed upfront");
    let msg = err.to_string();
    assert!(
        msg.contains("no thinking mode to enable"),
        "expected #3723 thinking refusal: {msg}"
    );
    assert!(out.is_empty(), "must fail before emitting any batch rows");
}

#[cfg(feature = "structured-output")]
#[test]
fn batch_thinking_off_with_qwen_template_and_json_schema_succeeds_10159() {
    let file = pygmy_gguf(Some(QWEN_THINK_TEMPLATE));
    let schema = int_a_schema();
    let cfg = batch_cfg(
        file.path().to_path_buf(),
        32,
        Some(false),
        Some(ConstraintRequest::JsonSchema(schema.clone())),
    );
    let input = "{\"prompt\":\"a\",\"task_id\":\"q1\"}\n";
    let mut out = Vec::new();
    let stats = run_batch_inference(&cfg, input.as_bytes(), &mut out).expect("batch ok");
    let text = String::from_utf8(out).expect("utf8");
    assert_eq!(
        (stats.total_prompts, stats.successful, stats.failed),
        (1, 1, 0),
        "{text}"
    );
    let row: serde_json::Value = serde_json::from_str(text.trim()).expect("row");
    let doc = row["text"].as_str().expect("text");
    second_reader(&schema, doc).unwrap_or_else(|e| panic!("invalid ({doc:?}): {e}"));
}

#[cfg(feature = "structured-output")]
#[test]
fn batch_two_segment_thinking_on_without_close_tag_fails_closed_10159() {
    let file = pygmy_gguf(Some(QWEN_THINK_TEMPLATE));
    let schema = int_a_schema();
    // JSON_VOCAB has no `</think>` token, so Segment 1 cannot close thinking within 4 tokens;
    // the batch loop must fail closed (Truncated or Violation), never emit unconstrained text.
    let cfg = batch_cfg(
        file.path().to_path_buf(),
        4,
        Some(true),
        Some(ConstraintRequest::JsonSchema(schema)),
    );
    let input = "{\"prompt\":\"a\",\"task_id\":\"think-fail\"}\n";
    let mut out = Vec::new();
    let stats = run_batch_inference(&cfg, input.as_bytes(), &mut out).expect("batch runs");
    let text = String::from_utf8(out).expect("utf8");
    assert_eq!(
        (stats.total_prompts, stats.successful, stats.failed),
        (1, 0, 1),
        "{text}"
    );
    let row: serde_json::Value = serde_json::from_str(text.trim()).expect("row");
    let err = row["error"].as_str().unwrap_or("");
    assert!(
        err.contains("Truncated") || err.contains("</think>"),
        "expected fail-closed thinking error: {row}"
    );
}

#[test]
fn batch_apr_with_constraint_refuses_unsupported_path_10159() {
    let mut f = tempfile::NamedTempFile::with_suffix(".apr").expect("temp apr");
    // APR v2 magic header (8 bytes) so detect_format routes to run_batch_apr.
    f.write_all(b"APR2\x00\x00\x00\x00").expect("write magic");
    let cfg = batch_cfg(
        f.path().to_path_buf(),
        8,
        None,
        Some(ConstraintRequest::JsonSchema(int_a_schema())),
    );
    let mut out = Vec::new();
    let err = run_batch_inference(&cfg, b"{\"prompt\":\"a\"}\n".as_slice(), &mut out)
        .expect_err("APR batch must refuse constraint fail-closed");
    assert!(
        matches!(
            err,
            RealizarError::Constraint(ConstraintError::UnsupportedPath { ref path, .. })
                if path == "apr-batch"
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn extract_think_body_strips_tags_and_whitespace_10159() {
    assert_eq!(
        extract_think_body("<think>\nstep 1\nstep 2\n</think>\n{\"a\":1}"),
        "step 1\nstep 2"
    );
    assert_eq!(
        extract_think_body("plain reasoning</think>"),
        "plain reasoning"
    );
}
