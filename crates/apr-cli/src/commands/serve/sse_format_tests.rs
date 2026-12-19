use super::{
    format_openai_chat_completion, format_openai_sse_chunk, format_openai_sse_done_chunk,
    resolve_serve_model_id,
};

#[test]
fn resolve_serve_model_id_precedence_and_no_hardcoded_qwen_wgpu() {
    assert_eq!(
        resolve_serve_model_id(Some("  Qwen4-35B-A3B  "), Some("loaded"), Some("qwen4exp")),
        "Qwen4-35B-A3B"
    );
    assert_eq!(
        resolve_serve_model_id(
            Some("   "),
            Some("  Qwen4-35B-A3B-UD-Q4_K_M  "),
            Some("qwen4exp")
        ),
        "Qwen4-35B-A3B-UD-Q4_K_M"
    );
    assert_eq!(
        resolve_serve_model_id(None, Some(""), Some("  qwen4exp  ")),
        "qwen4exp"
    );
    assert_eq!(resolve_serve_model_id(None, None, None), "unknown");
}

#[test]
fn openai_sse_and_completion_emit_honest_model_id() {
    let chunk: serde_json::Value = serde_json::from_str(&format_openai_sse_chunk(
        "chatcmpl-1",
        "Qwen4-35B-A3B",
        "hi",
    ))
    .expect("valid sse chunk json");
    assert_eq!(chunk["id"], "chatcmpl-1");
    assert_eq!(chunk["object"], "chat.completion.chunk");
    assert_eq!(chunk["model"], "Qwen4-35B-A3B");
    assert_eq!(chunk["choices"][0]["delta"]["content"], "hi");
    assert!(chunk["choices"][0]["finish_reason"].is_null());

    let done: serde_json::Value = serde_json::from_str(&format_openai_sse_done_chunk(
        "chatcmpl-1",
        "Qwen4-35B-A3B",
        14,
        32,
        69.83,
    ))
    .expect("valid sse done json");
    assert_eq!(done["id"], "chatcmpl-1");
    assert_eq!(done["object"], "chat.completion.chunk");
    assert_eq!(done["model"], "Qwen4-35B-A3B");
    assert_eq!(done["choices"][0]["delta"], serde_json::json!({}));
    assert_eq!(done["choices"][0]["finish_reason"], "stop");
    assert_eq!(done["usage"]["prompt_tokens"], 14);
    assert_eq!(done["usage"]["completion_tokens"], 32);
    assert_eq!(done["usage"]["total_tokens"], 46);
    assert_eq!(done["x_wgpu_tok_s"], 69.83);

    let full = format_openai_chat_completion(
        "chatcmpl-2",
        "Qwen4-35B-A3B-Q8_0",
        "return 0;",
        "length",
        10,
        16,
        240.5,
        67.98,
    );
    assert_eq!(full["id"], "chatcmpl-2");
    assert_eq!(full["object"], "chat.completion");
    assert_eq!(full["model"], "Qwen4-35B-A3B-Q8_0");
    assert_eq!(full["choices"][0]["message"]["role"], "assistant");
    assert_eq!(full["choices"][0]["message"]["content"], "return 0;");
    assert_eq!(full["choices"][0]["finish_reason"], "length");
    assert_eq!(full["usage"]["prompt_tokens"], 10);
    assert_eq!(full["usage"]["completion_tokens"], 16);
    assert_eq!(full["usage"]["total_tokens"], 26);
    assert_eq!(full["x_wgpu_latency_ms"], 240.5);
    assert_eq!(full["x_wgpu_tok_s"], 67.98);
}
