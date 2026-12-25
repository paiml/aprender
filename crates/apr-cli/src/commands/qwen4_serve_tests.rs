//! #8079: what `apr serve run` answers for a `qwen4exp` file, asked through its router.
//!
//! One token is one byte or one mark, so `usage.prompt_tokens` says what the model was sent,
//! and each expected number is counted off a golden rendering of the template in the file.
use super::tiny_qwen4::{tokens_of, write_model, Ends};
use crate::commands::serve::{handlers::build_qwen4_router, ServerConfig};
use serde_json::{json, Value};

/// The published template, and the one a public Qwen4 GGUF carries.
const PUBLISHED: &str = include_str!(
    "../../../aprender-core/src/text/chat_template/golden/qwen4_exp/chat_template.jinja"
);
const GGUF: &str =
    include_str!("../../../aprender-serve/tests/fixtures/qwen4_gguf_unsloth/chat_template.jinja");
/// Published template: system "Be brief.", user "Hi", thinking off, and the same with it on.
const OFF: &str =
    include_str!("../../../aprender-core/src/text/chat_template/golden/qwen4_exp/no_thinking.txt");
const ON: &str = include_str!(
    "../../../aprender-core/src/text/chat_template/golden/qwen4_exp/default_system_user.txt"
);
/// GGUF template: system, two answered turns and a third question, thinking off.
const TURNS: &str =
    include_str!("../../../aprender-serve/tests/fixtures/qwen4_gguf_unsloth/system_two_turns.txt");
/// GGUF template: one answered turn and a second question, thinking on.
const EARLIER: &str =
    include_str!("../../../aprender-serve/tests/fixtures/qwen4_gguf_unsloth/earlier_assistant.txt");

/// The router `apr serve run` builds for a small model file on disk.
fn router(dir: &std::path::Path, chat_template: Option<&str>, ends: Ends) -> axum::Router {
    let path = write_model(dir, chat_template, ends);
    let config = ServerConfig {
        no_gpu: true,
        model_path: Some(path.clone()),
        ..Default::default()
    };
    build_qwen4_router(&path, &config)
        .expect("router builds")
        .into_router()
}

async fn send(app: &axum::Router, method: &str, path: &str, body: &Value) -> (u16, Value) {
    use tower::ServiceExt as _;
    let request = axum::http::Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .expect("request builds");
    let response = app.clone().oneshot(request).await.expect("router answers");
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
        .await
        .expect("body");
    (status, serde_json::from_slice(&bytes).expect("json body"))
}

async fn chat(app: &axum::Router, body: Value) -> (u16, Value) {
    send(app, "POST", "/v1/chat/completions", &body).await
}

fn system_and_user() -> Value {
    json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}])
}

/// 46 is `no_thinking.txt` whole: the system turn is in the prompt, not only the last message.
/// The model answers "Z" and then an end mark, so a budget of one token cuts the answer and a
/// budget of four lets it end.
#[tokio::test]
async fn every_message_is_sent_and_the_reason_for_the_end_is_true() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(PUBLISHED), Ends::AtZ);
    for (max_tokens, why) in [(4, "stop"), (1, "length")] {
        let body = json!({"messages": system_and_user(), "max_tokens": max_tokens});
        let (status, reply) = chat(&app, body).await;
        assert_eq!(status, 200, "{reply}");
        assert_eq!(tokens_of(OFF), 46);
        assert_eq!(reply["usage"]["prompt_tokens"], 46, "{reply}");
        assert_eq!(reply["usage"]["completion_tokens"], 1, "{reply}");
        assert_eq!(reply["choices"][0]["message"]["content"], "Z", "{reply}");
        assert_eq!(reply["choices"][0]["finish_reason"], why, "{reply}");
    }
}

/// 251 is `default_system_user.txt`: with thinking on the template writes its effort line.
#[tokio::test]
async fn both_spellings_of_thinking_reach_the_template() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(PUBLISHED), Ends::AtZ);
    assert_eq!(tokens_of(ON), 251);
    for body in [
        json!({"messages": system_and_user(), "think": true}),
        json!({"messages": system_and_user(), "chat_template_kwargs": {"enable_thinking": true}}),
    ] {
        let (status, reply) = chat(&app, body).await;
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["usage"]["prompt_tokens"], 251, "{reply}");
    }
}

/// `budget` and `reason` of `ProvableContracts/Theorems/Inference/DecodeLoop.lean`.
fn lean_reason(generated: usize, max_tokens: usize, ctx: usize, prompt: usize) -> &'static str {
    let left = if prompt < ctx { ctx - prompt } else { 0 };
    let budget = if max_tokens < left { max_tokens } else { left };
    ["length", "stop"][usize::from(generated < budget)]
}

/// The rows of `reasonCases` in the Lean file: length of the answer, `max_tokens`, context, length
/// of the prompt and the reason.
fn the_rows_of_the_lean_table_have_their_reason(path: &std::path::Path) {
    const LEAN: &str = include_str!("../../../aprender-contracts-staging/lean/ProvableContracts/Theorems/Inference/DecodeLoop.lean");
    type Row = (usize, usize, usize, usize, String);
    let rows = crate::commands::lean_cases::rows::<Row>(LEAN, "reasonCases");
    for (generated, max_tokens, ctx, prompt, reason) in rows {
        let session = crate::commands::qwen4_run::Qwen4CpuSession::open_with_ctx(path, ctx)
            .expect("session opens");
        let why = session.finish_reason(generated, max_tokens, prompt);
        assert_eq!(why, reason, "{generated} of {max_tokens}, {ctx}, {prompt}");
    }
}

/// FALSIFY-QWEN4-REASON-8079: `finish_reason` is the function the Lean file proves to be true.
#[test]
fn falsify_qwen4_reason_8079_the_reason_is_that_of_the_lean_model() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_model(dir.path(), None, Ends::AtZ);
    the_rows_of_the_lean_table_have_their_reason(&path);
    let session = crate::commands::qwen4_run::Qwen4CpuSession::open_with_ctx(&path, 16)
        .expect("session opens");
    // Every answer, max_tokens and prompt from 0 to 20 long
    for n in 0..21_usize.pow(3) {
        let (generated, max_tokens, prompt) = (n % 21, n / 21 % 21, n / 441);
        let why = session.finish_reason(generated, max_tokens, prompt);
        let lean = lean_reason(generated, max_tokens, 16, prompt);
        assert_eq!(why, lean, "{generated} of {max_tokens}, prompt {prompt}");
    }
}

/// 143 is `system_two_turns.txt` and 96 is `earlier_assistant.txt`: every earlier turn, the
/// assistant's included, is in the prompt.
#[tokio::test]
async fn earlier_turns_are_sent() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(GGUF), Ends::AtZ);
    let turns = json!([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "Bye"},
    ]);
    let one = json!([
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": " Hello!\n"},
        {"role": "user", "content": "Bye"},
    ]);
    assert_eq!((tokens_of(TURNS), tokens_of(EARLIER)), (143, 96));
    for (body, prompt_tokens) in [
        (json!({"messages": turns}), 143),
        (json!({"messages": one, "think": true}), 96),
    ] {
        let (status, reply) = chat(&app, body).await;
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["usage"]["prompt_tokens"], prompt_tokens, "{reply}");
    }
}

#[tokio::test]
async fn these_requests_are_refused_by_name() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(PUBLISHED), Ends::AtZ);
    let hi = json!([{"role": "user", "content": "Hi"}]);
    let call = json!([{"role": "assistant", "tool_calls": [{"id": "c", "type": "function",
        "function": {"name": "now", "arguments": "{}"}}]}]);
    let parts = json!([{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]);
    let thought = json!([{"role": "assistant", "content": "4", "reasoning_content": "2+2"}]);
    let chat = "/v1/chat/completions";
    let plain = "/v1/completions";
    for (path, body, want, named) in [
        (chat, json!({"messages": hi, "stream": true}), 501, "stream"),
        (
            plain,
            json!({"prompt": "Hi", "stream": true}),
            501,
            "stream",
        ),
        (chat, json!({"messages": call}), 501, "tool_calls"),
        (chat, json!({"messages": thought}), 501, "reasoning_content"),
        (
            chat,
            json!({"messages": hi, "think": true,
                "chat_template_kwargs": {"enable_thinking": false}}),
            400,
            "think",
        ),
        (chat, json!({"messages": parts}), 422, "string"),
        (plain, json!({"messages": hi}), 400, "prompt"),
    ] {
        let (status, reply) = send(&app, "POST", path, &body).await;
        assert_eq!(status, want, "{path} {body}: {reply}");
        let why = reply["error"].as_str().unwrap_or_default();
        assert!(why.contains(named), "{path} {body}: {reply}");
    }
}

#[tokio::test]
async fn the_model_is_listed_under_the_name_of_its_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(PUBLISHED), Ends::AtZ);
    let (status, reply) = send(&app, "GET", "/v1/models", &Value::Null).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["object"], "list", "{reply}");
    assert_eq!(reply["data"][0]["id"], "q4", "{reply}");
    assert_eq!(reply["data"][0]["object"], "model", "{reply}");
    assert!(reply["data"][0]["created"].as_i64() > Some(0), "{reply}");
}

/// Without a chat template the server refuses a chat request, and completes a prompt as typed:
/// "Hi" is 2 tokens. This file has no end mark, so the budget ends the answer.
#[tokio::test]
async fn a_file_without_a_chat_template_completes_a_prompt_and_refuses_chat() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), None, Ends::Never);
    let (status, reply) = chat(&app, json!({"messages": system_and_user()})).await;
    assert_eq!(status, 400, "{reply}");
    let why = reply["error"].as_str().unwrap_or_default();
    assert!(why.contains("tokenizer.chat_template"), "{reply}");
    let body = json!({"prompt": "Hi", "max_tokens": 4, "stream": false});
    let (status, reply) = send(&app, "POST", "/v1/completions", &body).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["usage"]["prompt_tokens"], 2, "{reply}");
    assert_eq!(reply["usage"]["completion_tokens"], 4, "{reply}");
    assert_eq!(reply["choices"][0]["finish_reason"], "length", "{reply}");
}
