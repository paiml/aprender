//! #8079: what `apr serve run` answers for a `qwen4exp` file, asked through its router.
//!
//! One token is one byte or one mark, so `usage.prompt_tokens` says what the model was sent,
//! and each expected number is counted off a golden rendering of the template in the file.
use super::tiny_qwen4::{tokens_of, write_model, Ends};
use crate::commands::serve::handlers::{build_qwen4_router, qwen4_chat_prompt};
use crate::commands::serve::{GpuLayerRequest, ServerConfig};
use serde_json::{json, Value};

/// Workspace-relative paths to the published template, public Qwen4 GGUF template, and goldens.
const PUBLISHED_REL: &str =
    "crates/aprender-core/src/text/chat_template/golden/qwen4_exp/chat_template.jinja";
const GGUF_REL: &str =
    "crates/aprender-serve/tests/fixtures/qwen4_gguf_unsloth/chat_template.jinja";
const OFF_REL: &str =
    "crates/aprender-core/src/text/chat_template/golden/qwen4_exp/no_thinking.txt";
const ON_REL: &str =
    "crates/aprender-core/src/text/chat_template/golden/qwen4_exp/default_system_user.txt";
const TURNS_REL: &str =
    "crates/aprender-serve/tests/fixtures/qwen4_gguf_unsloth/system_two_turns.txt";
const EARLIER_REL: &str =
    "crates/aprender-serve/tests/fixtures/qwen4_gguf_unsloth/earlier_assistant.txt";

macro_rules! need_ws {
    ($test:expr, $rel:expr) => {
        match crate::commands::lean_cases::workspace_file_or_skip($test, $rel) {
            Some(text) => text,
            None => return,
        }
    };
}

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

/// `--no-gpu` and `--gpu-layers 0` are stronger than `--backend`. Without them a backend this
/// server cannot use is refused by name.
#[test]
fn a_backend_is_refused_unless_the_cpu_was_asked_for() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_model(dir.path(), None, Ends::Never);
    let start = |backend: &str, no_gpu: bool, gpu_layers: Option<GpuLayerRequest>| {
        let config = ServerConfig {
            backend: Some(backend.to_string()),
            no_gpu,
            gpu_layers,
            ..Default::default()
        };
        let built = build_qwen4_router(&path, &config);
        built.map(|_| ()).map_err(|e| e.to_string())
    };
    for backend in ["cuda", "wgpu"] {
        assert_eq!(start(backend, true, None), Ok(()), "{backend}");
        assert_eq!(start(backend, true, Some(GpuLayerRequest::All)), Ok(()));
        assert_eq!(start(backend, false, Some(GpuLayerRequest::None)), Ok(()));
    }
    assert_eq!(start("cpu", false, None), Ok(()));
    let said = start("wgpu", false, None).expect_err("refused");
    assert!(said.contains("--backend is not built for"), "{said}");
    let said = start("cuda", false, Some(GpuLayerRequest::All)).expect_err("refused");
    assert!(said.contains("--backend cuda"), "{said}");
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
    let published = need_ws!("every_message_is_sent", PUBLISHED_REL);
    let off = need_ws!("every_message_is_sent", OFF_REL);
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
    for (max_tokens, why) in [(4, "stop"), (1, "length")] {
        let body = json!({"messages": system_and_user(), "max_tokens": max_tokens});
        let (status, reply) = chat(&app, body).await;
        assert_eq!(status, 200, "{reply}");
        assert_eq!(tokens_of(&off), 46);
        assert_eq!(reply["usage"]["prompt_tokens"], 46, "{reply}");
        assert_eq!(reply["usage"]["completion_tokens"], 1, "{reply}");
        assert_eq!(reply["choices"][0]["message"]["content"], "Z", "{reply}");
        assert_eq!(reply["choices"][0]["finish_reason"], why, "{reply}");
    }
}

/// 251 is `default_system_user.txt`: with thinking on the template writes its effort line.
#[tokio::test]
async fn both_spellings_of_thinking_reach_the_template() {
    let published = need_ws!("both_spellings_of_thinking", PUBLISHED_REL);
    let on = need_ws!("both_spellings_of_thinking", ON_REL);
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
    assert_eq!(tokens_of(&on), 251);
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
    let lean = need_ws!(
        "the_rows_of_the_lean_table_have_their_reason",
        "crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Inference/DecodeLoop.lean"
    );
    type Row = (usize, usize, usize, usize, String);
    let rows = crate::commands::lean_cases::rows::<Row>(&lean, "reasonCases");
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
    let gguf = need_ws!("earlier_turns_are_sent", GGUF_REL);
    let turns_txt = need_ws!("earlier_turns_are_sent", TURNS_REL);
    let earlier_txt = need_ws!("earlier_turns_are_sent", EARLIER_REL);
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&gguf), Ends::AtZ);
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
    assert_eq!((tokens_of(&turns_txt), tokens_of(&earlier_txt)), (143, 96));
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
    let published = need_ws!("these_requests_are_refused_by_name", PUBLISHED_REL);
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
    let hi = json!([{"role": "user", "content": "Hi"}]);
    let call = json!([{"role": "assistant", "tool_calls": [{"id": "c", "type": "function",
        "function": {"name": "now", "arguments": "{}"}}]}, {"role": "user", "content": "Hi"}]);
    let parts = json!([{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]);
    let earlier = |field: &str| {
        json!([{"role": "assistant", "content": "4", field: "2+2"},
            {"role": "user", "content": "Hi"}])
    };
    let (thought, reasoned) = (earlier("reasoning_content"), earlier("reasoning"));
    let long = json!([{"role": "user", "content": "x".repeat(4096)}]);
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
        (
            chat,
            json!({"messages": reasoned}),
            501,
            "`messages[].reasoning`",
        ),
        (
            chat,
            json!({"messages": parts}),
            422,
            "`messages`: invalid type",
        ),
        (chat, json!({"messages": []}), 400, "`messages` is empty"),
        (chat, json!({}), 400, "`messages` is empty"),
        (chat, json!({"messages": long}), 400, "max context 4096"),
        (
            chat,
            json!({"messages": hi, "max_tokens": "4"}),
            400,
            "`max_tokens`",
        ),
        (
            chat,
            json!({"messages": hi, "max_completion_tokens": -2}),
            422,
            "`max_completion_tokens`",
        ),
        (
            chat,
            json!({"messages": hi, "stream": "no"}),
            422,
            "`stream`",
        ),
        (
            chat,
            json!({"messages": hi, "chat_template_kwargs": {"reasoning_effort": "low"}}),
            422,
            "reasoning_effort",
        ),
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
    let published = need_ws!(
        "the_model_is_listed_under_the_name_of_its_file",
        PUBLISHED_REL
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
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

/// What clients send without asking for anything is no error: a field that is null, -1 for "not
/// set", both names of the limit, and fields this server does not read. The model answers "Z"
/// and an end mark, so only a limit of one token ends the answer as "length".
#[tokio::test]
async fn a_field_that_asks_for_nothing_is_no_error() {
    let published = need_ws!("a_field_that_asks_for_nothing_is_no_error", PUBLISHED_REL);
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
    for (fields, why) in [
        (json!({"stream": null, "n": null, "think": null}), "stop"),
        (json!({"temperature": null, "tools": null}), "stop"),
        (json!({"max_tokens": null}), "stop"),
        (json!({"max_tokens": -1}), "stop"),
        (json!({"max_completion_tokens": -1}), "stop"),
        (json!({"max_completion_tokens": 1}), "length"),
        (json!({"max_tokens": 4, "max_completion_tokens": 4}), "stop"),
        (
            json!({"max_tokens": 4, "max_completion_tokens": 1}),
            "length",
        ),
        (
            json!({"max_tokens": 1, "max_completion_tokens": 4}),
            "length",
        ),
        (
            json!({"max_tokens": null, "max_completion_tokens": 1}),
            "length",
        ),
        (json!({"seed": -1, "repeat_last_n": -1}), "stop"),
    ] {
        let mut body = fields.clone();
        body["messages"] = system_and_user();
        let (status, reply) = chat(&app, body).await;
        assert_eq!(status, 200, "{fields}: {reply}");
        assert_eq!(reply["usage"]["prompt_tokens"], 46, "{fields}: {reply}");
        assert_eq!(reply["choices"][0]["finish_reason"], why, "{fields}");
    }
}

/// The text itself, not only its length: every message, in the order it was sent, and
/// `developer` is read as `system` by both templates.
#[test]
fn a_chat_is_sent_as_the_golden_text() {
    let gguf = need_ws!("a_chat_is_sent_as_the_golden_text", GGUF_REL);
    let turns_txt = need_ws!("a_chat_is_sent_as_the_golden_text", TURNS_REL);
    let published = need_ws!("a_chat_is_sent_as_the_golden_text", PUBLISHED_REL);
    let off = need_ws!("a_chat_is_sent_as_the_golden_text", OFF_REL);
    let dir = tempfile::tempdir().expect("tempdir");
    let turns = json!([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "Bye"},
    ]);
    for (template, messages, golden) in [
        (gguf.as_str(), turns, turns_txt.as_str()),
        (published.as_str(), system_and_user(), off.as_str()),
    ] {
        let path = write_model(dir.path(), Some(template), Ends::AtZ);
        let session =
            crate::commands::qwen4_run::Qwen4CpuSession::open(&path).expect("session opens");
        let mut body = json!({"messages": messages});
        for role in ["system", "developer"] {
            body["messages"][0]["role"] = role.into();
            let (prompt, max_tokens) = qwen4_chat_prompt(&session, &body).expect("prompt");
            assert_eq!(prompt, golden, "{body}");
            assert_eq!(max_tokens, 32);
        }
    }
}

/// `/v1/completions` puts no chat format around the prompt, though the file has one: "Hi" is 2
/// tokens. And without one the name of a file does not put it in another family's format.
#[tokio::test]
async fn a_plain_prompt_stays_as_typed() {
    let published = need_ws!("a_plain_prompt_stays_as_typed", PUBLISHED_REL);
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
    let body = json!({"prompt": "Hi", "max_tokens": 1});
    let (status, reply) = send(&app, "POST", "/v1/completions", &body).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["usage"]["prompt_tokens"], 2, "{reply}");

    let path = write_model(dir.path(), None, Ends::Never);
    let session = crate::commands::qwen4_run::Qwen4CpuSession::open(&path).expect("session opens");
    for name in ["q4.gguf", "q4-instruct.gguf", "Q4-Chat.gguf"] {
        let text = session.prompt_text(std::path::Path::new(name), "Hi", false, None);
        assert_eq!(text.expect("text"), "Hi", "{name}");
    }
}

/// A body for each route that answers, which a case adds a field to.
fn bodies() -> [(&'static str, Value); 2] {
    let messages = json!([{"role": "user", "content": "Hi"}]);
    [
        ("/v1/completions", json!({"prompt": "Hi"})),
        ("/v1/chat/completions", json!({"messages": messages})),
    ]
}

/// The status and the `error` of the answer, which must name what was refused.
async fn assert_refused(app: &axum::Router, path: &str, body: &Value, named: &str) {
    let (status, reply) = send(app, "POST", path, body).await;
    assert_eq!(status, 501, "{path} {body}: {reply}");
    let why = reply["error"].as_str().unwrap_or_default();
    assert!(why.contains(&format!("`{named}`")), "{path}: {reply}");
}

/// One row for each field the server would drop.
#[tokio::test]
async fn each_field_that_is_not_built_is_refused_by_name() {
    let published = need_ws!(
        "each_field_that_is_not_built_is_refused_by_name",
        PUBLISHED_REL
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
    let tool = json!([{"type": "function", "function": {"name": "now"}}]);
    for (field, value) in [
        ("repeat_penalty", json!(1.3)),
        ("repetition_penalty", json!(1.3)),
        ("presence_penalty", json!(0.5)),
        ("frequency_penalty", json!(0.5)),
        ("min_p", json!(0.1)),
        ("logit_bias", json!({"2": 5})),
        ("stop", json!(["a"])),
        ("stop", json!("\n")),
        ("tools", tool),
        ("tool_choice", json!("required")),
        ("functions", json!([{"name": "now"}])),
        ("response_format", json!({"type": "json_object"})),
        ("logprobs", json!(true)),
        ("top_logprobs", json!(2)),
        ("ignore_eos", json!(true)),
        ("echo", json!(true)),
        ("best_of", json!(2)),
        ("n", json!(2)),
        ("stream", json!(true)),
        ("temprature", json!(0.5)),
        ("service_tier", json!("flex")),
        ("modalities", json!(["text", "audio"])),
    ] {
        for (path, mut body) in bodies() {
            body[field] = value.clone();
            assert_refused(&app, path, &body, field).await;
        }
    }
}

/// The rows of a table in the Lean model. There a value stands with its kind in front, `.int 5` or
/// `.obj [("a", .str "b")]`.
fn lean_rows<T: serde::de::DeserializeOwned>(test: &str, name: &str) -> Option<Vec<T>> {
    let mut lean = crate::commands::lean_cases::workspace_file_or_skip(
        test,
        "crates/aprender-contracts-staging/lean/ProvableContracts/Theorems/Inference/RequestFields.lean",
    )?;
    for (kind, json) in [
        (".obj []", r#"["obj"]"#),
        (".obj [", r#"["obj", "#),
        (".null", "null"),
        (".arr ", ""),
        (".str ", ""),
        (".bool ", ""),
        (".int ", ""),
        (".num ", ""),
        ("negInt ", "-"),
        ("neg ", "-"),
    ] {
        lean = lean.replace(kind, json);
    }
    Some(crate::commands::lean_cases::rows(&lean, name))
}

/// A name, values it takes, and values it does not.
fn lean_field_cases(test: &str) -> Option<Vec<(String, Vec<Value>, Vec<Value>)>> {
    let rows: Vec<(String, Vec<Value>, Vec<Value>)> = lean_rows(test, "cases")?;
    let values = |list: Vec<Value>| list.into_iter().map(objects).collect();
    Some(
        rows.into_iter()
            .map(|(name, taken, refused)| (name, values(taken), values(refused)))
            .collect(),
    )
}

/// `["obj", ["a", 1]]` is the object `{"a": 1}`.
fn objects(value: Value) -> Value {
    let Value::Array(list) = value else {
        return value;
    };
    if list.first() != Some(&json!("obj")) {
        return list.into_iter().map(objects).collect();
    }
    let field = |pair: &Value| {
        let name = pair[0].as_str().expect("a name").to_string();
        (name, objects(pair[1].clone()))
    };
    Value::Object(list[1..].iter().map(field).collect())
}

/// The names `qwen4_obeys` has a rule for, read out of its source.
fn names_in_the_source() -> std::collections::BTreeSet<String> {
    const SOURCE: &str = include_str!("serve/handler_qwen4.rs");
    let rules = SOURCE.split("\nfn qwen4_obeys(").nth(1);
    let rules = rules.and_then(|rest| rest.split("match field {").nth(1));
    let rules = rules.and_then(|rest| rest.split("\n        _ => ").next());
    let lines = rules.expect("the rules").lines().map(str::trim_start);
    lines
        .filter(|line| line.starts_with(['"', '|']))
        .filter_map(|line| line.split("=>").next())
        .flat_map(|names| names.split('"').skip(1).step_by(2))
        .map(String::from)
        .collect()
}

/// FALSIFY-QWEN4-LIMIT-8079: the token limit of a chat, and the role each message is given to the
/// template with, are those of the Lean model. `/v1/completions` reads `max_tokens` alone.
#[tokio::test]
async fn falsify_qwen4_limit_8079_limits_and_roles_are_those_of_the_lean_model() {
    let Some(role_cases) = lean_rows::<(String, String)>("falsify_qwen4_limit_8079", "roleCases")
    else {
        return;
    };
    let Some(limit_cases) =
        lean_rows::<(Value, Value, usize)>("falsify_qwen4_limit_8079", "limitCases")
    else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let roles = "{% for m in messages %}{{ m.role }}{% endfor %}";
    let path = write_model(dir.path(), Some(roles), Ends::Never);
    let session = crate::commands::qwen4_run::Qwen4CpuSession::open(&path).expect("session opens");
    for (role, read) in role_cases {
        let body = json!({"messages": [{"role": role, "content": "Hi"}]});
        let (text, _) = qwen4_chat_prompt(&session, &body).expect("prompt");
        assert_eq!(text, read, "{role}");
    }
    let plain = tempfile::tempdir().expect("tempdir");
    let app = router(plain.path(), None, Ends::Never);
    for (tokens, completion, limit) in limit_cases {
        let body = json!({"messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": tokens, "max_completion_tokens": completion});
        let (_, found) = qwen4_chat_prompt(&session, &body).expect("prompt");
        assert_eq!(found, limit, "{tokens} and {completion}");
        if completion.is_null() {
            let body = json!({"prompt": "Hi", "max_tokens": tokens});
            let (status, reply) = send(&app, "POST", "/v1/completions", &body).await;
            assert_eq!(status, 200, "{tokens}: {reply}");
            assert_eq!(reply["usage"]["completion_tokens"], limit, "{tokens}");
        }
    }
}

/// FALSIFY-QWEN4-FIELDS-8079: the server takes and refuses what the Lean model does. Asked on the
/// route that reads `prompt` alone, so that every name goes through the table.
#[tokio::test]
async fn falsify_qwen4_fields_8079_the_table_is_that_of_the_lean_model() {
    let Some(table) = lean_field_cases("falsify_qwen4_fields_8079") else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), None, Ends::AtZ);
    assert_eq!(table.len(), 34, "a row for each name");
    let names = table.iter().map(|row| row.0.clone()).collect();
    assert_eq!(names_in_the_source(), names, "a name only one of them has");
    for (name, taken, refused) in &table {
        for value in taken {
            assert_table_row(&app, name, value, false).await;
        }
        for value in refused {
            assert_table_row(&app, name, value, true).await;
        }
    }
    // `true` passes the table and is refused by the check for streaming.
    assert_table_row(&app, "stream", &json!(true), true).await;
    for value in [json!(4), json!(0), json!(false), json!(""), json!([])] {
        assert_table_row(&app, "beam_width", &value, true).await;
    }
    assert_table_row(&app, "beam_width", &Value::Null, false).await;
}

/// The field is accepted, or refused with an error that names it.
async fn assert_table_row(app: &axum::Router, name: &str, value: &Value, refused: bool) {
    let mut body = json!({"prompt": "Hi", "max_tokens": 1});
    body[name] = value.clone();
    let (status, reply) = send(app, "POST", "/v1/completions", &body).await;
    let error = reply["error"].as_str().unwrap_or_default();
    let named = error.contains(&format!("`{name}`"));
    assert_eq!(status != 200, refused, "{name}: {value}: {reply}");
    assert_eq!(named, refused, "{name}: {value}: {reply}");
}

/// What asks for nothing the server does not do is accepted: client libraries send it.
#[tokio::test]
async fn a_default_that_changes_nothing_is_accepted() {
    let published = need_ws!("a_default_that_changes_nothing_is_accepted", PUBLISHED_REL);
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
    let defaults = json!({"temperature": 0, "top_p": 1, "top_k": 1, "n": 1, "best_of": 1,
        "stream": false, "stream_options": {"include_usage": true}, "user": "u", "stop": [],
        "tools": [], "tool_choice": "none", "response_format": {"type": "text"},
        "logit_bias": {}, "logprobs": false, "ignore_eos": false, "echo": false,
        "repeat_penalty": 1.0, "repeat_last_n": 8, "presence_penalty": 0,
        "frequency_penalty": 0, "min_p": 0, "max_tokens": 4, "seed": null, "store": false,
        "functions": [], "function_call": "none", "top_logprobs": 0, "metadata": {"run": "1"},
        "service_tier": "auto", "modalities": ["text"], "parallel_tool_calls": true,
        "prompt_cache_key": "k"});
    let others = json!({"parallel_tool_calls": false, "metadata": {}, "service_tier": "default",
        "user": 5, "seed": -1, "max_tokens": -1, "repeat_last_n": -1, "stream": null,
        "n": null, "stop": null});
    for (path, body) in bodies() {
        let (status, bare) = send(&app, "POST", path, &body).await;
        assert_eq!(status, 200, "{path}: {bare}");
        for fields in [&defaults, &others] {
            let mut full = body.clone();
            let fields = fields.as_object().expect("an object").clone();
            full.as_object_mut().expect("an object").extend(fields);
            let (status, reply) = send(&app, "POST", path, &full).await;
            assert_eq!(status, 200, "{path}: {reply}");
            assert_eq!(reply["choices"], bare["choices"], "{path}");
        }
    }
}

/// In an earlier message only `role` and `content` reach the chat template.
#[tokio::test]
async fn each_other_field_of_a_message_is_refused_by_name() {
    let published = need_ws!(
        "each_other_field_of_a_message_is_refused_by_name",
        PUBLISHED_REL
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
    for (field, value) in [
        ("function_call", json!({"name": "now", "arguments": "{}"})),
        ("tool_call_id", json!("c")),
        ("refusal", json!("no")),
        ("audio", json!({"id": "a"})),
    ] {
        let mut message = json!({"role": "assistant", "content": "4"});
        message[field] = value;
        let body = json!({"messages": [message]});
        let named = format!("messages[].{field}");
        assert_refused(&app, "/v1/chat/completions", &body, &named).await;
    }
    // Empty ones, as a client library echoes them back, are accepted.
    let echoed = json!({"messages": [{"role": "assistant", "content": "4", "refusal": null,
        "function_call": null, "tool_calls": [], "reasoning_content": ""},
        {"role": "user", "content": "Hi", "name": "ann"}]});
    let (status, reply) = chat(&app, echoed).await;
    assert_eq!(status, 200, "{reply}");
}

/// The rule of the APR server: the listed name, `apr` or none.
#[tokio::test]
async fn a_model_this_server_does_not_serve_is_refused() {
    let published = need_ws!(
        "a_model_this_server_does_not_serve_is_refused",
        PUBLISHED_REL
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
    for (path, mut body) in bodies() {
        body["model"] = json!(5);
        let (status, reply) = send(&app, "POST", path, &body).await;
        assert_eq!(status, 400, "{path}: {reply}");
        let why = reply["error"].as_str().unwrap_or_default();
        assert!(why.contains("`model` must be a string"), "{path}: {reply}");
        body["model"] = json!("gpt-4");
        let (status, reply) = send(&app, "POST", path, &body).await;
        assert_eq!(status, 404, "{path}: {reply}");
        assert_eq!(reply["error"]["code"], "model_not_found", "{reply}");
        for served in ["q4", "apr"] {
            body["model"] = json!(served);
            let (status, reply) = send(&app, "POST", path, &body).await;
            assert_eq!(status, 200, "{path} {served}: {reply}");
        }
    }
}

/// An unreadable budget is the caller's mistake, not a field that is not built.
#[tokio::test]
async fn an_unreadable_max_tokens_is_refused_not_replaced() {
    let published = need_ws!(
        "an_unreadable_max_tokens_is_refused_not_replaced",
        PUBLISHED_REL
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
    for (path, mut body) in bodies() {
        body["max_tokens"] = json!("four");
        let (status, reply) = send(&app, "POST", path, &body).await;
        assert_eq!(status, 400, "{path}: {reply}");
        let why = reply["error"].as_str().unwrap_or_default();
        assert!(why.contains("`max_tokens`"), "{path}: {reply}");
    }
}

/// A template that sends the message as typed, so both routes give the model the same two tokens.
const AS_TYPED: &str = "{% for m in messages %}{{ m.content }}{% endfor %}";

/// What apr 0.82.0 answers to "Hi" on the file with no end mark: the greedy tokens 4, 11, 9, 7.
const TODAY: &str = "</think>\u{6}\u{4}\u{2}";

/// The text of the answer to "Hi", with the given fields added.
async fn answer_to_hi(app: &axum::Router, chat_route: bool, extra: &Value) -> Value {
    let (path, mut body) = bodies()[usize::from(chat_route)].clone();
    body["max_tokens"] = json!(4);
    let fields = extra.as_object().expect("an object").clone();
    body.as_object_mut().expect("an object").extend(fields);
    let (status, reply) = send(app, "POST", path, &body).await;
    assert_eq!(status, 200, "{path} {body}: {reply}");
    reply["choices"][0]["text"].clone()
}

#[tokio::test]
async fn temperature_zero_is_byte_equal_to_the_greedy_answer_of_today() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(AS_TYPED), Ends::Never);
    for fields in [
        json!({}),
        json!({"temperature": 0}),
        json!({"temperature": 0, "seed": 7, "top_p": 0.5, "top_k": 5}),
    ] {
        for chat_route in [false, true] {
            assert_eq!(
                answer_to_hi(&app, chat_route, &fields).await,
                TODAY,
                "{fields}"
            );
        }
    }
}

#[tokio::test]
async fn temperature_top_k_top_p_and_seed_reach_the_server_decoder() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(AS_TYPED), Ends::Never);
    let seed_one = json!({"temperature": 100, "top_k": 0, "seed": 1});
    let seed_two = json!({"temperature": 100, "top_k": 0, "seed": 2});
    for chat_route in [false, true] {
        let one = answer_to_hi(&app, chat_route, &seed_one).await;
        assert_ne!(one, TODAY, "temperature, chat {chat_route}");
        assert_eq!(
            one,
            answer_to_hi(&app, chat_route, &seed_one).await,
            "one seed"
        );
        assert_ne!(one, answer_to_hi(&app, chat_route, &seed_two).await, "seed");
        for narrow in [
            json!({"temperature": 100, "top_k": 1}),
            json!({"temperature": 100, "top_p": 0.000_001}),
        ] {
            assert_eq!(
                answer_to_hi(&app, chat_route, &narrow).await,
                TODAY,
                "{narrow}"
            );
        }
    }
}

/// Without `top_k` the draw is among the 40 likeliest tokens, and without `seed`, or with -1, it
/// is that of seed 42.
#[tokio::test]
async fn the_server_draws_with_top_k_40_and_seed_42_unless_told() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(AS_TYPED), Ends::Never);
    let told = json!({"temperature": 100, "top_k": 40, "seed": 42});
    for chat_route in [false, true] {
        let told = answer_to_hi(&app, chat_route, &told).await;
        for (fields, same) in [
            (json!({"temperature": 100}), true),
            (json!({"temperature": 100, "top_k": null, "seed": -1}), true),
            (json!({"temperature": 100, "top_k": 0}), false),
            (json!({"temperature": 100, "seed": 0}), false),
        ] {
            let drawn = answer_to_hi(&app, chat_route, &fields).await;
            assert_eq!(drawn == told, same, "{fields}: {drawn}, {told}");
        }
    }
}

#[tokio::test]
async fn a_sampling_value_that_cannot_be_used_is_refused_by_name() {
    let published = need_ws!(
        "a_sampling_value_that_cannot_be_used_is_refused_by_name",
        PUBLISHED_REL
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(&published), Ends::AtZ);
    for (field, value) in [
        ("temperature", json!(-1)),
        ("temperature", json!("hot")),
        ("top_p", json!(5)),
        ("top_k", json!(-1)),
        ("seed", json!(1.5)),
        ("seed", json!(-2)),
        ("max_tokens", json!(-2)),
    ] {
        for (path, mut body) in bodies() {
            body[field] = value.clone();
            let (status, reply) = send(&app, "POST", path, &body).await;
            assert_eq!(status, 400, "{path} {body}: {reply}");
            let why = reply["error"].as_str().unwrap_or_default();
            assert!(why.contains(&format!("`{field}`")), "{path}: {reply}");
        }
    }
}

#[tokio::test]
async fn an_answer_says_what_it_is_and_which_model_gave_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = router(dir.path(), Some(AS_TYPED), Ends::Never);
    let kinds = [
        ("cmpl-", "text_completion"),
        ("chatcmpl-", "chat.completion"),
    ];
    for ((path, body), (id, object)) in bodies().into_iter().zip(kinds) {
        let (status, reply) = send(&app, "POST", path, &body).await;
        assert_eq!(status, 200, "{reply}");
        let said = reply["id"].as_str().unwrap_or_default();
        assert!(said.starts_with(id), "{reply}");
        assert_eq!(reply["object"], object, "{reply}");
        assert_eq!(reply["model"], "q4", "{reply}");
        assert!(reply["created"].as_i64() > Some(0), "{reply}");
    }
}
