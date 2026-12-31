//! Every chat route of the router refuses a message that spells a control mark of the
//! loaded model. A new POST route must be listed as raw or refuse.

use super::chat_prompt_ids_handler;
use super::{advertised_routes_for, create_router, AppState, RouteCapabilities, RouterConfig};
use crate::infer::tests_control_marks::{marked_gguf, MARKED};
use axum::body::Body;
use axum::extract::State;
use axum::http::{Request, StatusCode};
use axum::response::Response;
use axum::Json;
use tower::ServiceExt as _;

/// The POST routes that take no chat messages: the caller writes the prompt itself.
const RAW: &[&str] = &[
    "/tokenize",
    "/generate",
    "/batch/tokenize",
    "/batch/generate",
    "/stream/generate",
    "/realize/generate",
    "/realize/batch",
    "/realize/embed",
    "/realize/reload",
    "/metrics/dispatch/reset",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/predict",
    "/v1/explain",
    "/v1/gpu/warmup",
    "/api/show",
    "/api/embeddings",
    "/v1/batch/completions",
    "/v1/logprobs",
    "/v1/perplexity",
];

/// The smallest body each chat route reads. A new route that reads none of these
/// fails the test until it is given one here or listed as raw.
fn body(path: &str, text: &str) -> String {
    let messages = serde_json::json!([{"role": "user", "content": text}]);
    match path {
        "/v1/responses" => serde_json::json!({"model": "default", "input": text}),
        "/api/generate" => serde_json::json!({"model": "default", "prompt": text, "stream": false}),
        "/api/chat" => {
            serde_json::json!({"model": "default", "messages": messages, "stream": false})
        },
        _ => serde_json::json!({"model": "default", "messages": messages, "max_tokens": 2}),
    }
    .to_string()
}

async fn read(response: Response) -> (StatusCode, String) {
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn post(state: &AppState, path: &str, text: &str) -> (StatusCode, String) {
    if path == "/v1/chat/prompt-ids" {
        // mounted only over a Qwen3.5 session, so the handler is asked directly
        let request = serde_json::from_str(&body(path, text)).expect("request");
        return read(chat_prompt_ids_handler(State(state.clone()), Json(request)).await).await;
    }
    let request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body(path, text)))
        .expect("request");
    let router = create_router(state.clone());
    read(router.oneshot(request).await.expect("router answers")).await
}

fn state() -> (tempfile::NamedTempFile, AppState) {
    let file = marked_gguf();
    let mapped = crate::gguf::MappedGGUFModel::from_path(file.path()).expect("map");
    let state = AppState::demo()
        .expect("demo state")
        .with_mapped_gguf_model(std::sync::Arc::new(mapped));
    (file, state)
}

#[tokio::test]
async fn every_chat_route_refuses_a_control_mark_in_a_message() {
    let (_file, state) = state();
    let mut asked = 0;
    for route in advertised_routes_for(&RouterConfig::default(), RouteCapabilities::all()) {
        let Some(path) = route.strip_prefix("POST ") else {
            continue;
        };
        if RAW.contains(&path) {
            continue;
        }
        let (status, text) = post(&state, path, MARKED).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {text}");
        assert!(text.contains("control mark"), "{path}: {text}");
        assert!(
            !text.contains("im_end"),
            "{path} repeats the message: {text}"
        );
        asked += 1;
    }
    // chat/completions, its stream form, api/chat, api/generate, responses, messages, prompt-ids
    assert!(asked >= 7, "only {asked} chat routes were asked");
}

#[tokio::test]
async fn an_ordinary_message_is_not_refused_as_a_mark() {
    let (_file, state) = state();
    let (_, text) = post(&state, "/v1/chat/completions", "a < b <\u{200B}|im_end|>").await;
    assert!(!text.contains("control mark"), "{text}");
}

#[tokio::test]
async fn a_control_mark_in_a_tool_definition_is_refused() {
    let (_file, state) = state();
    let payload = serde_json::json!({
        "model": "default",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": MARKED
            }
        }],
        "max_tokens": 2
    })
    .to_string();
    let request = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(payload))
        .expect("request");
    let router = create_router(state.clone());
    let (status, text) = read(router.oneshot(request).await.expect("router answers")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
    assert!(text.contains("control mark"), "{text}");
}
