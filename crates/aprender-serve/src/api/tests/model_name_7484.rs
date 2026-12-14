//! G-03 (#7484): served model name is the store name; unknown model returns
//! documented 404 error, known store name returns 200 across all serve routes.

use axum::{
    body::{to_bytes, Body},
    http::{Method, Request, StatusCode},
};
use serde_json::{json, Value};
use tower::ServiceExt;

use crate::api::{create_router, AppState, ModelSourceInfo};

const STORE_NAME: &str = "Qwen/Qwen2.5-Coder-0.5B-Instruct";

fn store_named_app() -> axum::Router {
    let source = ModelSourceInfo::from_path(std::path::Path::new("/tmp/deadbeef12345678.gguf"))
        .with_name(STORE_NAME);
    let state = AppState::demo()
        .expect("demo state")
        .with_model_source(source);
    create_router(state)
}

async fn send(
    app: axum::Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    let req_body = if let Some(json_body) = body {
        builder = builder.header("content-type", "application/json");
        Body::from(json_body.to_string())
    } else {
        Body::empty()
    };
    let resp = app
        .oneshot(builder.body(req_body).expect("build request"))
        .await
        .expect("router response");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let parsed = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, parsed)
}

#[tokio::test]
async fn get_v1_models_returns_store_name_over_file_stem_and_default() {
    let (status, body) = send(store_named_app(), Method::GET, "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(body["data"][0]["id"], STORE_NAME, "body: {body}");

    let (realize_status, realize_body) =
        send(store_named_app(), Method::GET, "/realize/model", None).await;
    assert_eq!(realize_status, StatusCode::OK, "body: {realize_body}");
    assert_eq!(realize_body["id"], STORE_NAME, "body: {realize_body}");
    assert_eq!(realize_body["name"], STORE_NAME, "body: {realize_body}");
}

#[tokio::test]
async fn unknown_model_returns_documented_404_error_across_all_routes() {
    let unknown = "nonexistent-model-7484";

    // 1. POST /v1/chat/completions (non-streaming & streaming)
    for stream in [false, true] {
        let (status, body) = send(
            store_named_app(),
            Method::POST,
            "/v1/chat/completions",
            Some(json!({
                "model": unknown,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "stream": stream
            })),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "POST /v1/chat/completions stream={stream} must return 404, got {status}: {body}"
        );
        let err = body["error"].as_str().unwrap_or_default();
        assert!(err.contains(unknown), "error must name {unknown}: {body}");
    }

    // 2. POST /v1/completions
    let (status, body) = send(
        store_named_app(),
        Method::POST,
        "/v1/completions",
        Some(json!({
            "model": unknown,
            "prompt": "hi",
            "max_tokens": 1
        })),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "POST /v1/completions must return 404, got {status}: {body}"
    );
    let err = body["error"].as_str().unwrap_or_default();
    assert!(err.contains(unknown), "error must name {unknown}: {body}");

    // 3. POST /v1/messages
    let (status, body) = send(
        store_named_app(),
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": unknown,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "POST /v1/messages must return 404, got {status}: {body}"
    );
    assert_eq!(body["type"], "error", "body: {body}");
    assert_eq!(body["error"]["type"], "not_found_error", "body: {body}");
    let err = body["error"]["message"].as_str().unwrap_or_default();
    assert!(err.contains(unknown), "error must name {unknown}: {body}");

    // 4. POST /v1/responses
    let (status, body) = send(
        store_named_app(),
        Method::POST,
        "/v1/responses",
        Some(json!({
            "model": unknown,
            "input": "hi",
            "max_output_tokens": 1
        })),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "POST /v1/responses must return 404, got {status}: {body}"
    );
    let err = body["error"].as_str().unwrap_or_default();
    assert!(err.contains(unknown), "error must name {unknown}: {body}");
}

#[tokio::test]
async fn known_store_model_returns_200_across_all_routes() {
    let (status, body) = send(
        store_named_app(),
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": STORE_NAME,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(body["model"], STORE_NAME, "body: {body}");

    let (status, body) = send(
        store_named_app(),
        Method::POST,
        "/v1/completions",
        Some(json!({
            "model": STORE_NAME,
            "prompt": "hi",
            "max_tokens": 1
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");

    let (status, body) = send(
        store_named_app(),
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": STORE_NAME,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "hi"}]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(body["model"], STORE_NAME, "body: {body}");

    let (status, body) = send(
        store_named_app(),
        Method::POST,
        "/v1/responses",
        Some(json!({
            "model": STORE_NAME,
            "input": "hi",
            "max_output_tokens": 1
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(body["model"], STORE_NAME, "body: {body}");
}
