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

fn path_only_app() -> axum::Router {
    let source = ModelSourceInfo::from_path(std::path::Path::new("/tmp/tiny.gguf"));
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

#[tokio::test]
async fn get_models_reports_store_name_instead_of_default() {
    let (status, body) = send(store_named_app(), Method::GET, "/models", None).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(body["models"][0]["id"], STORE_NAME, "body: {body}");
    assert_eq!(body["models"][0]["name"], STORE_NAME, "body: {body}");
}

#[tokio::test]
async fn ollama_routes_accept_omitted_and_advertised_tag_and_reject_unknown() {
    for (app, expected_name, expected_tag) in [
        (store_named_app(), STORE_NAME, format!("{STORE_NAME}:latest")),
        (path_only_app(), "tiny", "tiny:latest".to_string()),
    ] {
        let (st, tags) = send(app.clone(), Method::GET, "/api/tags", None).await;
        assert_eq!(st, StatusCode::OK, "tags: {tags}");
        assert_eq!(tags["models"][0]["name"], expected_tag, "tags: {tags}");
        assert_eq!(tags["models"][0]["model"], expected_tag, "tags: {tags}");

        for (uri, base) in [
            (
                "/api/chat",
                json!({"messages": [{"role": "user", "content": "hi"}], "stream": false, "options": {"num_predict": 1}}),
            ),
            (
                "/api/generate",
                json!({"prompt": "hi", "stream": false, "options": {"num_predict": 1}}),
            ),
        ] {
            // Omitted model -> 200 with served name
            let (st, body) = send(app.clone(), Method::POST, uri, Some(base.clone())).await;
            assert_eq!(st, StatusCode::OK, "{uri} omitted: {body}");
            assert_eq!(body["model"], expected_name, "{uri} omitted: {body}");

            // Advertised /api/tags name and bare served name -> 200
            for ok_model in [expected_tag.as_str(), expected_name] {
                let mut req = base.clone();
                req["model"] = json!(ok_model);
                let (st, body) = send(app.clone(), Method::POST, uri, Some(req)).await;
                assert_eq!(st, StatusCode::OK, "{uri} model={ok_model}: {body}");
            }

            // Unknown model -> 404
            let mut req = base.clone();
            req["model"] = json!("nonexistent-ollama-7484");
            let (st, body) = send(app.clone(), Method::POST, uri, Some(req)).await;
            assert_eq!(st, StatusCode::NOT_FOUND, "{uri} unknown: {body}");
        }
    }
}

#[tokio::test]
async fn embedding_routes_enforce_unknown_model_and_report_store_name() {
    for uri in ["/v1/embeddings", "/realize/embed"] {
        // Unknown model -> 404
        let (st, body) = send(
            store_named_app(),
            Method::POST,
            uri,
            Some(json!({"model": "nonexistent-embed-7484", "input": "hi"})),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND, "{uri} unknown: {body}");
        assert!(body["error"].as_str().unwrap_or_default().contains("nonexistent-embed-7484"));

        // Omitted model -> 200 with served store name
        let (st, body) = send(
            store_named_app(),
            Method::POST,
            uri,
            Some(json!({"input": "hi"})),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{uri} omitted: {body}");
        assert_eq!(body["model"], STORE_NAME, "{uri} omitted: {body}");

        // Whitespace-only -> 400; untrimmed store name -> 200 with trimmed name
        let (st, body) = send(
            store_named_app(),
            Method::POST,
            uri,
            Some(json!({"model": "   ", "input": "hi"})),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{uri} blank: {body}");

        let (st, body) = send(
            store_named_app(),
            Method::POST,
            uri,
            Some(json!({"model": format!("  {STORE_NAME}  "), "input": "hi"})),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{uri} untrimmed: {body}");
        assert_eq!(body["model"], STORE_NAME, "{uri} untrimmed: {body}");
    }

    // /api/embeddings also rejects unknown model with 404 and accepts advertised tag
    let (st, body) = send(
        store_named_app(),
        Method::POST,
        "/api/embeddings",
        Some(json!({"model": "nonexistent-embed-7484", "prompt": "hi"})),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND, "/api/embeddings unknown: {body}");

    let (st, body) = send(
        store_named_app(),
        Method::POST,
        "/api/embeddings",
        Some(json!({"model": format!("{STORE_NAME}:latest"), "prompt": "hi"})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "/api/embeddings tag: {body}");
}

#[tokio::test]
async fn blank_and_untrimmed_model_are_handled_consistently_across_openai_and_anthropic_routes() {
    let untrimmed = format!("  {STORE_NAME}  ");
    for (uri, blank_body, untrimmed_body) in [
        (
            "/v1/chat/completions",
            json!({"model": "   ", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
            json!({"model": untrimmed, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
        ),
        (
            "/v1/completions",
            json!({"model": "   ", "prompt": "hi", "max_tokens": 1}),
            json!({"model": untrimmed, "prompt": "hi", "max_tokens": 1}),
        ),
        (
            "/v1/messages",
            json!({"model": "   ", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}),
            json!({"model": untrimmed, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/responses",
            json!({"model": "   ", "input": "hi", "max_output_tokens": 1}),
            json!({"model": untrimmed, "input": "hi", "max_output_tokens": 1}),
        ),
    ] {
        let (st, body) = send(store_named_app(), Method::POST, uri, Some(blank_body)).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{uri} blank: {body}");

        let (st, body) = send(store_named_app(), Method::POST, uri, Some(untrimmed_body)).await;
        assert_eq!(st, StatusCode::OK, "{uri} untrimmed: {body}");
        assert_eq!(body["model"], STORE_NAME, "{uri} must echo trimmed name: {body}");
    }

    // Empty `""` on OpenAI chat/completions resolves to configured served name (not `""`)
    let (st, body) = send(
        store_named_app(),
        Method::POST,
        "/v1/chat/completions",
        Some(json!({"model": "", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "chat empty model: {body}");
    assert_eq!(body["model"], STORE_NAME, "chat empty model echo: {body}");

    let (st, body) = send(
        store_named_app(),
        Method::POST,
        "/v1/completions",
        Some(json!({"model": "", "prompt": "hi", "max_tokens": 1})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "completions empty model: {body}");
    assert_eq!(body["model"], STORE_NAME, "completions empty model echo: {body}");
}
