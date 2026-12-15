//! aprender#8824: out-of-range `top_p` refusals on the chat, completions and Ollama
//! routes, driven through the router.
//!
//! Each route has its own test, so deleting one call site turns exactly one test red.
//! The handlers refuse before any model lookup, so these requests use the model-less
//! `AppState::demo_mock` and must still answer 400 naming `top_p`.

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use tower::util::ServiceExt;

use crate::api::{create_router, AppState};

/// Send one POST to `uri` and return the status and the body text.
async fn post(uri: &str, body: String) -> (StatusCode, String) {
    let state = AppState::demo_mock().expect("model-less AppState");
    let response = create_router(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body))
                .expect("build request"),
        )
        .await
        .expect("dispatch");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("read body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// Assert `uri` answers 400 for `body` and that the 400 names `top_p`.
async fn assert_refused(uri: &str, body: &str) {
    let (status, text) = post(uri, body.to_string()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {body}: {text}");
    assert!(text.contains("top_p"), "{uri} {body}: 400 must name top_p: {text}");
}

#[tokio::test]
async fn v1_chat_completions_refuses_out_of_range_top_p() {
    for top_p in ["-0.5", "1.5", "1e30", "-1e30"] {
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"max_tokens":2,"top_p":{top_p}}}"#
        );
        assert_refused("/v1/chat/completions", &body).await;
    }
}

#[tokio::test]
async fn v1_chat_completions_serves_a_valid_top_p() {
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"top_p":0.9}"#;
    let (status, text) = post("/v1/chat/completions", body.to_string()).await;
    assert_ne!(status, StatusCode::BAD_REQUEST, "valid top_p refused: {text}");
}

/// `/v1/chat/completions/stream` delegates to the chat handler with `stream = true`,
/// so it is refused by the same check.
#[tokio::test]
async fn v1_chat_completions_stream_refuses_out_of_range_top_p() {
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"top_p":-0.5}"#;
    assert_refused("/v1/chat/completions/stream", body).await;
}

#[tokio::test]
async fn v1_completions_refuses_out_of_range_top_p() {
    // `1.00000001` is inside `f32` rounding range of 1.0, so only the f64 check refuses it.
    for top_p in ["-0.5", "1.5", "1.00000001", "1e30"] {
        let body = format!(r#"{{"model":"m","prompt":"hi","max_tokens":2,"top_p":{top_p}}}"#);
        assert_refused("/v1/completions", &body).await;
    }
}

#[tokio::test]
async fn v1_completions_serves_a_valid_top_p() {
    let body = r#"{"model":"m","prompt":"hi","max_tokens":2,"top_p":0.9}"#;
    let (status, text) = post("/v1/completions", body.to_string()).await;
    assert_ne!(status, StatusCode::BAD_REQUEST, "valid top_p refused: {text}");
}

#[tokio::test]
async fn api_chat_refuses_out_of_range_top_p() {
    for top_p in ["-0.5", "1.5"] {
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"hi"}}],"options":{{"top_p":{top_p}}}}}"#
        );
        assert_refused("/api/chat", &body).await;
    }
}

#[tokio::test]
async fn api_generate_refuses_out_of_range_top_p() {
    for top_p in ["-0.5", "1.5"] {
        let body = format!(r#"{{"prompt":"hi","options":{{"top_p":{top_p}}}}}"#);
        assert_refused("/api/generate", &body).await;
    }
}

/// `/v1/messages` refuses every non-null `top_p` by name in its parser
/// (`anthropic_request::refuse_unhonoured_fields`), so this row pins that existing 400.
/// It passes on main; it is not a red-then-green check.
#[tokio::test]
async fn v1_messages_refuses_out_of_range_top_p() {
    for top_p in ["-0.5", "1.5"] {
        let body = format!(
            r#"{{"model":"m","max_tokens":2,"messages":[{{"role":"user","content":"hi"}}],"top_p":{top_p}}}"#
        );
        assert_refused("/v1/messages", &body).await;
    }
}
