//! #7484 G-01: `POST /v1/messages` Anthropic Messages API tests.

use axum::{
    body::Body,
    http::{header, Request, StatusCode},
};
use serde_json::Value;
use tower::util::ServiceExt;

use super::native_routes_2376::{body_string, post};
use crate::api::{create_router, AppState};

#[tokio::test]
async fn bad_requests_return_400_anthropic_error_or_sanitized_json() {
    let s = AppState::demo_mock().expect("mock");
    let m = r#""messages":[{"role":"user","content":"x"}]"#;
    let empty = r#"{"model":"m","max_tokens":8,"messages":[]}"#.into();
    let cases = [
        (format!(r#"{{"model":"m",{m}}}"#), "max_tokens"),
        (
            format!(r#"{{"model":"m","max_tokens":0,{m}}}"#),
            "max_tokens",
        ),
        (format!(r#"{{"max_tokens":8,{m}}}"#), "model"),
        (empty, "messages"),
    ];
    for (body, needle) in cases {
        let (st, raw) = post(s.clone(), "/v1/messages", &body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        let p: Value = serde_json::from_str(&raw).expect("json");
        assert_eq!(p["type"], "error");
        assert_eq!(p["error"]["type"], "invalid_request_error");
        let msg = p["error"]["message"].as_str().expect("msg");
        assert!(msg.contains(needle), "{msg}");
    }
    let (st, raw) = post(s, "/v1/messages", "{not json").await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(serde_json::from_str::<Value>(&raw)
        .expect("json")
        .get("error")
        .is_some());
}

#[tokio::test]
#[cfg(feature = "gpu")]
async fn post_v1_messages_non_streaming_and_streaming() {
    let state = super::serve_dead_routes_3991::generating_quantized_state();
    let req = r#"{"model":"m","max_tokens":4,"system":"be brief","messages":[{"role":"user","content":"What is 2+2?"}]}"#;
    let (st, raw) = post(state.clone(), "/v1/messages", req).await;
    assert_eq!(st, StatusCode::OK);
    let p: Value = serde_json::from_str(&raw).expect("json");
    assert!(p["id"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(p["type"], "message");
    assert_eq!(p["role"], "assistant");
    assert_eq!(p["model"], "m");
    assert_eq!(p["content"][0]["type"], "text");
    assert!(!p["content"][0]["text"].as_str().unwrap_or("").is_empty());
    let sr = p["stop_reason"].as_str();
    assert!(matches!(sr, Some("end_turn" | "max_tokens")));
    assert!(p["usage"]["input_tokens"].as_u64().is_some_and(|n| n > 0));
    assert!(p["usage"]["output_tokens"].as_u64().is_some_and(|n| n > 0));

    let sreq = r#"{"model":"m","max_tokens":4,"stream":true,"messages":[{"role":"user","content":"What is 2+2?"}]}"#;
    let http = Request::post("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(sreq))
        .expect("req");
    let resp = create_router(state).oneshot(http).await.expect("resp");
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok());
    assert!(ct.is_some_and(|c| c.starts_with("text/event-stream")));
    let raw = body_string(resp).await;
    let evts: Vec<_> = raw
        .lines()
        .filter_map(|l| l.strip_prefix("event: "))
        .collect();
    assert_eq!(evts.first().copied(), Some("message_start"));
    assert_eq!(evts.last().copied(), Some("message_stop"));
    for e in "content_block_start,content_block_delta,content_block_stop,message_delta".split(',') {
        assert!(evts.contains(&e), "missing {e} in {evts:?}");
    }
}
