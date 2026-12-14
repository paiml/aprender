//! aprender#8808: `top_p` refusals on the generate routes, driven through the router.
//!
//! `check_top_p` runs first in each handler, before any model lookup, so these
//! requests use a model-less state (`AppState::demo_mock`) and must still answer 400.
//! Deleting one of the three `check_top_p` call sites turns its 400 rows into 503.

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use tower::util::ServiceExt;

use crate::api::{create_router, AppState};

/// Every route the three `check_top_p` call sites serve, aliases included.
const TOP_P_ROUTES: [&str; 5] = [
    "/generate",
    "/stream/generate",
    "/realize/generate",
    "/batch/generate",
    "/realize/batch",
];

/// Sampling fields that the handlers must refuse with 400 before generation.
const REFUSED: [&str; 3] = [
    r#""strategy":"greedy","top_p":1.5,"temperature":1.0"#,
    r#""strategy":"top_p","top_p":0.0,"temperature":1.0"#,
    r#""strategy":"top_p","top_p":0.0,"temperature":0.0"#,
];

/// A valid nucleus request: it must not be refused for `top_p`.
const VALID: &str = r#""strategy":"top_p","top_p":0.9,"temperature":1.0"#;

/// Batch routes take `prompts`; the single-prompt routes take `prompt`.
fn request_body(uri: &str, sampling: &str) -> String {
    let prompt = if uri.contains("batch") {
        r#""prompts":["token5"]"#
    } else {
        r#""prompt":"token5""#
    };
    format!(r#"{{{prompt},"max_tokens":2,{sampling}}}"#)
}

async fn send(uri: &str, body: String) -> (StatusCode, String) {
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

#[tokio::test]
async fn refused_top_p_is_400_on_every_generate_route() {
    for uri in TOP_P_ROUTES {
        for sampling in REFUSED {
            let (status, body) = send(uri, request_body(uri, sampling)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {sampling}: {body}");
            assert!(body.contains("top_p"), "{uri} {sampling}: 400 must name top_p: {body}");
        }
    }
}

#[tokio::test]
async fn valid_top_p_is_not_refused_on_any_generate_route() {
    for uri in TOP_P_ROUTES {
        let (status, body) = send(uri, request_body(uri, VALID)).await;
        assert_ne!(status, StatusCode::BAD_REQUEST, "{uri} refused a valid top_p: {body}");
    }
}
