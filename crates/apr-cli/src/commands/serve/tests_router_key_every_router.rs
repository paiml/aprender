//! `apr-serve-api-key-auth-v1`: each router `apr serve` builds asks for the configured key.
//!
//! Here: realizar's router (GGUF, APR and SafeTensors on the engine), the APR CPU router
//! and the SafeTensors router. The `qwen4exp` router is tested in `qwen4_run_tests.rs`,
//! beside the writer of its model file. The wgpu router needs a GPU device; only
//! `tests_router_auth_5478`, which reads the source, covers it.

use super::*;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use tower::ServiceExt as _;

const KEY: &str = "router-key";

fn with_key() -> ServerConfig {
    ServerConfig {
        api_key: Some(KEY.to_string()),
        ..Default::default()
    }
}

async fn status(app: &axum::Router, method: Method, path: &str, key: Option<&str>) -> StatusCode {
    let mut request = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json");
    if let Some(key) = key {
        request = request.header("authorization", format!("Bearer {key}"));
    }
    let request = request.body(Body::from("{}")).expect("request builds");
    app.clone()
        .oneshot(request)
        .await
        .expect("router answers")
        .status()
}

/// No key and a wrong key are refused on `open` and on `generate`; the right key is let in.
async fn asks_for_its_key(app: axum::Router, open: &str, generate: &str) {
    for key in [None, Some("wrong")] {
        let got = status(&app, Method::GET, open, key).await;
        assert_eq!(got, StatusCode::UNAUTHORIZED, "GET {open} with {key:?}");
        let got = status(&app, Method::POST, generate, key).await;
        assert_eq!(
            got,
            StatusCode::UNAUTHORIZED,
            "POST {generate} with {key:?}"
        );
    }
    let got = status(&app, Method::GET, open, Some(KEY)).await;
    assert_eq!(got, StatusCode::OK, "GET {open} with the key");
}

#[tokio::test]
async fn the_realizar_router_asks_for_its_key() {
    let state = realizar::api::AppState::demo_mock().expect("model-free state");
    let app = build_gguf_router_from_config(state, &with_key()).expect("router builds");
    let app = app.into_router();
    asks_for_its_key(app, "/", "/v1/chat/completions").await;
}

#[tokio::test]
async fn the_apr_cpu_router_asks_for_its_key() {
    let state = AprServerState {
        transformer: None,
        model_type: "demo".to_string(),
        architecture: "demo".to_string(),
        is_transformer: false,
        tokenizer: None,
        embedded_tokenizer: None,
        model_name: "apr".to_string(),
        demo_scripted_tokens: None,
        stop_tokens: Arc::from([]),
    };
    let gate = super::super::auth::AuthGate::try_from_config_and_env(Some(KEY)).expect("gate");
    let app = build_apr_cpu_router(state, gate).into_router();
    asks_for_its_key(app, "/health", "/v1/chat/completions").await;
}

#[tokio::test]
async fn the_safetensors_router_asks_for_its_key() {
    let state = super::super::safetensors::SafeTensorsState {
        transformer: None,
        tokenizer_info: None,
        model_path: "m.safetensors".to_string(),
    };
    let app = super::super::safetensors::gated_safetensors_app(
        serde_json::json!({}),
        true,
        state,
        "m".to_string(),
        &with_key(),
    )
    .expect("router builds")
    .into_router();
    asks_for_its_key(app, "/health", "/v1/chat/completions").await;
}
