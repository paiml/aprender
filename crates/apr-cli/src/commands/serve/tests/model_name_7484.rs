#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use axum::body::{to_bytes, Body};
use axum::http::{Method, Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

async fn hit(
    app: axum::Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    let req_body = if let Some(b) = body {
        builder = builder.header("content-type", "application/json");
        Body::from(b.to_string())
    } else {
        Body::empty()
    };
    let resp = app
        .oneshot(builder.body(req_body).expect("request"))
        .await
        .expect("response");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.expect("body");
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn gguf_serve_router_reports_store_name_and_rejects_unknown_model() {
    let store_name = "Qwen/Qwen2.5-Test-7484";
    let f = tests_tags_health_sp13::fixture();
    let total_layers = u32::try_from(f.owned_model().layers().len()).expect("layers");
    let mut cfg = f.config.clone();
    cfg.model_name = Some(store_name.to_string());
    let offload = Some(super::super::offload_report(&cfg, 0, total_layers));
    let state = build_cpu_gguf_state(
        f.owned_model(),
        f.vocab.clone(),
        Some(f.mapped.clone()),
        &cfg,
        offload,
    )
    .expect("cpu state");
    let app =
        build_gguf_router(state, &cfg, super::super::auth::AuthGate::disabled()).into_router();

    let (status, models) = hit(app.clone(), Method::GET, "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK, "{models}");
    assert_eq!(models["data"][0]["id"], store_name, "{models}");

    let unknown = "wrong/model-7484";
    for (uri, payload) in [
        (
            "/v1/chat/completions",
            json!({"model": unknown, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
        ),
        (
            "/v1/completions",
            json!({"model": unknown, "prompt": "hi", "max_tokens": 1}),
        ),
        (
            "/v1/messages",
            json!({"model": unknown, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/responses",
            json!({"model": unknown, "input": "hi", "max_output_tokens": 1}),
        ),
    ] {
        let (st, body) = hit(app.clone(), Method::POST, uri, Some(payload)).await;
        assert_eq!(st, StatusCode::NOT_FOUND, "{uri} unknown: {body}");
        assert!(
            body.to_string().contains(unknown),
            "{uri} must name {unknown}: {body}"
        );
    }

    for (uri, payload) in [
        (
            "/v1/chat/completions",
            json!({"model": store_name, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
        ),
        (
            "/v1/completions",
            json!({"model": store_name, "prompt": "hi", "max_tokens": 1}),
        ),
        (
            "/v1/messages",
            json!({"model": store_name, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/responses",
            json!({"model": store_name, "input": "hi", "max_output_tokens": 1}),
        ),
    ] {
        let (st, body) = hit(app.clone(), Method::POST, uri, Some(payload)).await;
        assert_eq!(st, StatusCode::OK, "{uri} known store model: {body}");
    }
}

#[test]
fn dispatch_run_threads_store_name_into_serve_config() {
    // `model_name::resolve` finds the store name; dispatch_run.rs hands it to `dispatch_serve`.
    let dispatch: String = include_str!("../../../dispatch_run.rs")
        .split_whitespace()
        .collect();
    assert!(
        dispatch.contains("let(path,model_name)=crate::commands::serve::model_name::resolve(")
            && dispatch.contains("dispatch_serve(&path,model_name,"),
        "dispatch_run.rs must preserve store name into ServerConfig.model_name"
    );
    let resolver = include_str!("../model_name.rs");
    assert!(
        resolver.contains("store_name_for_path(&path)")
            && resolver.contains("Some(arg.to_string())"),
        "model_name.rs must return the store name with the path"
    );
}

#[test]
fn server_embedding_attaches_resolved_model_name() {
    let src = include_str!("../server_embedding.rs");
    assert!(
        src.contains("resolved_model_name") && src.contains("with_name"),
        "server_embedding.rs must attach resolved_model_name() via ModelSourceInfo::with_name"
    );
}

#[tokio::test]
async fn build_gguf_router_overrides_path_stem_when_config_model_name_set() {
    let f = tests_tags_health_sp13::fixture();
    let mut cfg = f.config.clone();
    let store_name = "org/explicit-override-7484";
    cfg.model_name = Some(store_name.to_string());
    let state = realizar::api::AppState::demo()
        .expect("demo")
        .with_model_source(realizar::api::ModelSourceInfo::from_path(
            std::path::Path::new("/tmp/deadbeef.gguf"),
        ));
    let app =
        build_gguf_router(state, &cfg, super::super::auth::AuthGate::disabled()).into_router();
    let (status, models) = hit(app, Method::GET, "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK, "{models}");
    assert_eq!(models["data"][0]["id"], store_name, "{models}");
}

#[tokio::test]
async fn build_gguf_router_ignores_blank_config_model_name() {
    let f = tests_tags_health_sp13::fixture();
    let mut cfg = f.config.clone();
    cfg.model_name = Some("   ".to_string());
    let preserved = "org/already-configured-7484";
    let state = realizar::api::AppState::demo()
        .expect("demo")
        .with_model_source(realizar::api::ModelSourceInfo::from_path(
            std::path::Path::new("/tmp/deadbeef.gguf"),
        ))
        .with_served_model_name(preserved);
    let app =
        build_gguf_router(state, &cfg, super::super::auth::AuthGate::disabled()).into_router();
    let (status, models) = hit(app, Method::GET, "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK, "{models}");
    assert_eq!(models["data"][0]["id"], preserved, "{models}");
}
