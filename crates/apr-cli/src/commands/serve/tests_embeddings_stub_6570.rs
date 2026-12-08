//! SP-14 (#6570): the routers that mount `ollama_stub_table` must never answer an
//! embedding request with a fabricated vector. Before, every one of them returned 200
//! `{"embedding": [0.0; 128]}` — zero norm, wrong width, indistinguishable on the wire
//! from a real embedding. Driven through the REAL router builders.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

/// The request bodies a client actually sends: Ollama legacy, Ollama `/api/embed`,
/// OpenAI, and an empty object. None may be answered with a vector.
const BODIES: [&str; 4] = [
    r#"{"model":"m","prompt":"hello"}"#,
    r#"{"model":"m","input":["hello","world"]}"#,
    r#"{"model":"m","input":"hello"}"#,
    "{}",
];

async fn post(router: &axum::Router, path: &str, body: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// Every embedding route answers 501 with a JSON error that names the route, and the
/// body carries no `embedding`/`embeddings`/`data` vector of any kind.
async fn refuses_every_embedding_request(router: &axum::Router, backend: &str) {
    for path in super::ollama::UNSUPPORTED_EMBEDDING_ROUTES {
        for body in BODIES {
            let (st, reply) = post(router, path, body).await;
            assert_eq!(
                st,
                StatusCode::NOT_IMPLEMENTED,
                "{backend} {path} {body}: {reply}"
            );
            let v: serde_json::Value = serde_json::from_str(&reply)
                .unwrap_or_else(|_| panic!("{backend} {path}: non-JSON error {reply:?}"));
            assert_eq!(v["error"], "not_implemented", "{backend} {path}: {v}");
            assert!(
                v["message"].as_str().is_some_and(|m| m.contains(path)),
                "{backend} {path}: message must name the route: {v}"
            );
            for key in ["embedding", "embeddings", "data"] {
                assert!(
                    v.get(key).is_none(),
                    "{backend} {path}: fabricated `{key}` in {v}"
                );
            }
        }
    }
}

#[tokio::test]
async fn apr_cpu_router_never_returns_a_fake_embedding() {
    let r = super::handlers::build_demo_apr_cpu_router_for_test();
    refuses_every_embedding_request(&r, "APR-CPU").await;
}

#[tokio::test]
async fn safetensors_router_never_returns_a_fake_embedding() {
    let state = super::safetensors::SafeTensorsState {
        transformer: None,
        tokenizer_info: None,
        model_path: "m.safetensors".into(),
    };
    let r = super::safetensors::safetensors_app(
        serde_json::json!({"count": 0}),
        true,
        state,
        "m".into(),
    );
    refuses_every_embedding_request(&r, "SafeTensors").await;
}

/// The bare stub table, with no backend at all, refuses too — so a future router that
/// mounts it inherits the refusal, not a fabricated vector.
#[tokio::test]
async fn the_stub_table_itself_never_returns_a_fake_embedding() {
    let r: axum::Router = super::ollama::add_ollama_stubs(axum::Router::new());
    refuses_every_embedding_request(&r, "stub-table").await;
}
