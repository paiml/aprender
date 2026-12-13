//! #8636 E3b: `/v1/completions` refuses unknown fields and duplicate keys with HTTP 400.
use axum::http::StatusCode;
use tower::ServiceExt;

async fn hit(r: &axum::Router, body: &str) -> (StatusCode, String) {
    let req = axum::http::Request::post("/v1/completions")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .expect("req");
    let resp = r.clone().oneshot(req).await.expect("oneshot");
    let s = resp.status();
    let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("body");
    (s, String::from_utf8_lossy(&b).into_owned())
}

async fn bad(r: &axum::Router, body: &str, name: &str) {
    let (s, reply) = hit(r, body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {reply}");
    let v: serde_json::Value = serde_json::from_str(&reply).expect("json");
    let err = v["error"].as_str().expect("error");
    assert!(
        err.contains(name) && !err.contains("expected one of"),
        "{err}"
    );
    assert!(!err.contains(['[', ']', '<', '>', '\n']), "{err}");
}

#[tokio::test]
async fn completions_refuses_unknown_and_duplicate_keys_with_400() {
    use super::handlers::{
        build_demo_apr_cpu_router_for_test, parse_strict_completion, GpuCompletionRequest,
    };
    use axum::response::IntoResponse;
    let cpu = build_demo_apr_cpu_router_for_test();
    let gpu_h = |h, b: axum::body::Bytes| async move {
        parse_strict_completion::<GpuCompletionRequest>(&h, &b)
            .map_or_else(|e| e, |r| (StatusCode::OK, r.prompt).into_response())
    };
    let gpu = axum::Router::new().route("/v1/completions", axum::routing::post(gpu_h));
    for r in [&cpu, &gpu] {
        bad(r, r#"{"prompt":"p","seed":1,"seed":null}"#, "seed").await;
        bad(r, r#"{"prompt":"a","prompt":"b"}"#, "prompt").await;
    }
    bad(&cpu, r#"{"prompt":"hi","bad\n[x]<y>":1}"#, "badxy").await;
    let dup = r#"{"prompt":"p","max_tokens":1,"max_tokens":2}"#;
    bad(&cpu, dup, "max_tokens").await;
    bad(&gpu, r#"{"prompt":"p","temperature":0.5}"#, "temperature").await;
    let ok_c = r#"{"prompt":"hi","max_tokens":4,"temperature":0.0,"top_p":0.9}"#;
    assert_ne!(hit(&cpu, ok_c).await.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        hit(&gpu, r#"{"prompt":"hi","max_tokens":4}"#).await.0,
        StatusCode::OK
    );
}
