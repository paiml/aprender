//! SERVE-PARITY 0.77.0 (#6570, `contracts/serve-parity-077-v1.yaml`): the HTTP surface
//! every S1/S5 receipt is read from, checked on the REAL GGUF router over both dense
//! serving states (CPU and batched-GPU) without a socket.
//!
//! SP077-INV-003 says no cell is scored from intent: device from `/health`, model facts
//! from `/v1/effective-config` and `/api/tags`, and every failure as a JSON envelope a
//! harness can parse. A receipt is only as true as these endpoints, so they must agree
//! with each other and with the file being served:
//!
//! - `/v1/models` is the OpenAI list envelope with a stable, non-zero `created`.
//! - `/health` is `ok`/200 with a model loaded, and names the same device, version and
//!   loaded state as `/v1/effective-config` (FALSIFY-SP077-004 reads `compute_mode`).
//! - `/v1/effective-config` measures the served file (format, size, quantization equal
//!   to `/api/tags`, architecture, configured context) and never fakes a commit.
//! - every 4xx is `application/json` with a string `error` and no parser internals.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use serde_json::Value;
use tower::ServiceExt;

use super::auth::AuthGate;
use super::handlers::{gguf_parity_routers_for_test, ParityRouters};

/// One response: status, `content-type`, `allow`, and the body parsed as JSON.
struct Reply {
    status: StatusCode,
    content_type: String,
    allow: Option<String>,
    body: Value,
}

async fn send(router: &axum::Router, req: Request<Body>) -> Reply {
    let resp = router.clone().oneshot(req).await.expect("route");
    let header_str = |name| {
        resp.headers()
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    };
    let content_type = header_str(header::CONTENT_TYPE).unwrap_or_default();
    let allow = header_str(header::ALLOW);
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("body");
    let body = serde_json::from_slice(&bytes).unwrap_or_else(|_| {
        panic!(
            "{status}: body is not JSON: {:?}",
            String::from_utf8_lossy(&bytes)
        )
    });
    Reply {
        status,
        content_type,
        allow,
        body,
    }
}

async fn get(router: &axum::Router, uri: &str) -> Reply {
    let req = Request::builder().uri(uri).body(Body::empty()).unwrap();
    send(router, req).await
}

async fn post(router: &axum::Router, uri: &str, content_type: Option<&str>, body: &str) -> Reply {
    let mut req = Request::builder().method(Method::POST).uri(uri);
    if let Some(ct) = content_type {
        req = req.header(header::CONTENT_TYPE, ct);
    }
    send(router, req.body(Body::from(body.to_string())).unwrap()).await
}

fn open_routers() -> ParityRouters {
    gguf_parity_routers_for_test(&AuthGate::disabled())
}

/// `GET /v1/models` (crux-C-33): `{object:"list", data:[{id, object:"model",
/// created>0, owned_by}]}`, `created` the model-load instant — the same on every
/// request, never the request time.
#[tokio::test]
async fn v1_models_is_the_openai_list_envelope_with_a_stable_created() {
    let p = open_routers();
    for (label, router) in &p.routers {
        let first = get(router, "/v1/models").await;
        assert_eq!(first.status, StatusCode::OK, "{label}: {}", first.body);
        let b = &first.body;
        assert_eq!(b["object"], "list", "{label}: {b}");
        let data = b["data"].as_array().expect("data is an array");
        assert!(
            !data.is_empty(),
            "{label}: a serving process lists its model: {b}"
        );
        for m in data {
            assert!(
                m["id"].as_str().is_some_and(|id| !id.is_empty()),
                "{label}: {m}"
            );
            assert_eq!(m["object"], "model", "{label}: {m}");
            assert!(m["created"].as_i64().is_some_and(|c| c > 0), "{label}: {m}");
            assert!(m["owned_by"].is_string(), "{label}: {m}");
        }
        let second = get(router, "/v1/models").await;
        assert_eq!(
            first.body["data"][0]["created"], second.body["data"][0]["created"],
            "{label}: `created` moved between requests"
        );
    }
}

/// `/health` on a loaded server: 200 `ok`, `model_loaded`, a version, a known
/// `compute_mode`, and a monotonic `uptime_sec`.
#[tokio::test]
async fn health_reports_a_loaded_ready_server() {
    let p = open_routers();
    for (label, router) in &p.routers {
        let h1 = get(router, "/health").await;
        assert_eq!(h1.status, StatusCode::OK, "{label}: {}", h1.body);
        let b = &h1.body;
        assert_eq!(b["status"], "ok", "{label}: {b}");
        assert_eq!(b["model_loaded"], true, "{label}: {b}");
        assert!(
            b["version"].as_str().is_some_and(|v| !v.is_empty()),
            "{label}: {b}"
        );
        assert!(
            matches!(b["compute_mode"].as_str(), Some("cpu" | "gpu")),
            "{label}: {b}"
        );
        let h2 = get(router, "/health").await;
        let (u1, u2) = (
            b["uptime_sec"].as_f64().expect("uptime_sec"),
            h2.body["uptime_sec"].as_f64().expect("uptime_sec"),
        );
        assert!(0.0 <= u1 && u1 <= u2, "{label}: uptime went {u1} -> {u2}");
    }
}

/// FALSIFY-SP077-004 reads the device from `/health`; `/v1/effective-config` is the
/// receipt's provenance block. They describe ONE process: the device class, the
/// version, the loaded state and the process clock must agree.
#[tokio::test]
async fn health_and_effective_config_describe_the_same_process() {
    let p = open_routers();
    for (label, router) in &p.routers {
        let h = get(router, "/health").await.body;
        let ec = get(router, "/v1/effective-config").await.body;
        let class = ec["compute_class"].as_str().expect("compute_class");
        let mode = h["compute_mode"].as_str().expect("compute_mode");
        assert_eq!(
            mode == "cpu",
            class == "cpu",
            "{label}: /health says {mode}, /v1/effective-config says {class}"
        );
        assert_eq!(h["version"], ec["server"]["version"], "{label}");
        assert_eq!(h["model_loaded"], ec["model"]["loaded"], "{label}");
        assert!(
            ec["server"]["uptime_sec"].as_f64().expect("uptime") >= 0.0,
            "{label}: {ec}"
        );
        assert!(
            ec["backend_loaded"]
                .as_array()
                .is_some_and(|b| !b.is_empty()),
            "{label}: a loaded server names a resident backend: {ec}"
        );
    }
}

/// `/v1/effective-config` measures the served file, and its quantization is the
/// value `/api/tags` publishes (FALSIFY-SP077-007 compares that by VALUE).
#[tokio::test]
async fn effective_config_measures_the_served_file() {
    let p = open_routers();
    for (label, router) in &p.routers {
        let ec = get(router, "/v1/effective-config").await.body;
        let tags = get(router, "/api/tags").await.body;
        let m = &ec["model"];
        assert_eq!(m["format"], "gguf", "{label}: {ec}");
        assert_eq!(m["architecture"], "llama", "{label}: {ec}");
        assert_eq!(m["quantization"], "Q4_K", "{label}: {ec}");
        assert_eq!(
            m["quantization"], tags["models"][0]["details"]["quantization_level"],
            "{label}: /v1/effective-config and /api/tags disagree on the quantization"
        );
        assert_eq!(m["size_bytes"], p.file_len, "{label}: {ec}");
        assert_eq!(m["context_length"], p.context_length, "{label}: {ec}");
        assert_ne!(
            ec["server"]["build_commit"], "unknown",
            "{label}: an absent commit is null, never a fake one: {ec}"
        );
    }
}

/// The failure shapes a harness meets: every one is `application/json` with a string
/// `error`, and none quotes a serde parse position.
fn assert_error_envelope(label: &str, case: &str, r: &Reply, status: StatusCode) {
    assert_eq!(r.status, status, "{label} {case}: {}", r.body);
    assert!(
        r.content_type.starts_with("application/json"),
        "{label} {case}: content-type {:?}",
        r.content_type
    );
    let err = r.body["error"]
        .as_str()
        .unwrap_or_else(|| panic!("{label} {case}: `error` must be a string: {}", r.body));
    assert!(!err.is_empty(), "{label} {case}: empty error");
    let text = r.body.to_string();
    assert!(
        !text.contains(" at line ") && !text.contains("column "),
        "{label} {case}: parser internals leaked: {text}"
    );
}

#[tokio::test]
async fn every_client_error_is_a_json_envelope() {
    let p = open_routers();
    let chat = "/v1/chat/completions";
    for (label, router) in &p.routers {
        let r = get(router, "/v1/no-such-route").await;
        assert_error_envelope(label, "unknown route", &r, StatusCode::NOT_FOUND);
        assert!(
            r.body["routes"]
                .as_array()
                .is_some_and(|rs| rs.iter().any(|x| x == "GET /v1/models")),
            "{label}: the 404 lists the mounted routes: {}",
            r.body
        );

        let r = post(router, chat, Some("application/json"), "{not json").await;
        assert_error_envelope(label, "malformed JSON", &r, StatusCode::BAD_REQUEST);

        let r = post(router, chat, None, r#"{"messages":[]}"#).await;
        assert_error_envelope(
            label,
            "missing content-type",
            &r,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
        );

        let r = get(router, chat).await;
        assert_error_envelope(label, "wrong method", &r, StatusCode::METHOD_NOT_ALLOWED);
        assert!(
            r.allow.as_deref().is_some_and(|a| a.contains("POST")),
            "{label}: the 405 keeps its `allow` header: {:?}",
            r.allow
        );
    }
}

/// Auth sits OUTSIDE the sanitizer, so its refusal must carry the envelope itself —
/// `/health` included (the auth contract exempts no route).
#[tokio::test]
async fn an_unauthenticated_request_is_a_json_envelope_on_every_probe() {
    let p = gguf_parity_routers_for_test(&AuthGate::deny_all());
    for (label, router) in &p.routers {
        for uri in ["/health", "/v1/models", "/v1/effective-config"] {
            let r = get(router, uri).await;
            assert_error_envelope(label, uri, &r, StatusCode::UNAUTHORIZED);
        }
    }
}
