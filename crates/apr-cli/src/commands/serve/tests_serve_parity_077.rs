//! SERVE-PARITY 0.77.0 (#6570, `contracts/serve-parity-077-v1.yaml`): the HTTP surface
//! every S1/S5 receipt is read from, checked on the REAL GGUF router over both dense
//! router builders (single-request and batched-router state; both run on CPU in
//! non-CUDA test builds) without a socket.
//!
//! SP077-INV-003 says no cell is scored from intent: device from `/health`, model facts
//! from `/v1/effective-config` and `/api/tags`, and every failure as a JSON envelope a
//! harness can parse. A receipt is only as true as these endpoints, so they must agree
//! with each other and with the file being served:
//!
//! - `/v1/models` is the OpenAI list envelope; `created` is the process start instant.
//! - `/health` is `ok`/200 with a model loaded, and names the same device, version and
//!   loaded state as `/v1/effective-config` (FALSIFY-SP077-004 reads `compute_mode`).
//! - `/v1/effective-config` measures the served file (format, size, quantization equal
//!   to `/api/tags`, architecture, configured context) and reports the build's commit.
//! - every 4xx is `application/json` with a string `error` and no parser internals.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use serde_json::{json, Value};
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

/// Both dense serving states behind `gate`. The labels are pinned because every test
/// below loops over them, and a loop over nothing passes.
fn routers(gate: &AuthGate) -> ParityRouters {
    let p = gguf_parity_routers_for_test(gate);
    let labels: Vec<_> = p.routers.iter().map(|(label, _)| *label).collect();
    assert_eq!(labels, ["cpu", "batched"]);
    p
}

fn open_routers() -> ParityRouters {
    routers(&AuthGate::disabled())
}

// The cross-endpoint checks are pure functions over the bodies, so that
// `every_check_rejects_a_broken_input` can feed each one a broken body. Indexing a
// `Value` yields `null` for a missing key, so two renamed keys compare equal; these
// read every field with a required type instead.

fn str_at<'a>(v: &'a Value, ptr: &str) -> Result<&'a str, String> {
    v.pointer(ptr)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("{ptr} is not a non-empty string: {v}"))
}

fn num_at(v: &Value, ptr: &str) -> Result<f64, String> {
    v.pointer(ptr)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("{ptr} is not a number: {v}"))
}

fn ensure(ok: bool, why: impl FnOnce() -> String) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(why())
    }
}

/// Every `created` in each `/v1/models` body is the load instant that
/// `/v1/effective-config` reports as `server.started_utc`.
fn check_created(bodies: &[&Value], ec: &Value) -> Result<(), String> {
    let started_utc = str_at(ec, "/server/started_utc")?;
    let started = chrono::DateTime::parse_from_rfc3339(started_utc)
        .map_err(|e| format!("started_utc {started_utc:?}: {e}"))?
        .timestamp();
    for body in bodies {
        let data = body["data"].as_array().filter(|d| !d.is_empty());
        let data = data.ok_or_else(|| format!("no models listed: {body}"))?;
        for m in data {
            ensure(m["created"].as_i64() == Some(started), || {
                format!("`created` is not the load instant {started}: {m}")
            })?;
        }
    }
    Ok(())
}

/// `/health` and `/v1/effective-config` name the same device, version and loaded state.
fn check_same_process(health: &Value, ec: &Value) -> Result<(), String> {
    let mode = str_at(health, "/compute_mode")?;
    let class = str_at(ec, "/compute_class")?;
    ensure(
        matches!((mode, class), ("cpu", "cpu") | ("gpu", "cuda" | "wgpu")),
        || format!("/health says {mode}, /v1/effective-config says {class}"),
    )?;
    let (v1, v2) = (str_at(health, "/version")?, str_at(ec, "/server/version")?);
    ensure(v1 == v2, || format!("versions differ: {v1} / {v2}"))?;
    ensure(
        health["model_loaded"] == true && ec["model"]["loaded"] == true,
        || format!("both must say a model is loaded: {health} / {ec}"),
    )
}

/// Three reads taken in order, with a pause between each: `/health`,
/// `/v1/effective-config`, `/health`. One running clock puts them in strict order.
fn check_one_clock(before: &Value, ec: &Value, after: &Value) -> Result<(), String> {
    let first = num_at(before, "/uptime_sec")?;
    let middle = num_at(ec, "/server/uptime_sec")?;
    let last = num_at(after, "/uptime_sec")?;
    ensure(0.0 < first && first < middle && middle < last, || {
        format!("not one running clock: {first} -> {middle} -> {last}")
    })
}

/// `apr` records its commit at build time, so `build_commit` is exactly that stamp:
/// not absent, not `null`, not a placeholder.
fn check_build_commit(ec: &Value) -> Result<(), String> {
    check_build_commit_against(ec, env!("APR_GIT_SHA"))
}

/// Values that name no commit. Rejected on their own, so a build whose stamp is
/// itself a placeholder (`APR_GIT_SHA_OVERRIDE=unknown`) cannot pass by equality.
const COMMIT_PLACEHOLDERS: [&str; 4] = ["unknown", "none", "null", "n/a"];

/// [`check_build_commit`] against an explicit build stamp, so the placeholder rule is
/// testable whatever this build was stamped with.
fn check_build_commit_against(ec: &Value, stamp: &str) -> Result<(), String> {
    let commit = str_at(ec, "/server/build_commit")?;
    ensure(
        !COMMIT_PLACEHOLDERS.contains(&commit.to_ascii_lowercase().as_str()),
        || format!("build_commit {commit:?} is a placeholder, not a commit"),
    )?;
    ensure(commit == stamp, || {
        format!("build_commit {commit:?} is not the build's {stamp:?}")
    })
}

/// An axum rejection frame, or `serde_json`'s `line <L>[, ] column <C>` parse position.
fn leaks_parser_internals(text: &str) -> bool {
    let digits = |s: &str| s.len() - s.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    text.contains("Failed to parse")
        || text.contains("Failed to deserialize")
        || text.split("line ").skip(1).any(|rest| {
            let n = digits(rest);
            let after_line = rest[n..].strip_prefix(',').unwrap_or(&rest[n..]);
            n > 0
                && after_line
                    .strip_prefix(" column ")
                    .is_some_and(|col| digits(col) > 0)
        })
}

/// Long enough for two reads of the process clock to differ.
const CLOCK_STEP: Duration = Duration::from_millis(50);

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
        // `created` is in whole seconds: wait past one so a request-time value moves.
        tokio::time::sleep(Duration::from_millis(1100)).await;
        let second = get(router, "/v1/models").await;
        let ec = get(router, "/v1/effective-config").await.body;
        check_created(&[b, &second.body], &ec).unwrap_or_else(|e| panic!("{label}: {e}"));
    }
}

/// `/health` on a loaded server: 200 `ok`, `model_loaded`, a version and a known
/// `compute_mode`. Its clock is checked against `/v1/effective-config` below.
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
        tokio::time::sleep(CLOCK_STEP).await;
        let ec = get(router, "/v1/effective-config").await.body;
        tokio::time::sleep(CLOCK_STEP).await;
        let later = get(router, "/health").await.body;
        check_same_process(&h, &ec).unwrap_or_else(|e| panic!("{label}: {e}"));
        check_one_clock(&h, &ec, &later).unwrap_or_else(|e| panic!("{label}: {e}"));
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
        check_build_commit(&ec).unwrap_or_else(|e| panic!("{label}: {e}"));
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
        !leaks_parser_internals(&text),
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
    let p = routers(&AuthGate::deny_all());
    for (label, router) in &p.routers {
        for uri in ["/health", "/v1/models", "/v1/effective-config"] {
            let r = get(router, uri).await;
            assert_error_envelope(label, uri, &r, StatusCode::UNAUTHORIZED);
        }
    }
}

/// `good` with the value at `ptr` replaced, or the key removed when `to` is `None`.
fn broken(good: &Value, ptr: &str, to: Option<Value>) -> Value {
    let mut v = good.clone();
    let (parent, key) = ptr.rsplit_once('/').expect("pointer");
    let obj = v
        .pointer_mut(parent)
        .and_then(Value::as_object_mut)
        .expect("parent object");
    assert!(obj.contains_key(key), "{ptr} names nothing to break");
    match to {
        Some(to) => obj.insert(key.to_string(), to),
        None => obj.remove(key),
    };
    v
}

/// Each check passes a good body and refuses every broken one.
#[test]
fn every_check_rejects_a_broken_input() {
    let health = json!({"compute_mode": "cpu", "version": "1.2.3", "model_loaded": true,
                        "uptime_sec": 1.0});
    let ec = json!({"compute_class": "cpu", "model": {"loaded": true},
                    "server": {"version": "1.2.3", "uptime_sec": 2.0,
                               "started_utc": "2026-01-01T00:00:00.500Z",
                               "build_commit": env!("APR_GIT_SHA")}});
    let later = broken(&health, "/uptime_sec", Some(json!(3.0)));
    let started = 1_767_225_600_i64;
    let models = json!({"data": [{"created": started}]});

    check_same_process(&health, &ec).expect("good");
    check_one_clock(&health, &ec, &later).expect("good");
    check_build_commit(&ec).expect("good");
    check_created(&[&models, &models], &ec).expect("good");
    let gpu = broken(&health, "/compute_mode", Some(json!("gpu")));
    for class in ["cuda", "wgpu"] {
        let ec = broken(&ec, "/compute_class", Some(json!(class)));
        check_same_process(&gpu, &ec).expect("good");
    }

    // Device: `gpu` against `unknown` or no key at all, and a plain mismatch.
    for class in [Some(json!("unknown")), Some(json!("cpu")), None] {
        let ec = broken(&ec, "/compute_class", class);
        assert!(check_same_process(&gpu, &ec).is_err(), "{ec}");
    }
    // Version and loaded state: gone from BOTH bodies, `null == null` must not pass.
    let no_version = (
        broken(&health, "/version", None),
        broken(&ec, "/server/version", None),
    );
    let no_loaded = (
        broken(&health, "/model_loaded", None),
        broken(&ec, "/model/loaded", None),
    );
    let other_version = (
        health.clone(),
        broken(&ec, "/server/version", Some(json!("9"))),
    );
    for (h, ec) in [no_version, no_loaded, other_version] {
        assert!(check_same_process(&h, &ec).is_err(), "{h} / {ec}");
    }
    // Clock: constant zero, a second clock behind or ahead, a frozen one.
    let zero = broken(&health, "/uptime_sec", Some(json!(0.0)));
    let zero_ec = broken(&ec, "/server/uptime_sec", Some(json!(0.0)));
    assert!(check_one_clock(&zero, &zero_ec, &zero).is_err());
    for uptime in [0.5, 1.0, 9.0] {
        let ec = broken(&ec, "/server/uptime_sec", Some(json!(uptime)));
        assert!(check_one_clock(&health, &ec, &later).is_err(), "{uptime}");
    }
    // Commit: absent, null, empty, a placeholder.
    for commit in [
        None,
        Some(Value::Null),
        Some(json!("")),
        Some(json!("unknown")),
    ] {
        let ec = broken(&ec, "/server/build_commit", commit);
        assert!(check_build_commit(&ec).is_err(), "{ec}");
    }
    // A placeholder is refused even when the build itself was stamped with it, so the
    // rule does not depend on what `APR_GIT_SHA` happens to be in this build.
    for placeholder in ["unknown", "UNKNOWN", "none", "null", "n/a"] {
        let ec = broken(&ec, "/server/build_commit", Some(json!(placeholder)));
        assert!(
            check_build_commit_against(&ec, placeholder).is_err(),
            "{placeholder}"
        );
    }
    check_build_commit_against(&ec, env!("APR_GIT_SHA")).expect("good");
    // `created`: the request time, on the first or on a later request; an empty list.
    let request_time = json!({"data": [{"created": started + 2}]});
    assert!(check_created(&[&request_time, &request_time], &ec).is_err());
    assert!(check_created(&[&models, &request_time], &ec).is_err());
    assert!(check_created(&[&json!({"data": []})], &ec).is_err());

    // Parser internals, as axum and serde_json word them.
    for text in [
        "Failed to parse the request body as JSON: key must be a string",
        "Failed to deserialize the JSON body into the target type: missing field",
        "n must be 1 at line 1 column 84",
        "expected value, line 12 column 3",
        "expected value at line 3, column 5",
    ] {
        assert!(leaks_parser_internals(text), "{text}");
    }
    for text in [
        "Invalid request body. Expected a JSON object matching this endpoint's schema.",
        "Add a column to the table",
        "the first line of the column 2 header",
        "line 4 is too long",
    ] {
        assert!(!leaks_parser_internals(text), "{text}");
    }
}
