//! #7484 G-01: `POST /v1/messages` Anthropic Messages API tests.

use axum::{
    body::Body,
    http::{header, Request, StatusCode},
};
use serde_json::Value;
use std::collections::BTreeSet;
use tower::util::ServiceExt;

use super::native_routes_2376::{body_string, post};
use crate::api::anthropic_response::{build_message_body, StopReason};
use crate::api::{create_router, AppState};

const MESSAGES_SCHEMA: &str = include_str!("anthropic_messages_response.schema.json");

fn fixture(test: &str) -> Option<Value> {
    let raw = crate::lean_cases::workspace_file_or_skip(
        test,
        "tests/fixtures/schemas/anthropic-messages-keyset.json",
    )?;
    Some(serde_json::from_str(&raw).expect("keyset fixture is JSON"))
}

fn object_keys(v: &Value) -> BTreeSet<String> {
    v.as_object()
        .expect("value is a JSON object")
        .keys()
        .cloned()
        .collect()
}

fn fixture_keys(f: &Value, field: &str) -> BTreeSet<String> {
    f[field]
        .as_array()
        .unwrap_or_else(|| panic!("fixture field {field} is an array"))
        .iter()
        .map(|k| k.as_str().expect("key is a string").to_owned())
        .collect()
}

fn parses_as_yyyy_mm_dd(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return false;
    }
    let part = |r: std::ops::Range<usize>| s.get(r).and_then(|t| t.parse::<u32>().ok());
    matches!(
        (part(0..4), part(5..7), part(8..10)),
        (Some(_), Some(m), Some(d)) if (1..=12).contains(&m) && (1..=31).contains(&d)
    )
}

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

/// The success path through the real router on the default (non-GPU) build.
/// The test above that checks the same body fields is `cfg(feature = "gpu")`,
/// so without this one nothing on a CPU build sends a 200 to `/v1/messages`
/// and reads the body back.
#[tokio::test]
async fn post_v1_messages_success_body_through_router_without_gpu() {
    let state = AppState::demo().expect("demo state");
    let req =
        r#"{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"What is 2+2?"}]}"#;
    let (st, raw) = post(state.clone(), "/v1/messages", req).await;
    assert_eq!(st, StatusCode::OK, "{raw}");
    let p: Value = serde_json::from_str(&raw).expect("json");
    assert_eq!(p["type"], "message", "{raw}");
    assert_eq!(p["role"], "assistant", "{raw}");
    assert_eq!(p["model"], "m", "{raw}");
    assert_eq!(p["content"][0]["type"], "text", "{raw}");
    assert!(p["stop_reason"].is_string(), "{raw}");
    assert!(p["usage"]["input_tokens"].is_u64(), "{raw}");
    assert!(p["usage"]["output_tokens"].is_u64(), "{raw}");

    let sreq = r#"{"model":"m","max_tokens":4,"stream":true,"messages":[{"role":"user","content":"What is 2+2?"}]}"#;
    let (st, raw) = post(state, "/v1/messages", sreq).await;
    assert_eq!(st, StatusCode::OK, "{raw}");
    let evts: Vec<_> = raw
        .lines()
        .filter_map(|l| l.strip_prefix("event: "))
        .collect();
    assert_eq!(evts.first().copied(), Some("message_start"), "{evts:?}");
    assert_eq!(evts.last().copied(), Some("message_stop"), "{evts:?}");
}

#[test]
fn anthropic_body_key_set_matches_vendored_fixture() {
    let Some(f) = fixture("anthropic_body_key_set_matches_vendored_fixture") else {
        return;
    };
    let body = build_message_body("msg_1", "m", "hi", StopReason::EndTurn, 3, 4);
    assert_eq!(object_keys(&body), fixture_keys(&f, "response_keys"));
    assert_eq!(object_keys(&body["usage"]), fixture_keys(&f, "usage_keys"));
    assert_eq!(
        object_keys(&body["content"][0]),
        fixture_keys(&f, "text_block_keys")
    );
}

#[test]
fn fixture_records_source_url_and_date() {
    let Some(f) = fixture("fixture_records_source_url_and_date") else {
        return;
    };
    let url = f["source_url"].as_str().expect("source_url is a string");
    assert!(!url.is_empty());
    assert!(url.starts_with("https://"), "{url}");
    let date = f["fetched_utc"].as_str().expect("fetched_utc is a string");
    assert!(!date.is_empty());
    assert!(parses_as_yyyy_mm_dd(date), "{date}");
}

fn key_set_of_array(v: &Value, field: &str) -> Result<BTreeSet<String>, String> {
    let arr = v
        .get(field)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("schema array `{field}` missing"))?;
    arr.iter()
        .map(|k| {
            k.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("non-string key in `{field}`"))
        })
        .collect()
}

pub(in crate::api) fn validate_schema_provenance(schema: &Value) {
    let url = schema["source_url"]
        .as_str()
        .expect("schema source_url is a string");
    assert!(
        url.starts_with("https://"),
        "schema source_url must be https: {url}"
    );
    let date = schema["retrieved_date"]
        .as_str()
        .expect("schema retrieved_date is a string");
    assert!(
        parses_as_yyyy_mm_dd(date),
        "schema retrieved_date must be YYYY-MM-DD: {date}"
    );
}

pub(in crate::api) fn validate_object_keys(
    obj: &Value,
    spec: &Value,
    path: &str,
) -> Result<(), String> {
    let map = obj
        .as_object()
        .ok_or_else(|| format!("{path}: expected JSON object"))?;
    let got: BTreeSet<String> = map.keys().cloned().collect();
    let required = key_set_of_array(spec, "required_keys")?;
    let allowed = key_set_of_array(spec, "allowed_keys")?;
    for req in &required {
        if !got.contains(req) {
            return Err(format!("{path}: missing required key `{req}`"));
        }
    }
    for key in &got {
        if !allowed.contains(key) {
            return Err(format!("{path}: unexpected key `{key}`"));
        }
    }
    Ok(())
}

fn validate_anthropic_response(body: &Value, schema: &Value) -> Result<(), String> {
    validate_object_keys(body, schema, "response")?;
    let content = body
        .get("content")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| "response.content must be a non-empty array".to_owned())?;
    for (idx, block) in content.iter().enumerate() {
        validate_object_keys(
            block,
            &schema["content_text_block"],
            &format!("content[{idx}]"),
        )?;
    }
    validate_object_keys(&body["usage"], &schema["usage"], "usage")
}

#[tokio::test]
async fn anthropic_messages_body_key_set_matches_vendored_schema() {
    let schema: Value = serde_json::from_str(MESSAGES_SCHEMA).expect("vendored schema is JSON");
    validate_schema_provenance(&schema);

    let state = AppState::demo().expect("demo state");
    let req =
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"What is 2+2?"}]}"#;
    let (status, raw) = post(state, "/v1/messages", req).await;
    assert_eq!(status, StatusCode::OK, "body: {raw}");

    let body: Value = serde_json::from_str(&raw).expect("response is JSON");
    validate_anthropic_response(&body, &schema)
        .expect("POST /v1/messages 200 OK body must match vendored schema");

    assert_eq!(body["type"], "message");
    assert_eq!(body["role"], "assistant");
    assert_eq!(body["model"], "m");
    assert_eq!(body["content"][0]["type"], "text");
    assert!(body["content"][0]["text"].is_string());
    assert!(matches!(
        body["stop_reason"].as_str(),
        Some("end_turn" | "max_tokens" | "stop_sequence")
    ));
    assert!(body["stop_sequence"].is_null() || body["stop_sequence"].is_string());
    assert!(body["usage"]["input_tokens"].is_u64());
    assert!(body["usage"]["output_tokens"].is_u64());

    // Planted-defect negative checks: validator must reject missing or unexpected keys.
    let mut missing_stop_seq = body.clone();
    missing_stop_seq
        .as_object_mut()
        .expect("object")
        .remove("stop_sequence");
    let err = validate_anthropic_response(&missing_stop_seq, &schema)
        .expect_err("missing stop_sequence must fail schema check");
    assert!(err.contains("stop_sequence"), "{err}");

    let mut missing_out_tok = body.clone();
    missing_out_tok["usage"]
        .as_object_mut()
        .expect("usage object")
        .remove("output_tokens");
    let err = validate_anthropic_response(&missing_out_tok, &schema)
        .expect_err("missing usage.output_tokens must fail schema check");
    assert!(err.contains("output_tokens"), "{err}");

    let mut extra_key = body;
    extra_key
        .as_object_mut()
        .expect("object")
        .insert("unexpected_field".to_owned(), Value::Bool(true));
    let err = validate_anthropic_response(&extra_key, &schema)
        .expect_err("unexpected key must fail schema check");
    assert!(err.contains("unexpected_field"), "{err}");
}

#[tokio::test]
async fn post_v1_messages_accepts_temperature_and_seed_and_rejects_invalid() {
    // Issue #9983: greedy sampling control (temperature=0.0, seed) on POST /v1/messages.
    let state = AppState::demo().expect("demo");
    let req = r#"{"model":"m","max_tokens":8,"temperature":0.0,"seed":42,"messages":[{"role":"user","content":"What is 2+2?"}]}"#;
    let (s1, raw1) = post(state.clone(), "/v1/messages", req).await;
    let (s2, raw2) = post(state.clone(), "/v1/messages", req).await;
    assert_eq!(s1, StatusCode::OK, "body: {raw1}");
    assert_eq!(s2, StatusCode::OK, "body: {raw2}");
    let v1: Value = serde_json::from_str(&raw1).expect("json");
    let v2: Value = serde_json::from_str(&raw2).expect("json");
    assert_eq!(v1["content"][0]["text"], v2["content"][0]["text"]);

    for (bad, needle) in [
        (
            r#"{"model":"m","max_tokens":8,"temperature":-1.0,"messages":[{"role":"user","content":"hi"}]}"#,
            "temperature",
        ),
        (
            r#"{"model":"m","max_tokens":8,"seed":-1,"messages":[{"role":"user","content":"hi"}]}"#,
            "seed",
        ),
    ] {
        let (st, raw) = post(state.clone(), "/v1/messages", bad).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{needle}: {raw}");
        assert!(raw.contains(needle), "{needle}: {raw}");
    }
}
