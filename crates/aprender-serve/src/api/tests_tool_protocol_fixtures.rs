//! AG-01 (#8991): Strict schema parsing for all 4 tool-call protocol fixtures
//! (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat`).

use serde_json::Value;
use std::collections::BTreeSet;
use std::path::PathBuf;

fn check_exact_keys(val: &Value, expected: &[&str], ctx: &str) -> Result<(), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{ctx}: expected JSON object"))?;
    let actual: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    let want: BTreeSet<&str> = expected.iter().copied().collect();
    if actual != want {
        return Err(format!(
            "{ctx}: key mismatch actual={actual:?} expected={want:?}"
        ));
    }
    Ok(())
}

fn check_endpoint(ep: &Value, name: &str, route: &str, req_k: &[&str], resp_k: &[&str]) {
    check_exact_keys(
        ep,
        &[
            "route",
            "source_url",
            "verified_date",
            "request",
            "response",
            "stream_events",
        ],
        name,
    )
    .expect("endpoint envelope keys");
    assert_eq!(ep["route"].as_str(), Some(route));
    assert!(ep["source_url"]
        .as_str()
        .is_some_and(|u| u.starts_with("https://")));
    assert_eq!(ep["verified_date"].as_str().map(str::len), Some(10));
    assert!(ep["stream_events"]
        .as_array()
        .is_some_and(|a| !a.is_empty()));
    check_exact_keys(&ep["request"], req_k, &format!("{name}.request")).expect("request keys");
    check_exact_keys(&ep["response"], resp_k, &format!("{name}.response")).expect("response keys");
}

#[test]
fn ag01_all_four_tool_fixtures_parse_strictly_without_unknown_fields() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tools/protocol_roundtrip.json");
    let raw = std::fs::read_to_string(&path).expect("read protocol_roundtrip.json");
    let root: Value = serde_json::from_str(&raw).expect("valid JSON");
    check_exact_keys(&root, &["schema_version", "endpoints"], "root").expect("root keys");
    assert_eq!(root["schema_version"].as_str(), Some("1"));
    let eps = &root["endpoints"];
    check_exact_keys(
        eps,
        &[
            "openai_chat",
            "openai_responses",
            "anthropic_messages",
            "ollama_chat",
        ],
        "endpoints",
    )
    .expect("all 4 endpoints");

    check_endpoint(
        &eps["openai_chat"],
        "openai_chat",
        "/v1/chat/completions",
        &["model", "messages", "tools", "tool_choice", "stream"],
        &["id", "choices"],
    );
    check_endpoint(
        &eps["openai_responses"],
        "openai_responses",
        "/v1/responses",
        &["model", "input", "tools", "tool_choice", "stream"],
        &["id", "status", "output"],
    );
    check_endpoint(
        &eps["anthropic_messages"],
        "anthropic_messages",
        "/v1/messages",
        &[
            "model",
            "max_tokens",
            "messages",
            "tools",
            "tool_choice",
            "stream",
        ],
        &["id", "stop_reason", "content"],
    );
    check_endpoint(
        &eps["ollama_chat"],
        "ollama_chat",
        "/api/chat",
        &["model", "messages", "tools", "stream"],
        &["model", "done", "message"],
    );
    assert_eq!(
        eps["openai_chat"]["response"]["choices"][0]["message"]["tool_calls"][0]["function"]
            ["name"],
        "get_weather"
    );
    assert_eq!(
        eps["openai_responses"]["response"]["output"][0]["name"],
        "get_weather"
    );
    assert_eq!(
        eps["anthropic_messages"]["response"]["content"][0]["name"],
        "get_weather"
    );
    assert_eq!(
        eps["ollama_chat"]["response"]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
}

#[test]
fn ag01_unknown_and_missing_fields_are_refused() {
    let extra: Value =
        serde_json::from_str(r#"{"model":"q","messages":[],"tools":[],"stream":false,"rogue":1}"#)
            .unwrap();
    assert!(check_exact_keys(&extra, &["model", "messages", "tools", "stream"], "extra").is_err());
    let missing: Value = serde_json::from_str(r#"{"model":"q","messages":[],"tools":[]}"#).unwrap();
    assert!(check_exact_keys(
        &missing,
        &["model", "messages", "tools", "stream"],
        "missing"
    )
    .is_err());
}
