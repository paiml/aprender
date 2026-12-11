//! #8542 Item 7: `/v1/completions` prompt log-probabilities (`echo: true` + `logprobs` + `max_tokens: 0`).
use axum::http::StatusCode;
use serde_json::Value;

use super::native_routes_2376::{post, quantized_state};
use crate::api::AppState;

const COMPLETIONS: &str = "/v1/completions";

#[cfg(feature = "gpu")]
#[tokio::test]
async fn echo_logprobs_max_tokens_zero_returns_prompt_logprobs() {
    let body = r#"{"model":"default","prompt":"abc","echo":true,"logprobs":2,"max_tokens":0}"#;
    let (status, text) = post(quantized_state(), COMPLETIONS, body).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let reply: Value = serde_json::from_str(&text).expect("valid json");
    let n = reply["usage"]["prompt_tokens"].as_u64().expect("prompt_tokens") as usize;
    assert!(n >= 2 && reply["usage"]["completion_tokens"] == 0 && reply["choices"][0]["text"] == "abc");
    let lp = &reply["choices"][0]["logprobs"];
    let toks = lp["tokens"].as_array().expect("tokens");
    let lps = lp["token_logprobs"].as_array().expect("token_logprobs");
    let tops = lp["top_logprobs"].as_array().expect("top_logprobs");
    let offs = lp["text_offset"].as_array().expect("text_offset");
    assert_eq!((toks.len(), lps.len(), tops.len(), offs.len()), (n, n, n, n));
    assert!(lps[0].is_null() && tops[0].is_null() && offs[0] == 0);
    for i in 1..n {
        assert!(lps[i].as_f64().is_some_and(|v| v <= 0.0 && v.is_finite()));
        let top = tops[i].as_object().expect("top map");
        assert_eq!(top.len(), 2);
        assert!(top.values().all(|x| x.as_f64().is_some_and(|f| f <= 0.0)));
        assert!(offs[i].as_u64() > offs[i - 1].as_u64());
    }
}

#[tokio::test]
async fn invalid_and_unsupported_logprobs_return_400_naming_field() {
    for (state, body) in [
        (quantized_state(), r#"{"model":"default","prompt":"abc","echo":true,"logprobs":-1,"max_tokens":0}"#),
        (quantized_state(), r#"{"model":"default","prompt":"abc","echo":true,"logprobs":6,"max_tokens":0}"#),
        (quantized_state(), r#"{"model":"default","prompt":"abc","echo":true,"logprobs":1,"max_tokens":0,"stream":true}"#),
        (AppState::demo().expect("demo"), r#"{"model":"default","prompt":"token5 token6","echo":true,"logprobs":1,"max_tokens":0}"#),
    ] {
        let (status, text) = post(state, COMPLETIONS, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {text}");
        assert!(text.contains("logprobs"), "{body}: {text}");
    }
}
