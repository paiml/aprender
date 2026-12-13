//! #8542 Item 7: `/v1/completions` prompt log-probabilities (`echo: true` + `logprobs` + `max_tokens: 0`).
use axum::http::StatusCode;

use super::native_routes_2376::post;
use crate::api::AppState;

#[cfg(feature = "gpu")]
#[tokio::test]
async fn echo_logprobs_max_tokens_zero_returns_prompt_logprobs() {
    let (status, text) = post(super::native_routes_2376::quantized_state(), "/v1/completions", r#"{"model":"default","prompt":"abc","echo":true,"logprobs":2,"max_tokens":0}"#).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let reply: serde_json::Value = serde_json::from_str(&text).expect("valid json");
    let n = reply["usage"]["prompt_tokens"].as_u64().expect("prompt_tokens") as usize;
    assert!(n >= 2 && reply["usage"]["completion_tokens"] == 0 && reply["choices"][0]["text"] == "abc");
    let lp = &reply["choices"][0]["logprobs"];
    let (lps, tops, offs) = (lp["token_logprobs"].as_array().expect("token_logprobs"), lp["top_logprobs"].as_array().expect("top_logprobs"), lp["text_offset"].as_array().expect("text_offset"));
    assert_eq!((lp["tokens"].as_array().expect("tokens").len(), lps.len(), tops.len(), offs.len()), (n, n, n, n));
    assert!(lps[0].is_null() && tops[0].is_null() && offs[0] == 0);
    for i in 1..n {
        let top = tops[i].as_object().expect("top map");
        assert!(lps[i].as_f64().is_some_and(|v| v <= 0.0 && v.is_finite()) && top.len() == 2 && top.values().all(|x| x.as_f64().is_some_and(|f| f <= 0.0)) && offs[i].as_u64() > offs[i - 1].as_u64());
    }
}

#[tokio::test]
async fn invalid_and_unsupported_logprobs_return_400_naming_field() {
    let state = AppState::demo().expect("demo");
    for body in [
        r#"{"model":"default","prompt":"token5 token6","echo":true,"logprobs":-1,"max_tokens":0}"#,
        r#"{"model":"default","prompt":"token5 token6","echo":true,"logprobs":6,"max_tokens":0}"#,
        r#"{"model":"default","prompt":"token5 token6","echo":true,"logprobs":1,"max_tokens":0,"stream":true}"#,
        r#"{"model":"default","prompt":"token5 token6","echo":true,"logprobs":1,"max_tokens":0}"#,
    ] {
        let (status, text) = post(state.clone(), "/v1/completions", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {text}");
        assert!(text.contains("logprobs"), "{body}: {text}");
    }
}

fn assert_prompt_logprobs_shape(reply: &serde_json::Value, total: usize, top_n: usize) {
    let lp = &reply["choices"][0]["logprobs"];
    let (toks, lps, tops, offs) = (
        lp["tokens"].as_array().expect("tokens"),
        lp["token_logprobs"].as_array().expect("token_logprobs"),
        lp["top_logprobs"].as_array().expect("top_logprobs"),
        lp["text_offset"].as_array().expect("text_offset"),
    );
    assert_eq!((toks.len(), lps.len(), tops.len(), offs.len()), (total, total, total, total));
    assert!(lps[0].is_null() && tops[0].is_null() && offs[0] == 0);
    let mut off = toks[0].as_str().expect("tok0").len() as u64;
    for i in 1..total {
        let top = tops[i].as_object().expect("top map");
        assert!(lps[i].as_f64().is_some_and(|v| v <= 0.0 && v.is_finite()), "pos {i}");
        assert_eq!(top.len(), top_n, "pos {i}");
        assert!(top.values().all(|x| x.as_f64().is_some_and(|f| f <= 0.0 && f.is_finite())));
        assert_eq!(offs[i].as_u64(), Some(off), "pos {i}");
        off += toks[i].as_str().expect("tok").len() as u64;
    }
}

#[tokio::test]
async fn apr_transformer_echo_logprobs_returns_prompt_and_gen_positions() {
    let state = super::apr_model_routes_2609::apr_transformer_state();
    let (st0, t0) = post(state.clone(), "/v1/completions", r#"{"model":"default","prompt":"t1t2t3","echo":true,"logprobs":2,"max_tokens":0}"#).await;
    assert_eq!(st0, StatusCode::OK, "{t0}");
    let r0: serde_json::Value = serde_json::from_str(&t0).expect("valid json");
    assert_eq!((r0["usage"]["prompt_tokens"].as_u64(), r0["usage"]["completion_tokens"].as_u64(), r0["choices"][0]["text"].as_str()), (Some(3), Some(0), Some("t1t2t3")));
    assert_prompt_logprobs_shape(&r0, 3, 2);

    let (st1, t1) = post(state, "/v1/completions", r#"{"model":"default","prompt":"t1t2","echo":true,"logprobs":1,"max_tokens":2,"temperature":0.0}"#).await;
    assert_eq!(st1, StatusCode::OK, "{t1}");
    let r1: serde_json::Value = serde_json::from_str(&t1).expect("valid json");
    assert_eq!((r1["usage"]["prompt_tokens"].as_u64(), r1["usage"]["completion_tokens"].as_u64()), (Some(2), Some(2)));
    assert!(r1["choices"][0]["text"].as_str().expect("text").starts_with("t1t2"));
    assert_prompt_logprobs_shape(&r1, 4, 1);
}

#[test]
fn apr_q4k_session_prompt_logprobs_returns_null_pos0_and_offsets() {
    use crate::api::apr_q4k_forward::{AprQ4kForward, AprQ4kSession, Q4kStep};
    use crate::api::apr_q4k_scheduler::q4k_generate_config;
    use crate::api::realize_handlers::{completion_logprobs_json, score_session_completion_entries};
    struct FakeStep;
    impl Q4kStep for FakeStep {
        fn reset(&mut self) {}
        fn step(&mut self, token: u32, _pos: usize) -> crate::error::Result<Vec<f32>> {
            let mut logits = vec![0.0_f32; 8];
            logits[((token as usize) + 1) % 8] = 2.0;
            Ok(logits)
        }
    }
    let tok = crate::tokenizer::BPETokenizer::new((0..8).map(|i| format!("t{i}")).collect(), vec![], "t0").expect("tok");
    let mut session = AprQ4kSession::new(AprQ4kForward::new(FakeStep, true, Some(64)));
    let cfg = q4k_generate_config(0, 0.0, 1, &[], &crate::generate::CancelToken::never());
    let (gen_ids, entries) = score_session_completion_entries(&mut session, &[1, 2, 3], &cfg, 2, true).expect("score");
    assert!(gen_ids.is_empty());
    let lp = completion_logprobs_json(&tok, &entries);
    assert_eq!(lp["text_offset"], serde_json::json!([0, 2, 4]));
    assert!(lp["token_logprobs"][0].is_null() && lp["top_logprobs"][0].is_null());
    assert!(lp["token_logprobs"][1].as_f64().is_some_and(|v| v <= 0.0 && v.is_finite()));
    assert!(lp["token_logprobs"][2].as_f64().is_some_and(|v| v <= 0.0 && v.is_finite()));
    assert_eq!(lp["top_logprobs"][1].as_object().expect("top1").len(), 2);
}
