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

fn assert_lp(reply: &serde_json::Value, total: usize, top_n: usize) {
    let lp = &reply["choices"][0]["logprobs"];
    let (toks, lps, tops, offs) = (lp["tokens"].as_array().expect("tok"), lp["token_logprobs"].as_array().expect("lp"), lp["top_logprobs"].as_array().expect("top"), lp["text_offset"].as_array().expect("off"));
    assert!(toks.len() == total && lps.len() == total && tops.len() == total && offs.len() == total && lps[0].is_null() && tops[0].is_null() && offs[0] == 0);
    let mut off = toks[0].as_str().expect("t0").len() as u64;
    for i in 1..total {
        let top = tops[i].as_object().expect("top");
        assert!(lps[i].as_f64().is_some_and(|v| v <= 0.0 && v.is_finite()) && top.len() == top_n && top.values().all(|x| x.as_f64().is_some_and(|f| f <= 0.0 && f.is_finite())) && offs[i].as_u64() == Some(off));
        off += toks[i].as_str().expect("tok").len() as u64;
    }
}
struct FakeStep(bool);
impl crate::api::apr_q4k_forward::Q4kStep for FakeStep {
    fn reset(&mut self) {}
    fn step(&mut self, token: u32, _: usize) -> crate::error::Result<Vec<f32>> { if self.0 { return Ok(vec![f32::NAN; 8]); } let mut v = vec![0.0_f32; 8]; v[((token as usize) + 1) % 8] = 2.0; Ok(v) }
}
#[tokio::test]
async fn apr_cpu_logprobs_parity_and_over_context_400() {
    let st = super::apr_model_routes_2609::apr_transformer_state();
    let ((sa, ta), (sb, tb)) = (post(st.clone(), "/v1/completions", r#"{"model":"default","prompt":"t1t2","max_tokens":3,"temperature":0.7}"#).await, post(st.clone(), "/v1/completions", r#"{"model":"default","prompt":"t1t2","echo":true,"logprobs":1,"max_tokens":3,"temperature":0.7}"#).await);
    let (ra, rb): (serde_json::Value, serde_json::Value) = (serde_json::from_str(&ta).expect("json"), serde_json::from_str(&tb).expect("json"));
    assert_eq!((sa, sb, &rb["choices"][0]["text"], &rb["usage"]["completion_tokens"]), (StatusCode::OK, StatusCode::OK, &serde_json::json!(format!("t1t2{}", ra["choices"][0]["text"].as_str().expect("t"))), &ra["usage"]["completion_tokens"]));
    assert_lp(&rb, 2 + rb["usage"]["completion_tokens"].as_u64().expect("c") as usize, 1);
    let (p512, p513) = ("t1".repeat(512), "t1".repeat(513));
    for (body, want) in [(format!(r#"{{"model":"default","prompt":"{p512}","echo":true,"logprobs":1,"max_tokens":0}}"#), StatusCode::OK), (format!(r#"{{"model":"default","prompt":"{p512}","logprobs":1,"max_tokens":1}}"#), StatusCode::BAD_REQUEST), (format!(r#"{{"model":"default","prompt":"{p513}","echo":true,"logprobs":1,"max_tokens":0}}"#), StatusCode::BAD_REQUEST), (r#"{"model":"default","prompt":"t1","logprobs":99}"#.into(), StatusCode::BAD_REQUEST)] { assert_eq!(post(st.clone(), "/v1/completions", &body).await.0, want); }
    let (st0, p2048) = (super::apr_model_routes_2609::apr_transformer_state_ctx(0), "t1".repeat(2048));
    assert_eq!(post(st0, "/v1/completions", &format!(r#"{{"model":"default","prompt":"{p2048}","max_tokens":1}}"#)).await.0, StatusCode::OK);
}
#[test]
fn non_finite_logits_fail_closed_and_echo_context_allows_limit() {
    use crate::api::realize_handlers::{apply_stop_sequences, completion_context_refusal, completion_logprobs_json, score_session_completion_entries};
    use crate::gguf::logprobs::{StepLogprobs, TopLogprob};
    let tok = crate::tokenizer::BPETokenizer::new((0..8).map(|i| format!("t{i}")).collect(), vec![], "t0").expect("tok");
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] { assert!(completion_logprobs_json(&tok, &[(0, None), (1, Some(StepLogprobs { step: 0, chosen: 1, chosen_logprob: bad, top: vec![TopLogprob { token_id: 1, logit: 0.0, logprob: -0.1 }], logsumexp_full: 0.0 }))]).is_err() && completion_logprobs_json(&tok, &[(0, None), (1, Some(StepLogprobs { step: 0, chosen: 1, chosen_logprob: -0.1, top: vec![TopLogprob { token_id: 1, logit: 0.0, logprob: bad }], logsumexp_full: 0.0 }))]).is_err()); }
    assert!(completion_context_refusal(4, 0, 4).is_none() && completion_context_refusal(5, 0, 4).is_some() && completion_context_refusal(4, 1, 4).is_some() && apply_stop_sequences("a".into(), None, 4096, 5000usize.min(4096)).1 == crate::api::FinishReason::Length);
    let mut s = crate::api::apr_q4k_forward::AprQ4kSession::new(crate::api::apr_q4k_forward::AprQ4kForward::new(FakeStep(true), true, Some(64)));
    assert!(score_session_completion_entries(&mut s, &[1, 2], &crate::api::apr_q4k_scheduler::q4k_generate_config(0, 0.0, 1, &[], &crate::generate::CancelToken::never()), 1, true).is_err());
}
#[cfg(feature = "cuda")]
#[tokio::test]
async fn apr_q4k_http_logprobs_over_context_400_and_nan_500() {
    use crate::api::apr_q4k_forward::{AprQ4kForward, AprQ4kSession};
    use crate::api::apr_q4k_scheduler::{q4k_generate_config, AprQ4kRequest, AprQ4kResponse};
    let (tx, mut rx) = tokio::sync::mpsc::channel::<AprQ4kRequest>(8);
    tokio::spawn(async move { while let Some(req) = rx.recv().await {
        let (mut session, cfg, (n, echo)) = (AprQ4kSession::new(AprQ4kForward::new(FakeStep(req.prompt_ids.contains(&7)), true, Some(4))), q4k_generate_config(req.max_tokens, req.temperature, req.seed, &req.eos_ids, &req.cancel), req.logprobs.expect("lp"));
        let _ = req.response_tx.send(crate::api::realize_handlers::score_session_completion_entries(&mut session, &req.prompt_ids, &cfg, n, echo).map(|(ids, e)| AprQ4kResponse { output_tokens: ids.clone(), tokens_generated: ids.len(), generation_time_ms: 1.0, tokens_per_second: 1.0, logprob_entries: Some(e) }).map_err(|e| format!("Q4K logprobs failed: {e}")));
    }});
    let st = AppState::with_apr_q4k_and_vocab_eos(tx, std::iter::once("<unk>".into()).chain((1..8).map(|i| format!("t{i}"))).collect(), None).expect("state");
    let (ok_s, ok_b) = post(st.clone(), "/v1/completions", r#"{"model":"default","prompt":"t1t2t3","echo":true,"logprobs":2,"max_tokens":1,"temperature":0.0}"#).await;
    assert_eq!(ok_s, StatusCode::OK, "{ok_b}"); assert_lp(&serde_json::from_str(&ok_b).expect("json"), 4, 2);
    for (body, want) in [(r#"{"model":"default","prompt":"t1t2t3t4","logprobs":1,"max_tokens":1}"#, StatusCode::BAD_REQUEST), (r#"{"model":"default","prompt":"t1t2t3t4t5","echo":true,"logprobs":1,"max_tokens":0}"#, StatusCode::BAD_REQUEST), (r#"{"model":"default","prompt":"t7t1","echo":true,"logprobs":1,"max_tokens":0}"#, StatusCode::INTERNAL_SERVER_ERROR)] { assert_eq!(post(st.clone(), "/v1/completions", body).await.0, want); }
}
