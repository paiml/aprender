//! #6570: a Qwen3.5 chat reply counts the stop token that ended it, as
//! llama.cpp does: it is in `usage.completion_tokens` and in the logprobs,
//! never in the text, and the reply it ends is `stop` even when it spent the
//! budget. Streamed and unstreamed replies agree.

use super::*;

/// The greedy reply's ids to `QUESTION` from a fresh session, with the stop
/// token that ended them, or `None` when the model file is absent. Read off
/// the session itself, so it does not depend on what the handlers count.
fn reference_ids() -> Option<(Vec<u32>, Arc<MappedGGUFModel>)> {
    let (_, mapped) = state_or_skip(true)?;
    let mut session = Qwen35Session::load(&mapped, true).expect("load the hybrid");
    let request: ChatCompletionRequest =
        serde_json::from_value(chat_body(false, 64)).expect("request");
    let (_, prompt) =
        qwen35_prompt(&mapped.model, &request, mapped.model.architecture()).expect("prompt");
    let config = QuantizedGenerateConfig {
        max_tokens: 64,
        temperature: 0.0,
        top_k: 1,
        stop_tokens: mapped.model.eos_token_id().into_iter().collect(),
        ..Default::default()
    };
    let turn = session
        .generate(&prompt, &config, &mut |_| true)
        .expect("generate");
    let ids = turn.tokens[prompt.len()..].to_vec();
    assert!(
        ids.len() >= 2 && ids.last().copied() == mapped.model.eos_token_id(),
        "control: the reply must be text ended by the stop token, not cut: {ids:?}"
    );
    Some((ids, mapped))
}

/// `(text, completion_tokens, finish_reason)` of a reply or a stream.
fn answer(chunks: &[serde_json::Value]) -> (String, u64, String) {
    let choice = |c: &serde_json::Value| c["choices"][0].clone();
    let text = chunks
        .iter()
        .filter_map(|c| {
            let choice = choice(c);
            let part = choice["message"]["content"].as_str();
            part.or(choice["delta"]["content"].as_str())
                .map(str::to_string)
        })
        .collect();
    let finish = chunks
        .iter()
        .find_map(|c| choice(c)["finish_reason"].as_str().map(str::to_string))
        .expect("finish_reason");
    (text, completion_tokens_4971(chunks), finish)
}

/// The reply at a budget that leaves room, at exactly the reply's length (the
/// stop token is the last token of the budget), and one short of it (cut).
#[tokio::test(flavor = "multi_thread")]
async fn the_stop_token_is_counted_never_text_and_ends_stop_6570() {
    let Some((ids, mapped)) = reference_ids() else {
        return;
    };
    let n = ids.len();
    let text = clean_chat_output(&mapped.model.decode(&ids[..n - 1]));
    for (budget, count, finish) in [(64, n, "stop"), (n, n, "stop"), (n - 1, n - 1, "length")] {
        for stream in [false, true] {
            let chunks = chat_json_4971(true, chat_body(stream, budget))
                .await
                .expect("the model is present");
            let (got, tokens, ended) = answer(&chunks);
            let at = format!("budget {budget}, stream {stream}: {chunks:?}");
            assert_eq!(got.trim(), text.trim(), "{at}");
            assert_eq!(tokens, count as u64, "{at}");
            assert_eq!(ended, finish, "{at}");
        }
    }
}

/// With logprobs the stop token has its entry, the reply's last.
#[tokio::test(flavor = "multi_thread")]
async fn the_stop_token_has_its_logprobs_entry_6570() {
    let Some((ids, _)) = reference_ids() else {
        return;
    };
    for stream in [false, true] {
        let mut body = logprobs_body_4971(stream);
        body["max_tokens"] = 64.into();
        let chunks = chat_json_4971(true, body).await.expect("the model");
        let entries = entries_4971(&chunks);
        assert_eq!(entries.len(), ids.len(), "stream {stream}: {chunks:?}");
        let last = entries.last().expect("an entry");
        assert_eq!(last["token"], "<|im_end|>", "stream {stream}: {last}");
    }
}

/// `timings.predicted_n` is the count `usage` reports, and the speed is that
/// count over the measured decode time.
#[tokio::test(flavor = "multi_thread")]
async fn the_timings_count_what_usage_counts_6570() {
    for stream in [false, true] {
        let Some(chunks) = chat_json_4971(true, chat_body(stream, 64)).await else {
            return;
        };
        let timings = chunks
            .iter()
            .find_map(|c| c["timings"].as_object())
            .expect("timings");
        let n = completion_tokens_4971(&chunks);
        assert_eq!(timings["predicted_n"].as_u64(), Some(n), "{chunks:?}");
        let per_s = timings["predicted_per_second"].as_f64().expect("speed");
        let ms = timings["predicted_ms"].as_f64().expect("decode time");
        let ratio = per_s / (n as f64 / (ms / 1000.0));
        assert!((ratio - 1.0).abs() < 0.01, "stream {stream}: {timings:?}");
    }
}

/// `QUESTION` rendered by the chat template: the prompt a raw route is given
/// so that its reply is the chat reply, ended by the stop token.
fn raw_prompt(mapped: &MappedGGUFModel) -> String {
    let messages = [ChatMessage {
        role: "user".to_string(),
        content: QUESTION.to_string(),
        ..Default::default()
    }];
    let model = &mapped.model;
    crate::api::format_chat_messages_official(Some(model), &messages, model.architecture())
}

/// The JSON a route answers: its body, or the `data:` events of its stream.
async fn json_of(app: axum::Router, uri: &str, body: serde_json::Value) -> Vec<serde_json::Value> {
    let (status, body) = post(app, uri, body).await;
    assert_eq!(status, StatusCode::OK, "{uri}: {body}");
    body.lines()
        .filter_map(|l| serde_json::from_str(l.strip_prefix("data: ").unwrap_or(l)).ok())
        .collect()
}

/// `/v1/completions` counts it too, buffered and streamed.
#[tokio::test(flavor = "multi_thread")]
async fn completions_count_the_stop_token_6570() {
    let Some((ids, mapped)) = reference_ids() else {
        return;
    };
    let (state, _) = state_or_skip(true).expect("the model is present");
    let app = create_router(state);
    let n = ids.len();
    let text = mapped.model.decode(&ids[..n - 1]);
    for (budget, count, finish) in [(64, n, "stop"), (n, n, "stop"), (n - 1, n - 1, "length")] {
        for stream in [false, true] {
            let body = serde_json::json!({"model": "m", "prompt": raw_prompt(&mapped),
                "max_tokens": budget, "temperature": 0.0, "stream": stream});
            let chunks = json_of(app.clone(), "/v1/completions", body).await;
            let at = format!("budget {budget}, stream {stream}: {chunks:?}");
            let got: String = chunks
                .iter()
                .filter_map(|c| c["choices"][0]["text"].as_str())
                .collect();
            let last = chunks.last().expect("a reply");
            assert_eq!(got, text, "{at}");
            assert_eq!(last["usage"]["completion_tokens"], count, "{at}");
            assert_eq!(last["choices"][0]["finish_reason"], finish, "{at}");
        }
    }
}

/// The raw routes return its id and count it, and its text stays empty.
#[tokio::test(flavor = "multi_thread")]
async fn raw_generate_routes_return_the_stop_token_6570() {
    let Some((ids, mapped)) = reference_ids() else {
        return;
    };
    let (state, _) = state_or_skip(true).expect("the model is present");
    let app = create_router(state);
    let n = ids.len();
    let text = mapped.model.decode(&ids[..n - 1]);
    let prompt = raw_prompt(&mapped);
    let body = serde_json::json!({"prompt": prompt, "max_tokens": 64, "temperature": 0.0});
    let one = json_of(app.clone(), "/generate", body.clone()).await[0].clone();
    let many = serde_json::json!({"prompts": [prompt], "max_tokens": 64, "temperature": 0.0});
    let many = json_of(app.clone(), "/batch/generate", many).await[0]["results"][0].clone();
    let all = mapped.model.encode(&prompt).expect("encode");
    let all: Vec<u32> = all.iter().chain(&ids).copied().collect();
    for reply in [one, many] {
        assert_eq!(reply["text"], text, "{reply}");
        assert_eq!(reply["num_generated"], n, "{reply}");
        assert_eq!(reply["token_ids"], serde_json::json!(all), "{reply}");
    }
    let events = json_of(app, "/stream/generate", body).await;
    let streamed: String = events.iter().filter_map(|e| e["text"].as_str()).collect();
    assert_eq!(streamed, text, "{events:?}");
    let [.., stop, done] = events.as_slice() else {
        panic!("a token event and a done event: {events:?}");
    };
    assert_eq!(stop["token_id"], ids[n - 1], "{events:?}");
    assert_eq!(stop["text"], "", "{events:?}");
    assert_eq!(done["num_generated"], n, "{events:?}");
}
