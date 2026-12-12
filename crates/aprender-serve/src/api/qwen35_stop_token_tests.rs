//! #6570: a Qwen3.5 chat reply counts the stop token that ended it, as
//! llama.cpp does: it is in `usage.completion_tokens` and in the logprobs,
//! never in the text, and the reply it ends is `stop` even when it spent the
//! budget. Streamed and unstreamed replies agree.

use super::*;

/// Why a model-gated test cannot run here. Such a test is `#[ignore]`d, so the
/// runner counts it as skipped by name. Reaching this message means someone ran
/// it with `--include-ignored` and the file is absent: that is a failure, never
/// a pass (the vacuous `return` this replaced passed with zero assertions).
const MODEL_ABSENT: &str =
    "the Qwen3.5 GGUF is absent: set APR_QWEN35_MODEL to it, or drop --include-ignored";

/// The greedy reply's ids to `QUESTION` from a fresh session, with the stop
/// token that ended them. Read off the session itself, so it does not depend
/// on what the handlers count.
fn reference_ids() -> (Vec<u32>, Arc<MappedGGUFModel>) {
    let (_, mapped) = state_or_skip(true).expect(MODEL_ABSENT);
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
    (ids, mapped)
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
#[ignore = "needs the Qwen3.5 GGUF (APR_QWEN35_MODEL): skipped by name when absent"]
#[tokio::test(flavor = "multi_thread")]
async fn the_stop_token_is_counted_never_text_and_ends_stop_6570() {
    let (ids, mapped) = reference_ids();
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
#[ignore = "needs the Qwen3.5 GGUF (APR_QWEN35_MODEL): skipped by name when absent"]
#[tokio::test(flavor = "multi_thread")]
async fn the_stop_token_has_its_logprobs_entry_6570() {
    let (ids, _) = reference_ids();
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
#[ignore = "needs the Qwen3.5 GGUF (APR_QWEN35_MODEL): skipped by name when absent"]
#[tokio::test(flavor = "multi_thread")]
async fn the_timings_count_what_usage_counts_6570() {
    for stream in [false, true] {
        let chunks = chat_json_4971(true, chat_body(stream, 64))
            .await
            .expect(MODEL_ABSENT);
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
