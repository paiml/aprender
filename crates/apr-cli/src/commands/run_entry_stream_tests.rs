use super::{build_final_json, write_stream_output};
use crate::commands::qwen4_bench_metrics::{
    set_last_qwen4_metrics, set_qwen4_streamed_live, Qwen4BenchMetrics,
};
use crate::commands::run::RunResult;

#[test]
fn build_final_json_includes_qwen4_pp_tg_and_write_stream_suppresses_live_replay() {
    let res = RunResult {
        text: "hello world".to_string(),
        duration_secs: 0.5,
        cached: false,
        tokens_generated: Some(2),
        tok_per_sec: Some(4.0),
        used_gpu: Some(false),
        gpu_attempted: Some(false),
        generated_tokens: Some(vec![1, 2]),
        token_texts: None,
        usage: Default::default(),
        logprobs: None,
        constraint_refusal: None,
    };

    let m = Qwen4BenchMetrics::from_phases(64, 100.0, 32, 500.0).expect("valid metrics");
    set_last_qwen4_metrics(Some(m));
    let j = build_final_json(&res, "q4.gguf", 32, false);
    assert_eq!(j["pp_tok_s"], 640.0);
    assert_eq!(j["tg_tok_s"], 64.0);
    assert_eq!(j["prefill_ms"], 100.0);
    assert_eq!(j["decode_ms"], 500.0);

    // Live-streamed flag suppresses post-hoc token replay in write_stream_output
    set_qwen4_streamed_live(true);
    let mut s_live = Vec::new();
    write_stream_output(&mut s_live, &res, "q4.gguf", 32, false).expect("live stream final");
    let live_evts: Vec<serde_json::Value> = String::from_utf8(s_live)
        .expect("utf8")
        .lines()
        .map(|l| serde_json::from_str(l).expect("ndjson"))
        .collect();
    assert_eq!(
        live_evts.len(),
        1,
        "must not duplicate live-streamed tokens: {live_evts:?}"
    );
    assert_eq!(live_evts[0]["event"], "final");

    // Non-live-streamed path still emits token events + final
    set_qwen4_streamed_live(false);
    let mut s_replay = Vec::new();
    write_stream_output(&mut s_replay, &res, "q4.gguf", 32, false).expect("replay stream");
    let replay_evts: Vec<serde_json::Value> = String::from_utf8(s_replay)
        .expect("utf8")
        .lines()
        .map(|l| serde_json::from_str(l).expect("ndjson"))
        .collect();
    assert_eq!(
        replay_evts.len(),
        3,
        "expected 2 token + 1 final: {replay_evts:?}"
    );
    assert_eq!(replay_evts[0]["event"], "token");
    assert_eq!(replay_evts[1]["event"], "token");
    assert_eq!(replay_evts[2]["event"], "final");
}
