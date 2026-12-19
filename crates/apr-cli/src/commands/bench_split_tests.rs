use super::{build_bench_json, build_bench_json_with_split, BenchResult};
use crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics;
use std::path::Path;
use std::time::Duration;

fn sample_result() -> BenchResult {
    BenchResult {
        total_tokens: 128,
        total_time: Duration::from_millis(2600),
        tokens_per_second: 49.2,
        time_to_first_token: Duration::from_millis(1000),
        iteration_times: vec![Duration::from_millis(2600)],
        mean_time: Duration::from_millis(2600),
        median_time: Duration::from_millis(2600),
        std_dev: Duration::ZERO,
        passed: true,
    }
}

#[test]
fn build_bench_json_with_split_emits_and_omits_llama_bench_fields() {
    let r = sample_result();
    let split = Qwen4BenchMetrics::from_phases(512, 1000.0, 128, 1600.0).expect("valid");
    let with_split = build_bench_json_with_split(Path::new("m.gguf"), &r, &[], true, Some(split));
    assert_eq!(with_split["prefill_tokens"], 512);
    assert_eq!(with_split["prefill_ms"], 1000.0);
    assert_eq!(with_split["prefill_tok_s"], 512.0);
    assert_eq!(with_split["decode_tokens"], 128);
    assert_eq!(with_split["decode_ms"], 1600.0);
    assert_eq!(with_split["decode_tok_s"], 80.0);

    let without_split = build_bench_json(Path::new("m.gguf"), &r, &[], true);
    assert!(without_split.get("prefill_tok_s").is_none());
    assert!(without_split.get("decode_tok_s").is_none());
}
