use super::Qwen4EvalMetrics;
use crate::commands::eval::{build_eval_json, Dataset, EvalConfig, EvalResult};
use std::path::Path;

#[test]
fn from_eval_computes_exact_throughput_and_validates_fields() {
    let m = Qwen4EvalMetrics::from_eval(512, 1.85, 6.36, 2000.0).expect("valid");
    assert_eq!(m.tokens_evaluated, 512);
    assert!((m.cross_entropy - 1.85).abs() < 1e-12);
    assert!((m.perplexity - 6.36).abs() < 1e-12);
    assert!((m.elapsed_ms - 2000.0).abs() < 1e-12);
    assert!((m.tok_s - 256.0).abs() < 1e-9);
}

#[test]
fn from_eval_handles_zero_tokens_and_zero_elapsed_ms() {
    let z_ms = Qwen4EvalMetrics::from_eval(512, 1.5, 4.48, 0.0).expect("zero ms");
    assert_eq!(z_ms.tok_s, 0.0);

    let z_tok = Qwen4EvalMetrics::from_eval(0, 1.5, 4.48, 500.0).expect("zero tok");
    assert_eq!(z_tok.tok_s, 0.0);
}

#[test]
fn from_eval_rejects_nan_inf_and_invalid_bounds() {
    assert!(Qwen4EvalMetrics::from_eval(10, f64::NAN, 2.0, 100.0).is_err());
    assert!(Qwen4EvalMetrics::from_eval(10, f64::INFINITY, 2.0, 100.0).is_err());
    assert!(Qwen4EvalMetrics::from_eval(10, 1.0, 0.0, 100.0).is_err());
    assert!(Qwen4EvalMetrics::from_eval(10, 1.0, -1.0, 100.0).is_err());
    assert!(Qwen4EvalMetrics::from_eval(10, 1.0, f64::NAN, 100.0).is_err());
    assert!(Qwen4EvalMetrics::from_eval(10, 1.0, f64::INFINITY, 100.0).is_err());
    assert!(Qwen4EvalMetrics::from_eval(10, 1.0, 2.0, -0.1).is_err());
    assert!(Qwen4EvalMetrics::from_eval(10, 1.0, 2.0, f64::NAN).is_err());
    assert!(Qwen4EvalMetrics::from_eval(10, 1.0, 2.0, f64::INFINITY).is_err());
}

#[test]
fn insert_into_json_and_build_eval_json_emit_llama_perplexity_fields() {
    let m = Qwen4EvalMetrics::from_eval(256, 2.0, 7.389, 1000.0).expect("m");
    let mut obj = serde_json::Map::new();
    m.insert_into_json(&mut obj);
    assert_eq!(obj["elapsed_ms"], 1000.0);
    assert_eq!(obj["tok_s"], 256.0);

    let cfg = EvalConfig {
        dataset: Dataset::WikiText2,
        text: None,
        max_tokens: 512,
        threshold: 20.0,
    };
    let res = EvalResult {
        perplexity: 6.5,
        cross_entropy: 1.8718,
        tokens_evaluated: 512,
        eval_time_secs: 4.0,
        passed: true,
        threshold: 20.0,
    };
    let json = build_eval_json(Path::new("qwen4.gguf"), &cfg, &res, "cuda");
    assert_eq!(json["tokens_evaluated"], 512);
    assert_eq!(json["elapsed_ms"], 4000.0);
    assert_eq!(json["tok_s"], 128.0);
    assert_eq!(json["passed"], true);
}
