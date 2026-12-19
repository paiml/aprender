use super::Qwen4EvalMetrics;
use crate::commands::eval::{
    build_eval_json, print_json_results_to, run_with_evaluator, Dataset, EvalConfig, EvalResult,
};
use std::path::Path;

#[test]
fn from_eval_credits_n_minus_1_scored_positions_with_exact_literals() {
    // 3 input tokens -> 2 next-token predictions scored; 1000 ms -> 2.0 tok/s exact.
    let m = Qwen4EvalMetrics::from_eval(3, 1.0, std::f64::consts::E, 1000.0).expect("valid");
    assert_eq!(m.tokens_evaluated, 3);
    assert_eq!(m.tokens_scored, 2);
    assert!((m.cross_entropy - 1.0).abs() < 1e-12);
    assert!((m.perplexity - std::f64::consts::E).abs() < 1e-12);
    assert!((m.elapsed_ms - 1000.0).abs() < 1e-12);
    assert!((m.tok_s - 2.0).abs() < 1e-12);

    // 513 input tokens -> 512 scored in 2000 ms -> 256.0 tok/s exact.
    let m2 = Qwen4EvalMetrics::from_eval(513, 1.85, 6.36, 2000.0).expect("valid");
    assert_eq!(m2.tokens_scored, 512);
    assert!((m2.tok_s - 256.0).abs() < 1e-9);
}

#[test]
fn from_eval_handles_zero_and_single_token_and_zero_elapsed_ms() {
    assert_eq!(
        Qwen4EvalMetrics::from_eval(512, 1.5, 4.48, 0.0)
            .expect("zero ms")
            .tok_s,
        0.0
    );
    assert_eq!(
        Qwen4EvalMetrics::from_eval(0, 1.5, 4.48, 500.0)
            .expect("zero tok")
            .tok_s,
        0.0
    );
    let one = Qwen4EvalMetrics::from_eval(1, 1.5, 4.48, 500.0).expect("single tok");
    assert_eq!(one.tokens_scored, 0);
    assert_eq!(one.tok_s, 0.0);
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
fn print_json_results_to_emits_scored_fields_and_surfaces_errors() {
    let cfg = EvalConfig {
        dataset: Dataset::WikiText2,
        text: None,
        max_tokens: 512,
        threshold: 20.0,
    };
    // ce=0.0, ppl=1.0 kills ce<->ppl swap (swapped ppl=0.0 fails validation).
    let res = EvalResult {
        perplexity: 1.0,
        cross_entropy: 0.0,
        tokens_evaluated: 513,
        eval_time_secs: 4.0,
        passed: true,
        threshold: 20.0,
    };
    let mut buf = Vec::new();
    print_json_results_to(Path::new("qwen4.gguf"), &cfg, &res, "cuda", &mut buf)
        .expect("print json ok");
    let parsed: serde_json::Value =
        serde_json::from_slice(&buf).expect("valid JSON printed to writer");
    assert_eq!(parsed["device"], "cpu");
    assert_eq!(parsed["model"], "qwen4.gguf");
    assert_eq!(parsed["dataset"], "WikiText2");
    assert_eq!(parsed["eval_time_secs"], 4.0);
    assert_eq!(parsed["threshold"], 20.0);
    assert_eq!(parsed["tokens_evaluated"], 513);
    assert_eq!(parsed["tokens_scored"], 512);
    assert_eq!(parsed["elapsed_ms"], 4000.0);
    assert_eq!(parsed["tok_s"], 128.0);
    assert_eq!(parsed["cross_entropy"], 0.0);
    assert_eq!(parsed["perplexity"], 1.0);
    assert_eq!(parsed["passed"], true);

    // Invalid metrics (NaN perplexity) must return ValidationFailed (exit 5).
    let bad = EvalResult {
        perplexity: f32::NAN,
        ..res
    };
    let err = build_eval_json(Path::new("qwen4.gguf"), &cfg, &bad, "cuda").unwrap_err();
    assert!(
        err.to_string().contains("Invalid eval metrics"),
        "expected Invalid eval metrics error, got: {err}"
    );
    assert_eq!(err.exit_code_value(), 5);

    // Failing writer must propagate ValidationFailed (exit 5).
    struct FailOut;
    impl std::io::Write for FailOut {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "pipe"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let werr = print_json_results_to(Path::new("qwen4.gguf"), &cfg, &res, "cuda", &mut FailOut)
        .unwrap_err();
    assert!(
        werr.to_string().contains("Eval output write failed"),
        "{werr}"
    );
    assert_eq!(werr.exit_code_value(), 5);

    // passed=false with distinct threshold=15.0, eval_time_secs=7.5, and non-zero
    // cross_entropy=3.2189 kills hardcoding threshold: 20.0, eval_time_secs: 4.0, and ce: 0.0.
    let fail_res = EvalResult {
        perplexity: 25.0,
        cross_entropy: 3.2189,
        eval_time_secs: 7.5,
        passed: false,
        threshold: 15.0,
        ..res
    };
    let mut fail_buf = Vec::new();
    let perr = print_json_results_to(
        Path::new("qwen4.gguf"),
        &cfg,
        &fail_res,
        "cuda",
        &mut fail_buf,
    )
    .unwrap_err();
    assert!(
        perr.to_string().contains("exceeds threshold"),
        "expected threshold error, got: {perr}"
    );
    assert_eq!(perr.exit_code_value(), 5);
    let fail_json: serde_json::Value =
        serde_json::from_slice(&fail_buf).expect("JSON still emitted on passed=false");
    assert_eq!(fail_json["passed"], false);
    assert_eq!(fail_json["perplexity"], 25.0);
    assert_eq!(fail_json["threshold"], 15.0);
    assert_eq!(fail_json["eval_time_secs"], 7.5);
    assert_eq!(fail_json["elapsed_ms"], 7500.0);
    let ce = fail_json["cross_entropy"].as_f64().expect("ce f64");
    assert!((ce - 3.2189).abs() < 1e-4, "expected ce ~3.2189, got {ce}");

    // `run_with_evaluator` exercises the `if json` dispatch at mod.rs:156 (both true & false).
    let mut run_json_buf = Vec::new();
    run_with_evaluator(
        Path::new("qwen4.gguf"),
        "wikitext-2",
        None,
        Some(512),
        Some(20.0),
        "cuda",
        true,
        |_p, _c, j| {
            assert!(j, "json=true must be forwarded to evaluator");
            Ok(EvalResult { ..res })
        },
        &mut run_json_buf,
    )
    .expect("run_with_evaluator json=true ok");
    let rj: serde_json::Value =
        serde_json::from_slice(&run_json_buf).expect("run_with_evaluator must emit JSON");
    assert_eq!(rj["passed"], true);
    assert_eq!(rj["tokens_scored"], 512);
    assert_eq!(rj["tok_s"], 128.0);

    let mut run_text_buf = Vec::new();
    run_with_evaluator(
        Path::new("qwen4.gguf"),
        "wikitext-2",
        None,
        Some(512),
        Some(20.0),
        "cuda",
        false,
        |_p, _c, j| {
            assert!(!j, "json=false must be forwarded to evaluator");
            Ok(EvalResult { ..res })
        },
        &mut run_text_buf,
    )
    .expect("run_with_evaluator json=false ok");
    assert!(
        run_text_buf.is_empty(),
        "json=false must not write JSON to out"
    );
}
