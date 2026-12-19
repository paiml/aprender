use super::{print_run_output_to, write_run_banners, write_run_text_result};
use crate::commands::run::RunResult;

#[test]
fn run_banners_and_completion_go_to_stderr_while_stdout_is_pure_tokens() {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();

    write_run_banners(&mut stderr, "model.gguf", false).expect("online banner");
    write_run_text_result(&mut stdout, &mut stderr, "fn fib() {}", 1.25, true)
        .expect("text result");

    let out_str = String::from_utf8(stdout).expect("utf8 stdout");
    let err_str = String::from_utf8(stderr).expect("utf8 stderr");

    assert_eq!(out_str, "fn fib() {}\n");
    assert!(!out_str.contains("APR Run"));
    assert!(!out_str.contains("Source:"));
    assert!(!out_str.contains("Output:"));
    assert!(!out_str.contains("Completed in"));

    assert!(
        !err_str.contains("fn fib() {}"),
        "result text must not leak to stderr: {err_str}"
    );
    assert!(err_str.contains("=== APR Run ==="), "{err_str}");
    assert!(err_str.contains("Source: model.gguf"), "{err_str}");
    assert!(err_str.contains("Completed in 1.25s"), "{err_str}");
    assert!(err_str.contains("(cached)"), "{err_str}");

    let mut off_err = Vec::new();
    write_run_banners(&mut off_err, "local.gguf", true).expect("offline banner");
    let off_str = String::from_utf8(off_err).expect("utf8 offline stderr");
    assert!(
        off_str.contains("=== APR Run (OFFLINE MODE) ==="),
        "{off_str}"
    );
    assert!(off_str.contains("Network access disabled"), "{off_str}");
    assert!(off_str.contains("Source: local.gguf"), "{off_str}");

    // Exercise real print_run_output_to call site with distinct stdout/stderr writers
    let mut p_out = Vec::new();
    let mut p_err = Vec::new();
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
    print_run_output_to(
        &res,
        "model.gguf",
        "text",
        16,
        false,
        false,
        false,
        &mut p_out,
        &mut p_err,
    )
    .expect("print_run_output_to text");
    let p_out_s = String::from_utf8(p_out).expect("utf8");
    let p_err_s = String::from_utf8(p_err).expect("utf8");
    assert_eq!(p_out_s, "hello world\n");
    assert!(!p_err_s.contains("hello world"), "{p_err_s}");
    assert!(p_err_s.contains("Completed in 0.50s"), "{p_err_s}");
    assert!(p_err_s.contains("(downloaded)"), "{p_err_s}");
}
