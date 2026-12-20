use super::{
    emit_run_banners, print_run_output, print_run_output_to, write_run_banners,
    write_run_text_result, write_stream_output,
};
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

    // JSON mode through print_run_output_to: valid JSON on stdout, empty stderr
    let mut j_out = Vec::new();
    let mut j_err = Vec::new();
    print_run_output_to(
        &res,
        "model.gguf",
        "json",
        16,
        false,
        false,
        false,
        &mut j_out,
        &mut j_err,
    )
    .expect("print_run_output_to json");
    let j_val: serde_json::Value = serde_json::from_slice(&j_out).expect("valid json on stdout");
    assert_eq!(j_val["text"], "hello world");
    assert!(
        j_err.is_empty(),
        "stderr must be empty in json mode: {}",
        String::from_utf8_lossy(&j_err)
    );

    // CPU-fallback notice must go to stderr, never stdout
    let mut fb_res = res;
    fb_res.gpu_attempted = Some(true);
    let mut fb_out = Vec::new();
    let mut fb_err = Vec::new();
    print_run_output_to(
        &fb_res,
        "model.gguf",
        "text",
        16,
        false,
        false,
        true,
        &mut fb_out,
        &mut fb_err,
    )
    .expect("print_run_output_to fallback");
    let fb_out_s = String::from_utf8(fb_out).expect("utf8");
    let fb_err_s = String::from_utf8(fb_err).expect("utf8");
    assert_eq!(fb_out_s, "hello world\n");
    assert!(
        fb_err_s.contains("CPU") || fb_err_s.contains("fallback"),
        "expected fallback notice on stderr: {fb_err_s}"
    );
    assert!(!fb_err_s.contains("hello world"), "{fb_err_s}");

    // FUJ-04 R5: live wiring of Qwen4 split pp/tg metrics into BOTH stderr banner and --json output
    let m =
        crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics::from_phases(64, 100.0, 32, 500.0)
            .expect("valid metrics");
    crate::commands::qwen4_bench_metrics::set_last_qwen4_metrics(Some(m));
    let (mut t_out, mut t_err) = (Vec::new(), Vec::new());
    print_run_output_to(
        &fb_res, "q4.gguf", "text", 32, false, false, false, &mut t_out, &mut t_err,
    )
    .expect("text with metrics");
    assert_eq!(String::from_utf8(t_out).expect("utf8"), "hello world\n");
    let t_err_s = String::from_utf8(t_err).expect("utf8");
    assert!(
        t_err_s.contains(
            "[apr] pp=640.00 tok/s (64 tok, 100.00 ms) tg=64.00 tok/s (32 tok, 500.00 ms)"
        ),
        "{t_err_s}"
    );

    crate::commands::qwen4_bench_metrics::set_last_qwen4_metrics(Some(m));
    let (mut qj_out, mut qj_err) = (Vec::new(), Vec::new());
    print_run_output_to(
        &fb_res,
        "q4.gguf",
        "json",
        32,
        false,
        false,
        false,
        &mut qj_out,
        &mut qj_err,
    )
    .expect("json with metrics");
    let qj: serde_json::Value = serde_json::from_slice(&qj_out).expect("valid q4 json");
    assert_eq!(qj["pp_tok_s"], 640.0);
    assert_eq!(qj["tg_tok_s"], 64.0);
    assert_eq!(qj["prefill_ms"], 100.0);
    assert_eq!(qj["decode_ms"], 500.0);
    assert!(qj_err.is_empty());

    // FUJ-04 R7: write_stream_output suppresses duplicate token replay when live-streamed
    crate::commands::qwen4_bench_metrics::set_qwen4_streamed_live(true);
    let mut s_out = Vec::new();
    write_stream_output(&mut s_out, &fb_res, "q4.gguf", 32, false).expect("stream final only");
    let s_lines: Vec<serde_json::Value> = String::from_utf8(s_out)
        .expect("utf8")
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid ndjson"))
        .collect();
    assert_eq!(
        s_lines.len(),
        1,
        "must not duplicate live-streamed tokens: {s_lines:?}"
    );
    assert_eq!(s_lines[0]["event"], "final");
}

#[test]
fn os_stdout_stderr_routing_for_banners_and_print_run_output() {
    let make_res = || RunResult {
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
    if let Ok(mode) = std::env::var("APR_FUJ04_FD_TEST") {
        if mode == "banners" {
            emit_run_banners("text", "m.gguf", false);
        } else if mode == "banners_json" {
            emit_run_banners("json", "m.gguf", false);
        } else if mode == "output" {
            print_run_output(&make_res(), "m.gguf", "text", 16, false, false, false)
                .expect("print_run_output");
        }
        return;
    }
    let exe = std::env::current_exe().expect("current_exe");
    let test_name =
        "commands::run::banner_tests::os_stdout_stderr_routing_for_banners_and_print_run_output";

    let run_child = |mode: &str| {
        std::process::Command::new(&exe)
            .args(["--exact", test_name, "--nocapture"])
            .env("APR_FUJ04_FD_TEST", mode)
            .output()
            .expect("spawn child test")
    };

    // 1. emit_run_banners("text", ...) must write to OS stderr, NEVER OS stdout
    let b = run_child("banners");
    assert!(b.status.success());
    let b_out = String::from_utf8(b.stdout).expect("utf8");
    let b_err = String::from_utf8(b.stderr).expect("utf8");
    assert!(
        !b_out.contains("APR Run"),
        "banner leaked to stdout: {b_out}"
    );
    assert!(
        b_err.contains("=== APR Run ==="),
        "banner missing from stderr: {b_err}"
    );
    assert!(
        b_err.contains("Source: m.gguf"),
        "source missing from stderr: {b_err}"
    );

    // 2. emit_run_banners("json", ...) must emit nothing to stderr
    let bj = run_child("banners_json");
    assert!(bj.status.success());
    assert!(!String::from_utf8(bj.stderr)
        .expect("utf8")
        .contains("APR Run"));

    // 3. print_run_output must route pure text to OS stdout and completion to OS stderr
    let o = run_child("output");
    assert!(o.status.success());
    let o_out = String::from_utf8(o.stdout).expect("utf8");
    let o_err = String::from_utf8(o.stderr).expect("utf8");
    assert!(
        o_out.contains("hello world\n"),
        "text missing from stdout: {o_out}"
    );
    assert!(
        !o_out.contains("Completed in"),
        "completion leaked to stdout: {o_out}"
    );
    assert!(
        o_err.contains("Completed in 0.50s"),
        "completion missing from stderr: {o_err}"
    );
    assert!(
        !o_err.contains("hello world"),
        "text leaked to stderr: {o_err}"
    );
}
