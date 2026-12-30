//! Fail-closed benchmark generation/forward tests across GGUF, APR, and SafeTensors.

use super::{measure_forward_loop, measure_generate_loop, run, BenchConfig, TracerImpl};
use crate::error::CliError;

fn test_bench_config(iterations: usize) -> BenchConfig {
    BenchConfig {
        warmup: 0,
        iterations,
        max_tokens: 16,
        prompt: "hello".to_string(),
        quiet: true,
        no_gpu: true,
    }
}

#[test]
fn gguf_cpu_generation_error_fails_closed_on_first_iteration() {
    let config = test_bench_config(3);
    let tracer = TracerImpl::new_local();
    let mut calls = 0usize;

    let err = measure_generate_loop(
        "GGUF CPU",
        4,
        &config,
        &tracer,
        "bench_cpu_iter",
        || -> std::result::Result<Vec<u32>, &str> {
            calls += 1;
            Err("simulated gguf decode error")
        },
        |_, _, _| {},
    )
    .expect_err("GGUF CPU generation error must not return Ok");

    assert_eq!(calls, 1, "must abort on first failed iteration");
    match err {
        CliError::ValidationFailed(msg) => {
            assert!(msg.contains("GGUF CPU"), "missing format label: {msg}");
            assert!(msg.contains("iteration 0"), "missing iteration: {msg}");
            assert!(
                msg.contains("simulated gguf decode error"),
                "missing error detail: {msg}"
            );
        }
        other => panic!("expected ValidationFailed, got {other:?}"),
    }
}

#[test]
fn apr_cpu_generation_error_fails_closed_and_does_not_fabricate_tokens() {
    let config = test_bench_config(3);
    let tracer = TracerImpl::new_local();
    let mut calls = 0usize;

    let err = measure_generate_loop(
        "APR CPU",
        5,
        &config,
        &tracer,
        "bench_apr_iter",
        || -> std::result::Result<Vec<u32>, &str> {
            calls += 1;
            if calls == 1 {
                Ok(vec![1, 2, 3, 4, 5, 6, 7])
            } else {
                Err("simulated apr cpu error")
            }
        },
        |_, _, _| {},
    )
    .expect_err("APR CPU error on iteration 1 must fail closed");

    assert_eq!(calls, 2, "must abort immediately on iteration 1");
    match err {
        CliError::ValidationFailed(msg) => {
            assert!(msg.contains("APR CPU"), "missing format label: {msg}");
            assert!(msg.contains("iteration 1"), "missing iteration: {msg}");
            assert!(
                msg.contains("simulated apr cpu error"),
                "missing error detail: {msg}"
            );
        }
        other => panic!("expected ValidationFailed, got {other:?}"),
    }
}

#[test]
fn apr_gpu_generation_error_fails_closed_instead_of_unwrap_or_default() {
    let config = test_bench_config(2);
    let tracer = TracerImpl::new_local();

    let err = measure_generate_loop(
        "APR GPU",
        4,
        &config,
        &tracer,
        "bench_apr_gpu_iter",
        || -> std::result::Result<Vec<u32>, &str> { Err("simulated cuda kernel error") },
        |_, _, _| {},
    )
    .expect_err("APR GPU generation error must fail closed");

    match err {
        CliError::ValidationFailed(msg) => {
            assert!(msg.contains("APR GPU"), "missing format label: {msg}");
            assert!(msg.contains("iteration 0"), "missing iteration: {msg}");
            assert!(
                msg.contains("simulated cuda kernel error"),
                "missing error detail: {msg}"
            );
        }
        other => panic!("expected ValidationFailed, got {other:?}"),
    }
}

#[test]
fn safetensors_cpu_forward_error_fails_closed_instead_of_reporting_full_tokens() {
    let config = test_bench_config(3);
    let tracer = TracerImpl::new_local();
    let mut calls = 0usize;

    let err = measure_forward_loop(
        "SafeTensors CPU",
        10,
        &config,
        &tracer,
        "bench_safetensors_cpu_iter",
        || -> std::result::Result<Vec<f32>, &str> {
            calls += 1;
            Err("simulated safetensors forward error")
        },
        |_, _| {},
    )
    .expect_err("SafeTensors CPU forward error must fail closed");

    assert_eq!(calls, 1, "must abort on first failed forward iteration");
    match err {
        CliError::ValidationFailed(msg) => {
            assert!(
                msg.contains("SafeTensors CPU"),
                "missing format label: {msg}"
            );
            assert!(msg.contains("iteration 0"), "missing iteration: {msg}");
            assert!(
                msg.contains("simulated safetensors forward error"),
                "missing error detail: {msg}"
            );
        }
        other => panic!("expected ValidationFailed, got {other:?}"),
    }
}

#[test]
fn measure_loops_return_exact_token_counts_on_success() {
    let config = test_bench_config(2);
    let tracer = TracerImpl::new_local();

    let (times, tokens, _) = measure_generate_loop(
        "APR CPU",
        3,
        &config,
        &tracer,
        "bench_apr_iter",
        || -> std::result::Result<Vec<u32>, &str> { Ok(vec![10, 20, 30, 40, 50]) },
        |_, _, _| {},
    )
    .expect("all Ok iterations must succeed");
    assert_eq!(times.len(), 2);
    assert_eq!(tokens, 4, "2 generated tokens x 2 iterations");

    let (ftimes, ftokens, _) = measure_forward_loop(
        "SafeTensors CPU",
        6,
        &config,
        &tracer,
        "bench_safetensors_cpu_iter",
        || -> std::result::Result<Vec<f32>, &str> { Ok(vec![0.1, 0.2]) },
        |_, _| {},
    )
    .expect("all Ok forward iterations must succeed");
    assert_eq!(ftimes.len(), 2);
    assert_eq!(ftokens, 12, "6 prompt tokens x 2 iterations");
}

#[test]
fn corrupt_fixtures_fail_closed_for_gguf_apr_and_safetensors() {
    let dir = tempfile::tempdir().expect("tempdir");
    for ext in ["gguf", "apr", "safetensors"] {
        let path = dir.path().join(format!("corrupt.{ext}"));
        std::fs::write(&path, b"not a valid model file").expect("write fixture");
        let res = run(&path, 0, 1, 4, Some("hello"), false, None, true, &[]);
        assert!(
            res.is_err(),
            "corrupt .{ext} model must return Err, never print timing and exit 0"
        );
    }
}
