//! Truthful `compute_class` and `backend` fallback reporting tests for `apr bench`.

use super::{
    build_bench_json_with_backend, compute_class_for_backend, dispatch_cuda_with_fallback,
    format_backend_line, print_bench_json_with_split, print_results_with_backend,
    provenance_json_for_backend, BenchResult, ExecutedBackend,
};
use crate::error::CliError;
use std::path::Path;
use std::time::Duration;

fn sample_bench_result() -> BenchResult {
    BenchResult {
        total_tokens: 64,
        total_time: Duration::from_secs(2),
        tokens_per_second: 32.0,
        time_to_first_token: Duration::from_millis(50),
        iteration_times: vec![Duration::from_secs(1), Duration::from_secs(1)],
        mean_time: Duration::from_secs(1),
        median_time: Duration::from_secs(1),
        std_dev: Duration::ZERO,
        passed: true,
    }
}

#[test]
fn json_reports_cpu_and_fallback_metadata_when_cuda_falls_back() {
    let result = sample_bench_result();
    let backend = ExecutedBackend::cuda_fallback("missing QkNorm kernel");
    let body =
        build_bench_json_with_backend(Path::new("model.gguf"), &result, &[50.0], &backend, None);

    assert_eq!(body["compute_class"], "cpu");
    assert_eq!(body["provenance"]["compute_class"], "cpu");
    assert_eq!(body["backend"]["requested"], "cuda");
    assert_eq!(body["backend"]["ran"], "cpu");
    assert_eq!(body["backend"]["fell_back"], true);
    assert_eq!(body["backend"]["fallback_reason"], "missing QkNorm kernel");

    let mut buf = Vec::new();
    print_bench_json_with_split(
        &mut buf,
        Path::new("model.gguf"),
        &result,
        &[50.0],
        &backend,
        None,
    )
    .expect("passing result writes json");
    let parsed: serde_json::Value = serde_json::from_slice(&buf).expect("valid json");
    assert_eq!(parsed["compute_class"], "cpu");
    assert_eq!(parsed["provenance"]["compute_class"], "cpu");
    assert_eq!(parsed["backend"]["fell_back"], true);
    assert_eq!(
        parsed["backend"]["fallback_reason"],
        "missing QkNorm kernel"
    );
}

#[test]
fn json_reports_cuda_only_when_cuda_actually_succeeded() {
    let result = sample_bench_result();
    let backend = ExecutedBackend::cuda();
    let body = build_bench_json_with_backend(Path::new("model.gguf"), &result, &[], &backend, None);

    assert_eq!(body["compute_class"], "cuda");
    assert_eq!(body["provenance"]["compute_class"], "cuda");
    assert_eq!(body["backend"]["requested"], "cuda");
    assert_eq!(body["backend"]["ran"], "cuda");
    assert_eq!(body["backend"]["fell_back"], false);
    assert!(body["backend"]["fallback_reason"].is_null());
}

#[test]
fn json_reports_cpu_without_fallback_when_no_gpu_requested() {
    let result = sample_bench_result();
    let backend = ExecutedBackend::from_no_gpu(true);
    let body = build_bench_json_with_backend(Path::new("model.gguf"), &result, &[], &backend, None);

    assert_eq!(backend, ExecutedBackend::cpu());
    assert_eq!(body["compute_class"], "cpu");
    assert_eq!(body["provenance"]["compute_class"], "cpu");
    assert_eq!(body["backend"]["requested"], "cpu");
    assert_eq!(body["backend"]["ran"], "cpu");
    assert_eq!(body["backend"]["fell_back"], false);
    assert!(body["backend"]["fallback_reason"].is_null());
    assert_eq!(
        provenance_json_for_backend(&backend)["compute_class"],
        "cpu"
    );
}

#[test]
fn text_formatting_is_truthful_for_fallback_cuda_and_cpu() {
    let fallback = ExecutedBackend::cuda_fallback("CUDA capability mismatch");
    let fallback_line = format_backend_line(&fallback);
    assert!(
        fallback_line.starts_with("cpu "),
        "fallback text must lead with actual compute class cpu, got: {fallback_line}"
    );
    assert!(fallback_line.contains("requested cuda"));
    assert!(fallback_line.contains("fell back"));
    assert!(fallback_line.contains("CUDA capability mismatch"));

    assert_eq!(format_backend_line(&ExecutedBackend::cuda()), "cuda");
    assert_eq!(format_backend_line(&ExecutedBackend::cpu()), "cpu");

    let result = sample_bench_result();
    print_results_with_backend(&result, &fallback);
    print_results_with_backend(&result, &ExecutedBackend::cuda());
    print_results_with_backend(&result, &ExecutedBackend::cpu());
}

#[test]
fn dispatch_cuda_with_fallback_records_cuda_on_ok_and_cpu_fallback_on_err() {
    // Ok branch: CUDA succeeds, CPU closure and fallback callback must not run.
    let mut cpu_called = false;
    let mut fallback_logged = false;
    let (val, backend) = dispatch_cuda_with_fallback(
        || Ok::<usize, &str>(42),
        |_| fallback_logged = true,
        || {
            cpu_called = true;
            Ok(7)
        },
    )
    .expect("cuda ok");
    assert_eq!(val, 42);
    assert!(!cpu_called);
    assert!(!fallback_logged);
    assert_eq!(backend, ExecutedBackend::cuda());
    assert_eq!(compute_class_for_backend(&backend), "cuda");

    // Err branch: CUDA fails, fallback callback and CPU closure run, compute_class is cpu.
    let mut logged_err = String::new();
    let (val, backend) = dispatch_cuda_with_fallback(
        || Err::<usize, &str>("CUDA init failed: unsupported arch"),
        |e| logged_err = e.to_string(),
        || Ok(99),
    )
    .expect("cpu fallback ok");
    assert_eq!(val, 99);
    assert_eq!(logged_err, "CUDA init failed: unsupported arch");
    assert_eq!(compute_class_for_backend(&backend), "cpu");
    assert_eq!(backend.requested, "cuda");
    assert_eq!(backend.ran, "cpu");
    assert!(backend.fell_back);
    assert_eq!(
        backend.fallback_reason.as_deref(),
        Some("CUDA init failed: unsupported arch")
    );

    // Both fail: CPU error is propagated.
    let err = dispatch_cuda_with_fallback(
        || Err::<usize, &str>("cuda fail"),
        |_| {},
        || Err(CliError::ValidationFailed("cpu fail".to_string())),
    )
    .expect_err("cpu error propagates");
    assert!(err.to_string().contains("cpu fail"));
}

#[cfg(feature = "inference")]
#[test]
fn cpu_backend_for_distinguishes_requested_cuda_from_cpu() {
    let disabled = super::cpu_backend_for(true);
    assert_eq!(compute_class_for_backend(&disabled), "cpu");
    assert_eq!(disabled.requested, "cuda");
    assert_eq!(disabled.ran, "cpu");
    assert!(disabled.fell_back);
    assert!(disabled
        .fallback_reason
        .as_deref()
        .is_some_and(|r| r.contains("cuda")));

    let cpu = super::cpu_backend_for(false);
    assert_eq!(cpu, ExecutedBackend::cpu());
}
