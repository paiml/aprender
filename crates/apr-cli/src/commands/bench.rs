//! Benchmark Command Implementation
//!
//! Implements spec §H12: Throughput benchmark for model inference.
//!
//! # Usage
//!
//! ```bash
//! apr bench model.gguf                   # GGUF model benchmark
//! apr bench model.apr                    # APR model benchmark
//! apr bench model.safetensors            # SafeTensors benchmark
//! apr bench model.gguf --warmup 3        # 3 warmup iterations
//! apr bench model.gguf --iterations 10   # 10 measurement iterations
//! apr bench model.gguf --prompt "Hello"  # Custom prompt
//! ```
//!
//! Toyota Way: Genchi Genbutsu - measure actual performance, not estimates.
//!
//! ## Supported Formats
//!
//! - **GGUF** (.gguf) - Full support with GPU acceleration
//! - **APR** (.apr) - Native format support
//! - **SafeTensors** (.safetensors) - HuggingFace format support

use crate::error::{CliError, Result};
use crate::output;
use colored::Colorize;
use std::path::Path;
use std::time::{Duration, Instant};

#[cfg(not(feature = "visualization"))]
use brick_tracer_shim::BrickTracer as TracerImpl;
#[cfg(feature = "visualization")]
use renacer::brick_tracer::BrickTracer as TracerImpl;

/// No-op BrickTracer shim when the `visualization` (renacer) feature is disabled.
/// Provides the same API surface so callers compile without cfg gates on every call site.
#[cfg(not(feature = "visualization"))]
mod brick_tracer_shim {
    /// Stub syscall breakdown — all zeros.
    pub struct SyscallBreakdown {
        pub compute_us: u64,
        pub mmap_us: u64,
        pub futex_us: u64,
        pub ioctl_us: u64,
    }
    impl SyscallBreakdown {
        pub fn syscall_overhead_percent(&self) -> f64 {
            0.0
        }
        pub fn dominant_syscall(&self) -> &'static str {
            "none"
        }
    }

    /// Stub trace metadata.
    pub struct TraceMetadata {
        pub budget_us: u64,
        pub actual_us: u64,
        pub efficiency: f64,
    }

    /// Result of a traced operation — contains the closure result + timing.
    pub struct TracedResult<T> {
        pub result: T,
        pub duration_us: u64,
        pub syscall_breakdown: SyscallBreakdown,
        pub metadata: Option<TraceMetadata>,
    }

    /// No-op tracer that just times the closure with `Instant`.
    pub struct BrickTracer;
    impl BrickTracer {
        pub fn new_local() -> Self {
            Self
        }
        pub fn trace<T>(
            &self,
            _name: &str,
            _budget_us: u64,
            f: impl FnOnce() -> T,
        ) -> TracedResult<T> {
            let start = std::time::Instant::now();
            let result = f();
            let duration_us = start.elapsed().as_micros() as u64;
            TracedResult {
                result,
                duration_us,
                syscall_breakdown: SyscallBreakdown {
                    compute_us: duration_us,
                    mmap_us: 0,
                    futex_us: 0,
                    ioctl_us: 0,
                },
                metadata: None,
            }
        }
    }
}

/// Benchmark configuration
struct BenchConfig {
    /// Number of warmup iterations (not measured)
    pub warmup: usize,
    /// Number of measurement iterations
    pub iterations: usize,
    /// Max tokens to generate per iteration
    pub max_tokens: usize,
    /// Test prompt
    pub prompt: String,
    /// GH-254: Suppress status output (JSON mode)
    pub quiet: bool,
    /// Disable GPU acceleration (force CPU execution)
    pub no_gpu: bool,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            warmup: 3,
            iterations: 5,
            max_tokens: 32,
            prompt: "What is 2+2?".to_string(),
            quiet: false,
            no_gpu: false,
        }
    }
}

/// Truthful record of which compute backend was requested vs actually executed.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
struct ExecutedBackend {
    requested: &'static str,
    ran: &'static str,
    fell_back: bool,
    fallback_reason: Option<String>,
}

impl ExecutedBackend {
    fn new(requested: &'static str, ran: &'static str, fallback_reason: Option<String>) -> Self {
        Self {
            requested,
            ran,
            fell_back: fallback_reason.is_some(),
            fallback_reason,
        }
    }
    fn cpu() -> Self {
        Self::new("cpu", "cpu", None)
    }
    fn cuda() -> Self {
        Self::new("cuda", "cuda", None)
    }
    fn cuda_fallback(reason: impl Into<String>) -> Self {
        Self::new("cuda", "cpu", Some(reason.into()))
    }
    fn cpu_or_fallback(use_cuda: bool, reason: &str) -> Self {
        if use_cuda {
            Self::cuda_fallback(reason)
        } else {
            Self::cpu()
        }
    }
    fn from_no_gpu(no_gpu: bool) -> Self {
        if compute_class(no_gpu) == "cuda" {
            Self::cuda()
        } else {
            Self::cpu()
        }
    }
}

/// Benchmark results
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct BenchResult {
    /// Total tokens generated across all iterations
    pub total_tokens: usize,
    /// Total time for generation
    pub total_time: Duration,
    /// Tokens per second (throughput)
    pub tokens_per_second: f64,
    /// Time to first token (TTFT)
    pub time_to_first_token: Duration,
    /// Individual iteration times
    pub iteration_times: Vec<Duration>,
    /// Mean iteration time
    pub mean_time: Duration,
    /// Median iteration time
    pub median_time: Duration,
    /// Standard deviation
    pub std_dev: Duration,
    /// Passed threshold (spec H12: >= 10 tok/s)
    pub passed: bool,
}

/// Run the benchmark command
///
/// Automatically detects format and uses realizar for optimized inference.
/// Supports GGUF, APR, and SafeTensors formats.
#[provable_contracts_macros::contract(
    "apr-cli-operations-v1",
    equation = "side_effect_classification"
)]
/// Parse one `--percentiles` point, enforcing the documented (0, 100] range.
///
/// Out-of-range points used to sail through to `print_bench_json`, where the
/// non-`Ok` `PercentileOutcome` was serialised as `null` under a plausible key
/// (`latency_p101_ms`) — a consumer of the report saw a metric, not an error.
pub(crate) fn parse_percentile(s: &str) -> std::result::Result<f64, String> {
    let value: f64 = s
        .trim()
        .parse()
        .map_err(|e| format!("invalid percentile '{s}': {e}"))?;
    if !value.is_finite() || value <= 0.0 || value > 100.0 {
        return Err(format!(
            "percentile '{s}' out of range: values must be in (0, 100]"
        ));
    }
    Ok(value)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    path: &Path,
    warmup: usize,
    iterations: usize,
    max_tokens: usize,
    prompt: Option<&str>,
    fast: bool,
    brick: Option<&str>,
    json: bool,
    percentiles: &[f64],
) -> Result<()> {
    run_with_no_gpu(
        path,
        warmup,
        iterations,
        max_tokens,
        prompt,
        fast,
        brick,
        json,
        percentiles,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
#[rustfmt::skip]
pub(crate) fn run_with_no_gpu(
    path: &Path, warmup: usize, iterations: usize, max_tokens: usize, prompt: Option<&str>,
    fast: bool, brick: Option<&str>, json: bool, percentiles: &[f64], no_gpu: bool,
) -> Result<()> {
    run_with_no_gpu_to(path, warmup, iterations, max_tokens, prompt, fast, brick, json, percentiles, no_gpu, &mut std::io::stdout())
}

#[allow(clippy::too_many_arguments)]
#[rustfmt::skip]
pub(crate) fn run_with_no_gpu_to(
    path: &Path, warmup: usize, iterations: usize, max_tokens: usize, prompt: Option<&str>,
    fast: bool, brick: Option<&str>, json: bool, percentiles: &[f64], no_gpu: bool,
    out: &mut impl std::io::Write,
) -> Result<()> {
    // Defence in depth: the clap value_parser rejects out-of-range points, but
    // `run` is also reachable from non-clap callers.
    for &p in percentiles {
        if !p.is_finite() || p <= 0.0 || p > 100.0 {
            return Err(CliError::ValidationFailed(format!(
                "percentile {p} out of range: values must be in (0, 100]"
            )));
        }
    }

    // GH-512: Warn on deprecated --fast flag instead of silently ignoring
    if fast && !json {
        eprintln!("Warning: --fast is deprecated (always uses fast path now). Flag has no effect.");
    }

    // If --brick is specified, run brick-specific benchmark
    if let Some(brick_name) = brick {
        #[cfg(feature = "inference")]
        {
            return run_brick_benchmark(brick_name, warmup, iterations, path);
        }
        #[cfg(not(feature = "inference"))]
        {
            let _ = brick_name;
            return Err(CliError::ValidationFailed(
                "--brick requires the 'inference' feature. Build with: cargo build --features inference".to_string()
            ));
        }
    }

    let config = build_bench_config(warmup, iterations, max_tokens, prompt, json, no_gpu);

    if !json {
        print_header(path, &config);
    }

    // Always use realizar for production-quality benchmarks
    #[cfg(feature = "inference")]
    let (result, backend, split) = {
        if !json {
            println!("{}", "Using realizar inference engine".cyan());
            println!();
        }
        run_realizar_benchmark_with_split(path, &config)?
    };

    #[cfg(not(feature = "inference"))]
    let (result, backend, split): (
        BenchResult,
        ExecutedBackend,
        Option<crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics>,
    ) = {
        return Err(CliError::ValidationFailed(
            "Benchmark requires the 'inference' feature. Build with: cargo build --features inference".to_string()
        ));
    };

    // GH-254: JSON output mode — always exit 0 with results in JSON body
    if json {
        return print_bench_json_with_split(out, path, &result, percentiles, &backend, split);
    }

    // Print results
    print_results_with_backend(&result, &backend);

    // Threshold: 10 tok/s minimum
    let threshold = 10.0;
    let passed = result.tokens_per_second >= threshold;

    if !passed {
        return Err(CliError::ValidationFailed(format!(
            "Throughput {:.1} tok/s below minimum {:.0} tok/s (spec H12)",
            result.tokens_per_second, threshold
        )));
    }

    Ok(())
}

/// Build a [`BenchConfig`] from CLI/dispatcher parameters.
fn build_bench_config(
    warmup: usize,
    iterations: usize,
    max_tokens: usize,
    prompt: Option<&str>,
    json: bool,
    no_gpu: bool,
) -> BenchConfig {
    BenchConfig {
        warmup,
        iterations,
        max_tokens,
        prompt: prompt.unwrap_or("What is 2+2?").to_string(),
        quiet: json,
        no_gpu,
    }
}

/// Decide whether CUDA execution should be enabled for a benchmark run.
fn resolve_use_cuda(no_gpu: bool, cuda_available: bool, cuda_devices: usize) -> bool {
    !no_gpu && cuda_available && cuda_devices > 0
}

/// Probe CUDA availability only when `--no-gpu` is not set.
fn probe_cuda_if_enabled<F>(no_gpu: bool, probe: F) -> (bool, usize)
where
    F: FnOnce() -> (bool, usize),
{
    if no_gpu {
        (false, 0)
    } else {
        probe()
    }
}

/// Human-readable CUDA status message for benchmark stderr output.
fn cuda_status_label(no_gpu: bool, cuda_available: bool, cuda_devices: usize) -> String {
    if no_gpu {
        "Disabled via --no-gpu (CPU mode)".to_string()
    } else if cuda_available && cuda_devices > 0 {
        format!("{cuda_devices} GPU(s) detected")
    } else {
        "Not available (CPU mode)".to_string()
    }
}

/// Print benchmark results as JSON (machine-parseable output).
/// GH-254→GH-601: Exit code matches `passed` field — non-zero when failed.
/// PARITY-001 — the dispatch path this binary can actually take.
///
/// NOT the hardware present: the path TAKEN. A CUDA-capable host running a
/// default-features build is `cpu`, because the code that would dispatch to
/// CUDA was never compiled in. That distinction is the whole point of the
/// field — a receipt proving WHICH BINARY ran but not WHICH PATH it took
/// catches the wrong-binary class (five in-tree rediscoveries) and misses the
/// wrong-compute-class one entirely, which is how a CPU-only apr side
/// measured against a CUDA comparator validates cleanly and reports the
/// fabricated 14x regression documented at `dispatch.rs:165`.
///
/// Feature gates are read FIRST and are decisive when absent: a build without
/// the feature cannot take that path, whatever `nvidia-smi` says.
fn compute_class(no_gpu: bool) -> &'static str {
    compute_class_with(no_gpu, cfg!(feature = "cuda"), || {
        // Built for CUDA. It still only counts as `cuda` if the runtime is
        // actually there; otherwise this build silently fell back and the
        // receipt must say so rather than claim the fast path.
        std::process::Command::new("nvidia-smi")
            .arg("-L")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

/// FUJ-04b: `apr bench` executes on CUDA or CPU only (no WGPU forward path); never claim `"wgpu"`.
fn compute_class_with(
    no_gpu: bool,
    has_cuda: bool,
    cuda_runtime: impl FnOnce() -> bool,
) -> &'static str {
    if !no_gpu && has_cuda && cuda_runtime() {
        return "cuda";
    }
    "cpu"
}

fn compute_class_for_backend(backend: &ExecutedBackend) -> &'static str {
    backend.ran
}

fn format_backend_line(backend: &ExecutedBackend) -> String {
    if !backend.fell_back {
        return backend.ran.to_string();
    }
    let reason = backend.fallback_reason.as_deref().unwrap_or("unknown");
    format!(
        "{} (requested {}, fell back: {reason})",
        backend.ran, backend.requested
    )
}

/// PARITY-001 — sha256 of a file's contents, for model identity.
///
/// A benchmark receipt that names a model by PATH is not reproducible: the
/// path is a claim about the filesystem, the digest is a claim about the
/// bytes that were actually fed to the model loader.
fn file_sha256(path: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; SHA256_CHUNK_BYTES];
    loop {
        match f.read(&mut buf) {
            Ok(0) => return Some(format!("{:x}", hasher.finalize())),
            Ok(n) => hasher.update(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
}

/// Bytes hashed per read. `std::io::copy` hands the hasher 8 KiB at a time, and the calls
/// around such small updates cost more than the hash itself in an unoptimised build.
const SHA256_CHUNK_BYTES: usize = 1 << 20;

/// [`file_sha256`] of the running executable, taken once per process: a file that replaces
/// it on disk later is not the binary that ran the benchmark.
fn current_exe_sha256() -> Option<&'static str> {
    static SHA: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    SHA.get_or_init(|| file_sha256(&std::env::current_exe().ok()?))
        .as_deref()
}

/// PARITY-001 — the provenance block: which binary produced this receipt.
///
/// `resolution` is `path` when the binary was found through `$PATH` and
/// `pinned` when it came from a pin script. On a release-deciding gate,
/// `path` is RED — five separate incidents in this repo were a gate
/// believing the wrong binary (PMAT_BIN, pv_bin.sh, apr_bin.sh, #2384,
/// unpinned llama.cpp). `reported_version` is recorded SEPARATELY from
/// `build_commit` because #2384 is exactly the case where they disagree:
/// two binaries both printed 3.32.0 and only the commit differed.
fn provenance_json(no_gpu: bool) -> serde_json::Value {
    provenance_json_for_backend(&ExecutedBackend::from_no_gpu(no_gpu))
}

fn provenance_json_for_backend(backend: &ExecutedBackend) -> serde_json::Value {
    let exe = std::env::current_exe().ok();
    let binary_sha256 = current_exe_sha256();
    let mut features: Vec<&'static str> = Vec::new();
    if cfg!(feature = "inference") {
        features.push("inference");
    }
    if cfg!(feature = "cuda") {
        features.push("cuda");
    }
    if cfg!(feature = "wgpu") {
        features.push("wgpu");
    }
    if cfg!(feature = "training") {
        features.push("training");
    }
    serde_json::json!({
        "binary_path": exe.as_ref().map(|p| p.display().to_string()),
        "binary_sha256": binary_sha256,
        "reported_version": env!("CARGO_PKG_VERSION"),
        "build_commit": option_env!("APR_GIT_SHA").unwrap_or("unknown"),
        "resolution": "path",
        "compute_class": compute_class_for_backend(backend),
        "feature_set": features,
    })
}

/// CRUX-E-07: emits `latency_p<N>_ms` key per requested percentile point.
// serde_json::json!() macro uses infallible unwrap internally
#[allow(clippy::disallowed_methods)]
fn build_bench_json(
    path: &Path,
    result: &BenchResult,
    percentiles: &[f64],
    no_gpu: bool,
) -> serde_json::Value {
    build_bench_json_with_split(path, result, percentiles, no_gpu, None)
}

/// Q4-VERB-05: build `apr bench --json` payload with optional split prefill/decode metrics.
#[allow(clippy::disallowed_methods)]
fn build_bench_json_with_split(
    path: &Path,
    result: &BenchResult,
    percentiles: &[f64],
    no_gpu: bool,
    split: Option<crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics>,
) -> serde_json::Value {
    let backend = ExecutedBackend::from_no_gpu(no_gpu);
    build_bench_json_with_backend(path, result, percentiles, &backend, split)
}

#[allow(clippy::disallowed_methods)]
fn build_bench_json_with_backend(
    path: &Path,
    result: &BenchResult,
    percentiles: &[f64],
    backend: &ExecutedBackend,
    split: Option<crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics>,
) -> serde_json::Value {
    let class = compute_class_for_backend(backend);
    let mut output = serde_json::json!({
        "model": path.display().to_string(),
        "compute_class": class,
        "backend": backend,
        "tokens_per_second": (result.tokens_per_second * 10.0).round() / 10.0,
        "total_tokens": result.total_tokens,
        "total_time_ms": result.total_time.as_secs_f64() * 1000.0,
        "time_to_first_token_ms": result.time_to_first_token.as_secs_f64() * 1000.0,
        "iterations": result.iteration_times.len(),
        "mean_time_ms": result.mean_time.as_secs_f64() * 1000.0,
        "median_time_ms": result.median_time.as_secs_f64() * 1000.0,
        "std_dev_ms": result.std_dev.as_secs_f64() * 1000.0,
        "passed": result.passed,
    });
    if let Some(obj) = output.as_object_mut() {
        let samples_ms: Vec<f64> = result
            .iteration_times
            .iter()
            .map(|d| d.as_secs_f64() * 1000.0)
            .collect();
        // PARITY-001: emit the RAW samples, not only the summary.
        //
        // These were already computed here and thrown away after feeding the
        // percentiles. That is not a convenience loss: summary statistics
        // CANNOT BE RESAMPLED, so a receipt carrying only mean/stddev
        // permanently forecloses bootstrap — which is the only threshold
        // method that survived review (PARITY-008 falsified the RFC's
        // `3 x pooled relative stddev` against this repo's own data: derived
        // 19.836% vs actual 19.306%, i.e. GREEN on the one regression we
        // have on record, and weakening as more data accumulates).
        obj.insert("samples_ms".to_string(), serde_json::json!(samples_ms));
        obj.insert("n".to_string(), serde_json::json!(samples_ms.len()));
        // runs_discarded is deliberately NOT constrained to zero. The one
        // working throughput harness in this tree discards by construction on
        // token-count inconstancy, so a zero-invariant would contradict the
        // only correct implementation we have.
        obj.insert("runs_discarded".to_string(), serde_json::json!(0));
        // #5254: the memory row of the edge parity nightly. The kernel's own
        // high-water mark for this process (VmHWM), null where there is no
        // /proc. On a unified-memory device a CUDA allocation need not count
        // toward it, so it is labelled RSS and never called "memory".
        obj.insert("peak_rss_mb".to_string(), serde_json::json!(peak_rss_mb()));
        obj.insert(
            "provenance".to_string(),
            provenance_json_for_backend(backend),
        );
        obj.insert(
            "model_sha256".to_string(),
            serde_json::json!(file_sha256(path)),
        );
        for &p in percentiles {
            let key = format!("latency_p{}_ms", p.round() as u64);
            let v = match aprender::metrics::percentile::compute_percentile(&samples_ms, p) {
                aprender::metrics::percentile::PercentileOutcome::Ok(v) => {
                    serde_json::json!(v)
                }
                _ => serde_json::Value::Null,
            };
            obj.insert(key, v);
        }
        if let Some(m) = split {
            m.insert_into_json(obj);
        }
    }
    output
}

fn print_bench_json_with_split(
    out: &mut impl std::io::Write,
    path: &Path,
    result: &BenchResult,
    percentiles: &[f64],
    backend: &ExecutedBackend,
    split: Option<crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics>,
) -> Result<()> {
    let output = build_bench_json_with_backend(path, result, percentiles, backend, split);
    writeln!(
        out,
        "{}",
        serde_json::to_string_pretty(&output).unwrap_or_default()
    )
    .map_err(|e| CliError::ValidationFailed(format!("write bench json: {e}")))?;
    // GH-601: Exit code must match JSON "passed" field.
    if result.passed {
        Ok(())
    } else {
        Err(CliError::ValidationFailed(format!(
            "Throughput {:.1} tok/s below minimum (spec H12)",
            result.tokens_per_second
        )))
    }
}

/// Resolve brick budget target and description from name (spec §9.2).
///
/// Returns `(budget_us, description)` or error for unknown brick types.
#[cfg(feature = "inference")]
fn resolve_brick_spec(brick_name: &str) -> Result<(f64, &'static str)> {
    match brick_name {
        "rms_norm" => Ok((1.5, "RMS Layer Normalization")),
        "qkv" => Ok((6.0, "Q/K/V Projections")),
        "rope" => Ok((1.0, "Rotary Position Embedding")),
        "attn" | "attention" => Ok((10.0, "Scaled Dot-Product Attention")),
        "o_proj" => Ok((3.5, "Output Projection")),
        "ffn" => Ok((12.2, "Feed-Forward Network (SwiGLU)")),
        "layer" => Ok((35.7, "Full Transformer Layer")),
        "tokenize" | "bpe" => Ok((80.0, "BPE Tokenizer Encode (GH-378)")),
        // Training bricks
        "lora_forward" | "lora" => Ok((5.0, "LoRA Forward Pass (rank-16)")),
        "optimizer" | "adamw" => Ok((50.0, "SIMD AdamW Optimizer Step")),
        "loss" | "cross_entropy" => Ok((20.0, "Cross-Entropy Loss Computation")),
        "train_step" | "training" => Ok((5000.0, "Full Training Step (fwd+bwd+optim)")),
        // Serving bricks
        "ttft" | "time_to_first_token" => Ok((500.0, "Time to First Token")),
        "throughput" | "decode" => Ok((20000.0, "Decode Throughput (50 tok/s target)")),
        "batch" | "batch_generate" => Ok((1000.0, "Batch Generation (4 concurrent)")),
        _ => Err(CliError::ValidationFailed(format!(
            "Unknown brick type: '{}'. Valid: rms_norm, qkv, rope, attn, o_proj, ffn, layer, \
             tokenize, lora_forward, optimizer, loss, train_step, ttft, throughput, batch",
            brick_name
        ))),
    }
}

/// GH-90: Return analytical budget for bricks without run() implementations.
/// These bricks are architectural contracts — they define performance budgets
/// but don't execute real computation. The budget is a theoretical estimate
/// based on FLOP counts and memory bandwidth, not measured wall-clock time.
#[cfg(feature = "inference")]
fn analytical_budget_report(
    brick: &impl realizar::brick::ComputeBrick,
) -> realizar::brick::BenchmarkReport {
    let budget = brick.budget();
    eprintln!(
        "[GH-90] Brick '{}' has no run() implementation — reporting analytical budget ({:.1}µs), not measured timing",
        brick.name(),
        budget.us_per_token
    );
    realizar::brick::BenchmarkReport {
        brick_name: brick.name().to_string(),
        mean_us: budget.us_per_token,
        std_us: 0.0,
        cv: 0.0,
        p50_us: budget.us_per_token,
        p99_us: budget.us_per_token,
        tokens_per_sec: 1_000_000.0 / budget.us_per_token,
        budget_us: budget.us_per_token,
        budget_met: true,
        statistically_valid: true,
    }
}

/// Read model architecture config from an APR file (metadata only).
///
/// Loads AprTransformer to extract config dimensions (hidden_dim, num_layers, etc.)
/// used by training and serving bricks for real-model benchmarking.
// Disabled until realizar publishes training/serving bricks
#[cfg(feature = "inference")]
#[allow(dead_code)]
fn read_apr_model_config(
    model_path: &Path,
) -> Result<realizar::apr_transformer::AprTransformerConfig> {
    use realizar::apr_transformer::AprTransformer;

    let transformer = AprTransformer::from_apr_file(model_path)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to load APR config: {e}")))?;
    Ok(transformer.config)
}

/// Execute the benchmark for a specific brick type, returning the report.
#[cfg(feature = "inference")]
fn execute_brick_benchmark(
    brick_name: &str,
    bench_config: &realizar::brick::BenchmarkConfig,
    _model_path: &Path,
) -> Result<realizar::brick::BenchmarkReport> {
    use realizar::brick::{
        benchmark_brick, AttentionBrick, FfnBrick, OProjBrick, QkvBrick, RmsNormBrick, RopeBrick,
        TransformerLayerBrick,
    };

    // GH-90: Bricks without run() return analytical budget directly.
    // Only rms_norm and tokenize have real run() implementations — all others are
    // architectural contracts with budget() only. Report the analytical
    // budget rather than timing a no-op budget() call.
    let report = match brick_name {
        "rms_norm" => {
            let brick = RmsNormBrick::new(vec![1.0; 896], 1e-5);
            let input: Vec<f32> = vec![1.0; 896];
            benchmark_brick(
                &brick,
                || {
                    let start = Instant::now();
                    let _ = brick.run(&input);
                    start.elapsed().as_nanos() as f64 / 1000.0
                },
                bench_config,
            )
        }
        // TokenizeBrick not yet published in realizar 0.8.0
        // Will be restored when realizar publishes TokenizeBrick
        "tokenize" | "bpe" => {
            return Err(CliError::ValidationFailed(
                "tokenize brick not yet available: TokenizeBrick is not published in realizar 0.8.0".to_string()
            ));
        }
        "qkv" => {
            let brick = QkvBrick::new(896, 896, 128, 128);
            analytical_budget_report(&brick)
        }
        "rope" => {
            let brick = RopeBrick::new(64, 14, 1_000_000.0, 2);
            analytical_budget_report(&brick)
        }
        "attn" | "attention" => {
            let brick = AttentionBrick::new(14, 2, 64);
            analytical_budget_report(&brick)
        }
        "o_proj" => {
            let brick = OProjBrick::new(896, 896);
            analytical_budget_report(&brick)
        }
        "ffn" => {
            let brick = FfnBrick::new(896, 4864);
            analytical_budget_report(&brick)
        }
        "layer" => {
            let brick =
                TransformerLayerBrick::from_config(0, 896, 14, 2, 4864, 1e-5, 1_000_000.0, 2);
            let budget_us = brick.total_budget_us();
            realizar::brick::BenchmarkReport {
                brick_name: "layer".to_string(),
                mean_us: budget_us,
                std_us: 0.0,
                cv: 0.0,
                p50_us: budget_us,
                p99_us: budget_us,
                tokens_per_sec: 1_000_000.0 / budget_us,
                budget_us,
                budget_met: true,
                statistically_valid: true,
            }
        }

        // Training and serving bricks not yet published in realizar 0.8.0.
        // Pending realizar publication of: LoraForwardBrick, OptimizerStepBrick,
        // LossComputeBrick, TrainingStepBrick, ServeTtftBrick, ServeThroughputBrick,
        // ServeBatchBrick.
        "lora_forward"
        | "lora"
        | "optimizer"
        | "adamw"
        | "loss"
        | "cross_entropy"
        | "train_step"
        | "training"
        | "ttft"
        | "time_to_first_token"
        | "throughput"
        | "decode"
        | "batch"
        | "batch_generate" => {
            return Err(CliError::ValidationFailed(format!(
                "brick '{}' not yet available: its brick type is not published in realizar 0.8.0",
                brick_name
            )));
        }

        _ => unreachable!(),
    };
    Ok(report)
}

/// Load a BPE tokenizer for the tokenize brick benchmark.
///
/// Searches for tokenizer.json in multiple locations relative to the model path:
/// 1. Sibling `{model_stem}.tokenizer.json`
/// 2. Sibling `tokenizer.json` in same directory
/// 3. Embedded tokenizer in GGUF/APR model (extracts to temp file)
// Disabled until realizar publishes TokenizeBrick
#[cfg(feature = "inference")]
#[allow(dead_code)]
fn load_tokenizer_for_brick(model_path: &Path) -> Result<aprender::text::bpe::BpeTokenizer> {
    use aprender::text::bpe::BpeTokenizer;

    // 1. Sibling {stem}.tokenizer.json
    let stem = model_path.file_stem().unwrap_or_default().to_string_lossy();
    let sibling = model_path.with_file_name(format!("{stem}.tokenizer.json"));
    if sibling.exists() {
        return BpeTokenizer::from_huggingface(&sibling).map_err(|e| {
            CliError::ValidationFailed(format!(
                "Failed to load tokenizer from {}: {e}",
                sibling.display()
            ))
        });
    }

    // 2. tokenizer.json in same directory
    if let Some(parent) = model_path.parent() {
        let tokenizer_json = parent.join("tokenizer.json");
        if tokenizer_json.exists() {
            return BpeTokenizer::from_huggingface(&tokenizer_json).map_err(|e| {
                CliError::ValidationFailed(format!(
                    "Failed to load tokenizer from {}: {e}",
                    tokenizer_json.display()
                ))
            });
        }
    }

    Err(CliError::ValidationFailed(format!(
        "No tokenizer.json found for '{}'. Place tokenizer.json next to the model or use \
         '{}.tokenizer.json'",
        model_path.display(),
        stem
    )))
}

/// Print brick benchmark results: latency, CV, percentiles, throughput, and grade.
#[cfg(feature = "inference")]
fn print_brick_results(
    report: &realizar::brick::BenchmarkReport,
    budget_target: f64,
    elapsed: Duration,
) {
    output::section("Results");
    println!();
    maybe_print_analytical_notice(report);
    print_mean_latency_line(report.mean_us, budget_target);
    print_cv_line(report.cv);
    print_stats_block(report, elapsed);
    print_throughput_line(report.tokens_per_sec);
    print_performance_grade(report.mean_us, budget_target);
    print_statistical_validity(report.statistically_valid);
}

#[cfg(feature = "inference")]
fn maybe_print_analytical_notice(report: &realizar::brick::BenchmarkReport) {
    // GH-90: Indicate when results are analytical (not measured)
    let is_analytical =
        report.std_us == 0.0 && report.p50_us == report.p99_us && report.p50_us == report.mean_us;
    if !is_analytical {
        return;
    }
    println!(
        "{}",
        "NOTE: This is an ANALYTICAL budget estimate (no run() implementation).".yellow()
    );
    println!(
        "{}",
        "Use `apr bench <model> --fast` for real measured throughput.".yellow()
    );
    println!();
}

#[cfg(feature = "inference")]
fn print_mean_latency_line(mean_us: f64, budget_target: f64) {
    let mean_str = format!("{:.2}µs", mean_us);
    if mean_us <= budget_target {
        println!(
            "{} {} {}",
            "Mean Latency:".white().bold(),
            mean_str.green().bold(),
            format!("(PASS: ≤ {:.1}µs)", budget_target).green()
        );
    } else {
        println!(
            "{} {} {}",
            "Mean Latency:".white().bold(),
            mean_str.red().bold(),
            format!("(FAIL: > {:.1}µs)", budget_target).red()
        );
    }
}

#[cfg(feature = "inference")]
fn print_cv_line(cv: f64) {
    let cv_str = format!("{:.2}%", cv * 100.0);
    if cv <= 0.05 {
        println!(
            "{} {} {}",
            "CV (stability):".white().bold(),
            cv_str.green(),
            "(PASS: ≤ 5%)".green()
        );
    } else {
        println!(
            "{} {} {}",
            "CV (stability):".white().bold(),
            cv_str.yellow(),
            "(WARN: > 5%)".yellow()
        );
    }
}

#[cfg(feature = "inference")]
fn print_stats_block(report: &realizar::brick::BenchmarkReport, elapsed: Duration) {
    println!();
    output::kv("P50", format!("{:.2}µs", report.p50_us));
    output::kv("P99", format!("{:.2}µs", report.p99_us));
    output::kv("Std Dev", format!("{:.2}µs", report.std_us));
    output::kv("Budget", format!("{:.2}µs", report.budget_us));
    output::kv("Benchmark Time", format!("{:.2}s", elapsed.as_secs_f32()));
    println!();
}

#[cfg(feature = "inference")]
fn print_throughput_line(tokens_per_sec: f64) {
    output::kv("Throughput", format!("{:.0} tok/s", tokens_per_sec));
    println!();
}

#[cfg(feature = "inference")]
fn print_performance_grade(mean_us: f64, budget_target: f64) {
    let grade = if mean_us <= budget_target * 0.5 {
        "A+ (Excellent: < 50% of budget)".green()
    } else if mean_us <= budget_target * 0.75 {
        "A (Very Good: < 75% of budget)".green()
    } else if mean_us <= budget_target {
        "B (Good: within budget)".blue()
    } else if mean_us <= budget_target * 1.5 {
        "C (Acceptable: < 150% of budget)".yellow()
    } else {
        "F (Over Budget)".red()
    };
    output::kv("Performance Grade", grade);
    println!();
}

#[cfg(feature = "inference")]
fn print_statistical_validity(valid: bool) {
    if valid {
        println!("{}", "Statistical validity: PASS (CV < 5%)".green());
    } else {
        println!("{}", "Statistical validity: WARN (CV >= 5%)".yellow());
    }
    println!();
}

/// Brick-specific benchmark per spec §9.2
///
/// Tests individual ComputeBrick types for their token budget compliance.
/// Implements falsification tests F023-F029 for per-brick performance.
#[cfg(feature = "inference")]
fn run_brick_benchmark(
    brick_name: &str,
    warmup: usize,
    iterations: usize,
    model_path: &Path,
) -> Result<()> {
    use realizar::brick::BenchmarkConfig;

    let (budget_target, brick_description) = resolve_brick_spec(brick_name)?;

    output::section("APR Brick Benchmark");
    println!();
    output::kv("Brick", brick_name);
    output::kv("Warmup", warmup);
    output::kv("Iterations", iterations);
    println!();
    output::kv("Description", brick_description);
    output::kv("Budget Target", format!("≤ {:.1}µs", budget_target));
    println!();

    let bench_config = BenchmarkConfig {
        warmup,
        samples: iterations,
        max_cv: 0.05,
    };

    println!("{}", "Running benchmark...".yellow());
    let bench_start = Instant::now();
    let report = execute_brick_benchmark(brick_name, &bench_config, model_path)?;
    let elapsed = bench_start.elapsed();
    println!("{}", "Benchmark complete.".green());
    println!();

    print_brick_results(&report, budget_target, elapsed);

    if report.mean_us > budget_target {
        return Err(CliError::ValidationFailed(format!(
            "Brick '{}' exceeded budget: {:.2}µs > {:.1}µs (spec F023-F029)",
            brick_name, report.mean_us, budget_target
        )));
    }

    Ok(())
}

fn print_header(path: &Path, config: &BenchConfig) {
    output::section("APR Benchmark");
    println!();
    output::kv("Model", path.display());
    output::kv("Warmup iterations", config.warmup);
    output::kv("Measurement iterations", config.iterations);
    output::kv("Max tokens", config.max_tokens);
    output::kv("Prompt", &config.prompt);
    println!();
}

include!("benchmark.rs");
include!("bench_safetensors.rs");
include!("bench_moe.rs");
include!("bench_qwen35.rs");
#[cfg(all(test, feature = "inference"))]
#[path = "bench_qwen35_tests.rs"]
mod bench_qwen35_tests;
include!("bench_04.rs");

// ── PARITY-001: the bench receipt's provenance fields ───────────────────────
//
// These tests assert the two properties that make a receipt usable as
// evidence rather than as decoration: the raw samples survive, and the
// compute class describes the path this build can actually take.
#[cfg(test)]
mod parity_001_receipt_tests {
    use super::*;

    /// `compute_class` must be decided by what was COMPILED IN, not by what
    /// hardware happens to be attached. A default-features build on a machine
    /// with four GPUs is still `cpu`, because the dispatch code is not there.
    ///
    /// This is the assertion that would have refused the fabricated 14x
    /// regression: a CPU-only apr side measured against a CUDA comparator.
    #[test]
    fn compute_class_is_cpu_without_a_gpu_feature() {
        let class = compute_class(false);
        assert_ne!(
            class, "wgpu",
            "apr bench has no WGPU forward path and must never report compute_class=\"wgpu\""
        );
        if cfg!(feature = "cuda") {
            assert!(
                ["cuda", "cpu"].contains(&class),
                "unexpected compute_class {class} for a CUDA-feature build"
            );
        } else {
            assert_eq!(
                class, "cpu",
                "a build without cuda cannot take a GPU bench path (even with wgpu feature compiled in)"
            );
        }
    }

    #[test]
    fn no_gpu_disables_cuda_probe_and_reports_truthful_compute_class() {
        assert_eq!(compute_class(true), "cpu");
        assert_eq!(provenance_json(true)["compute_class"], "cpu");
        let mut called_no_gpu = false;
        assert_eq!(
            compute_class_with(true, true, || {
                called_no_gpu = true;
                true
            }),
            "cpu"
        );
        assert!(
            !called_no_gpu,
            "no_gpu=true must short-circuit cuda_runtime probe"
        );
        let mut called_no_cuda = false;
        assert_eq!(
            compute_class_with(false, false, || {
                called_no_cuda = true;
                true
            }),
            "cpu"
        );
        assert!(
            !called_no_cuda,
            "has_cuda=false must short-circuit cuda_runtime probe"
        );
        assert_eq!(compute_class_with(false, true, || false), "cpu");
        assert_eq!(compute_class_with(false, true, || true), "cuda");

        // Verify CUDA probe is skipped when no_gpu=true and invoked when no_gpu=false.
        let mut probed = false;
        let (avail_off, devs_off) = probe_cuda_if_enabled(true, || {
            probed = true;
            (true, 2)
        });
        assert!(!probed, "CUDA probe must be skipped when no_gpu=true");
        assert_eq!((avail_off, devs_off), (false, 0));
        assert!(!resolve_use_cuda(true, true, 1));
        assert_eq!(
            cuda_status_label(true, false, 0),
            "Disabled via --no-gpu (CPU mode)"
        );

        let (avail_on, devs_on) = probe_cuda_if_enabled(false, || {
            probed = true;
            (true, 2)
        });
        assert!(probed, "CUDA probe must run when no_gpu=false");
        assert_eq!((avail_on, devs_on), (true, 2));
        assert!(resolve_use_cuda(false, avail_on, devs_on));
        assert!(!resolve_use_cuda(false, false, 1));
        assert!(!resolve_use_cuda(false, true, 0));
        assert_eq!(cuda_status_label(false, true, 2), "2 GPU(s) detected");
        assert_eq!(
            cuda_status_label(false, false, 0),
            "Not available (CPU mode)"
        );

        // Verify build_bench_config propagates no_gpu cleanly.
        assert!(!BenchConfig::default().no_gpu);
        let cfg_on = build_bench_config(1, 2, 16, Some("hi"), true, true);
        assert!(cfg_on.no_gpu);
        assert!(cfg_on.quiet);
        let cfg_off = build_bench_config(1, 2, 16, None, false, false);
        assert!(!cfg_off.no_gpu);

        // Verify run_with_no_gpu(..., true) is reachable end-to-end (fails on missing file, not panic).
        let missing = Path::new("/tmp/nonexistent_apr_bench_no_gpu_test.gguf");
        assert!(run_with_no_gpu(missing, 1, 1, 8, None, true, None, true, &[50.0], true).is_err());

        let sample = BenchResult {
            total_tokens: 64,
            total_time: Duration::from_secs(2),
            tokens_per_second: 32.0,
            time_to_first_token: Duration::from_millis(50),
            iteration_times: vec![Duration::from_secs(1), Duration::from_secs(1)],
            mean_time: Duration::from_secs(1),
            median_time: Duration::from_secs(1),
            std_dev: Duration::ZERO,
            passed: true,
        };
        let body = build_bench_json(Path::new("model.gguf"), &sample, &[50.0], true);
        assert_eq!(body["compute_class"], "cpu");
        assert_eq!(body["provenance"]["compute_class"], "cpu");
        assert_eq!(body["tokens_per_second"], 32.0);
    }

    /// The class must be one of the values the receipt schema admits. An
    /// unrecognised value is worse than a missing one: it reads as measured.
    #[test]
    fn compute_class_is_in_the_schema_vocabulary() {
        const ALLOWED: [&str; 5] = ["cpu", "cuda", "metal", "wgpu", "unknown"];
        assert!(
            ALLOWED.contains(&compute_class(false)),
            "compute_class must be one of {ALLOWED:?}"
        );
    }

    /// The provenance block must carry every field the schema requires, and
    /// must never assert a digest it did not compute.
    #[test]
    fn provenance_carries_the_required_fields() {
        let p = provenance_json(false);
        for key in [
            "binary_path",
            "binary_sha256",
            "resolution",
            "compute_class",
        ] {
            assert!(
                p.get(key).is_some(),
                "provenance is missing the required key {key}"
            );
        }
        // `reported_version` is recorded separately from `build_commit`
        // because #2384 is precisely the case where the two disagree.
        assert!(p.get("reported_version").is_some());
        assert!(p.get("build_commit").is_some());
    }

    /// A digest of real bytes, and `None` rather than a placeholder when the
    /// file is absent. A fabricated digest is the F12 class.
    #[test]
    fn file_sha256_digests_bytes_and_refuses_to_invent() {
        let dir = std::env::temp_dir().join("apr_parity001_sha");
        let _ = std::fs::create_dir_all(&dir);
        let f = dir.join("m.bin");
        std::fs::write(&f, b"abc").expect("write fixture");
        // sha256("abc") is a fixed, externally checkable constant.
        assert_eq!(
            file_sha256(&f).as_deref(),
            Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        );
        assert_eq!(
            file_sha256(&dir.join("does-not-exist.bin")),
            None,
            "a missing model must yield no digest — never a placeholder"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The file is hashed in chunks; the digest is still that of the whole.
    #[test]
    fn file_sha256_of_several_chunks_equals_the_digest_of_the_whole() {
        use sha2::{Digest, Sha256};
        let bytes: Vec<u8> = (0..2 * SHA256_CHUNK_BYTES + 4099)
            .map(|i| (i % 251) as u8)
            .collect();
        let f = std::env::temp_dir().join(format!("apr_sha_chunks_{}.bin", std::process::id()));
        std::fs::write(&f, &bytes).expect("write fixture");
        let got = file_sha256(&f);
        let _ = std::fs::remove_file(&f);
        assert_eq!(got, Some(format!("{:x}", Sha256::digest(&bytes))));
    }
}

/// #5254: this process's peak resident set (`VmHWM` in `/proc/self/status`),
/// in MiB. `None` where the kernel does not report it.
fn peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_vm_hwm_mb(&status)
}

/// The `VmHWM:` line of a `/proc/<pid>/status` body, kB to MiB.
fn parse_vm_hwm_mb(status: &str) -> Option<f64> {
    let kb: f64 = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))?
        .trim()
        .strip_suffix("kB")?
        .trim()
        .parse()
        .ok()?;
    Some(kb / 1024.0)
}

#[cfg(test)]
mod peak_rss_tests {
    use super::parse_vm_hwm_mb;

    #[test]
    fn vm_hwm_parses_kb_to_mib() {
        let status = "Name:\tapr\nVmPeak:\t 999 kB\nVmHWM:\t    2048 kB\nVmRSS:\t 1 kB\n";
        assert_eq!(parse_vm_hwm_mb(status), Some(2.0));
    }

    #[test]
    fn vm_hwm_absent_or_malformed_is_none() {
        assert_eq!(parse_vm_hwm_mb("Name:\tapr\nVmRSS:\t 1 kB\n"), None);
        assert_eq!(parse_vm_hwm_mb("VmHWM:\t 12 MB\n"), None);
        assert_eq!(parse_vm_hwm_mb("VmHWM:\t abc kB\n"), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn vm_hwm_of_this_process_is_positive() {
        assert!(super::peak_rss_mb().is_some_and(|mb| mb > 0.0));
    }
}

#[cfg(test)]
#[path = "bench_split_tests.rs"]
mod bench_split_tests;

#[cfg(test)]
#[path = "bench_fallback_tests.rs"]
mod bench_fallback_tests;

#[cfg(all(test, feature = "inference"))]
#[path = "bench_fail_closed_tests.rs"]
mod bench_fail_closed_tests;
