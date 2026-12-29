/// Run warmup iterations with progress display.
fn run_bench_warmup<F: FnMut()>(config: &BenchConfig, count: usize, mut f: F) {
    if !config.quiet {
        eprintln!("{}", "Running warmup...".yellow());
    }
    for i in 0..count {
        f();
        if !config.quiet {
            eprint!("  Warmup {}/{}\r", i + 1, count);
            std::io::Write::flush(&mut std::io::stderr()).ok();
        }
    }
    if !config.quiet {
        eprintln!("  Warmup complete        ");
        eprintln!();
    }
}

/// Print benchmark progress for a single iteration.
fn print_bench_progress(config: &BenchConfig, i: usize, tokens: usize, time: Duration) {
    if !config.quiet {
        eprint!(
            "  Iteration {}/{}: {} tokens in {:.2}s\r",
            i + 1,
            config.iterations,
            tokens,
            time.as_secs_f32()
        );
        std::io::Write::flush(&mut std::io::stderr()).ok();
    }
}

fn print_results(result: &BenchResult) {
    output::section("Results");
    println!();

    // Throughput (the key metric)
    let throughput_str = format!("{:.1} tok/s", result.tokens_per_second);
    if result.passed {
        println!(
            "{} {} {}",
            "Throughput:".white().bold(),
            throughput_str.green().bold(),
            "(PASS: >= 10 tok/s)".green()
        );
    } else {
        println!(
            "{} {} {}",
            "Throughput:".white().bold(),
            throughput_str.red().bold(),
            "(FAIL: < 10 tok/s)".red()
        );
    }

    println!();
    output::kv("Total tokens", result.total_tokens);
    output::kv(
        "Total time",
        format!("{:.2}s", result.total_time.as_secs_f32()),
    );
    output::kv(
        "Time to first token",
        format!("{:.0}ms", result.time_to_first_token.as_secs_f64() * 1000.0),
    );
    println!();
    output::kv(
        "Mean iteration time",
        format!("{:.2}s", result.mean_time.as_secs_f32()),
    );
    output::kv(
        "Median iteration time",
        format!("{:.2}s", result.median_time.as_secs_f32()),
    );
    output::kv(
        "Std deviation",
        format!("{:.0}ms", result.std_dev.as_secs_f64() * 1000.0),
    );
    println!();

    // Performance grade (Dean & Ghemawat 2025 style)
    let grade = if result.tokens_per_second >= 100.0 {
        "A+ (Excellent)".green()
    } else if result.tokens_per_second >= 50.0 {
        "A (Very Good)".green()
    } else if result.tokens_per_second >= 20.0 {
        "B (Good)".blue()
    } else if result.tokens_per_second >= 10.0 {
        "C (Acceptable)".yellow()
    } else {
        "F (Below Threshold)".red()
    };
    output::kv("Performance Grade", grade);
}

fn print_results_with_backend(result: &BenchResult, backend: &ExecutedBackend) {
    print_results(result);
    output::kv("Compute class", format_backend_line(backend));
}

/// Run a CUDA closure, falling back to CPU on error and returning the truthful backend.
#[allow(dead_code)]
fn dispatch_cuda_with_fallback<T, E: std::fmt::Display>(
    run_cuda: impl FnOnce() -> std::result::Result<T, E>,
    on_fallback: impl FnOnce(&E),
    run_cpu: impl FnOnce() -> Result<T>,
) -> Result<(T, ExecutedBackend)> {
    match run_cuda() {
        Ok(res) => Ok((res, ExecutedBackend::cuda())),
        Err(e) => {
            on_fallback(&e);
            Ok((run_cpu()?, ExecutedBackend::cuda_fallback(e.to_string())))
        }
    }
}

#[cfg(feature = "inference")]
fn cpu_backend_for(use_cuda: bool) -> ExecutedBackend {
    ExecutedBackend::cpu_or_fallback(use_cuda, "cuda feature not enabled")
}

#[cfg(all(test, feature = "inference"))]
fn run_realizar_benchmark(path: &Path, config: &BenchConfig) -> Result<BenchResult> {
    Ok(run_realizar_benchmark_with_split(path, config)?.0)
}

/// Realizar-based benchmark for model inference
///
/// Supports all formats: GGUF, APR, and SafeTensors.
/// Automatically uses CUDA GPU acceleration when available for GGUF.
#[cfg(feature = "inference")]
fn run_realizar_benchmark_with_split(
    path: &Path,
    config: &BenchConfig,
) -> Result<(
    BenchResult,
    ExecutedBackend,
    Option<crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics>,
)> {
    use realizar::format::{detect_format, ModelFormat};

    // Read first 8 bytes for format detection
    let header_bytes = crate::commands::model_header::read_prefix(path, 8)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to read model: {e}")))?;

    // Detect format
    let format = detect_format(&header_bytes[..8.min(header_bytes.len())])
        .map_err(|e| CliError::ValidationFailed(format!("Failed to detect format: {e}")))?;

    if !config.quiet {
        eprintln!("{} {}", "Format:".cyan().bold(), format.to_string().green());
    }

    // Check CUDA availability (skipped when --no-gpu is set)
    #[cfg(feature = "cuda")]
    let (cuda_available, cuda_devices) = probe_cuda_if_enabled(config.no_gpu, || {
        use realizar::cuda::CudaExecutor;
        (CudaExecutor::is_available(), CudaExecutor::num_devices())
    });
    #[cfg(not(feature = "cuda"))]
    let (cuda_available, cuda_devices) = probe_cuda_if_enabled(config.no_gpu, || (false, 0usize));

    if !config.quiet {
        let status = cuda_status_label(config.no_gpu, cuda_available, cuda_devices);
        if !config.no_gpu && cuda_available && cuda_devices > 0 {
            eprintln!("{} {}", "CUDA:".cyan().bold(), status.green());
        } else {
            eprintln!("{} {}", "CUDA:".cyan().bold(), status.yellow());
        }
    }

    // Route to format-specific benchmark
    // GH-192: All formats now support CUDA acceleration
    let use_cuda = resolve_use_cuda(config.no_gpu, cuda_available, cuda_devices);
    let tracer = TracerImpl::new_local();
    match format {
        ModelFormat::Gguf => {
            if crate::commands::qwen4_run::is_qwen4_gguf_path(path) {
                let (res, split) = run_qwen4_benchmark(path, config, Instant::now(), &tracer)?;
                let b = ExecutedBackend::cpu_or_fallback(use_cuda, "qwen4exp is CPU-only");
                return Ok((res, b, split));
            }
            run_gguf_benchmark(path, config, use_cuda, &tracer).map(|(r, b)| (r, b, None))
        }
        ModelFormat::Apr => {
            run_apr_benchmark(path, config, use_cuda, &tracer).map(|(r, b)| (r, b, None))
        }
        ModelFormat::SafeTensors => {
            run_safetensors_benchmark(path, config, use_cuda, &tracer).map(|(r, b)| (r, b, None))
        }
    }
}

/// GGUF format benchmark (supports GPU acceleration)
/// #9100 / Q4-VERB-05: bench a `qwen4exp` split/single GGUF with split prefill (`pp`) vs decode (`tg`) timing.
#[cfg(feature = "inference")]
fn run_qwen4_benchmark(
    path: &Path,
    config: &BenchConfig,
    start: Instant,
    tracer: &TracerImpl,
) -> Result<(
    BenchResult,
    Option<crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics>,
)> {
    use crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics;
    let mut session = crate::commands::qwen4_run::Qwen4CpuSession::open(path)?;
    bench_log_ready(config, start.elapsed(), " (qwen4exp CPU split-GGUF)");
    let max_toks = config.max_tokens.min(128);
    bench_log(config, &"Running warmup...".yellow().to_string());
    for i in 0..config.warmup {
        let _ = session.generate_timed(&config.prompt, max_toks)?;
        bench_log_iter(config, i, Duration::ZERO, None);
    }
    bench_log_done(config);
    bench_log(config, &"Running benchmark...".yellow().to_string());
    let mut iteration_times = Vec::with_capacity(config.iterations);
    let mut splits = Vec::with_capacity(config.iterations);
    let mut total_tokens = 0usize;
    let budget_us = config.max_tokens as u64 * 100_000;
    for i in 0..config.iterations {
        let t0 = Instant::now();
        let traced = tracer.trace("bench_qwen4_iter", budget_us, || {
            session.generate_timed(&config.prompt, max_toks)
        });
        let (tokens, split) = traced.result?;
        let elapsed = t0.elapsed();
        iteration_times.push(elapsed);
        total_tokens += tokens.len();
        splits.push(split);
        bench_log_iter(config, i, elapsed, Some(tokens.len()));
    }
    bench_log_done(config);
    let (first_token_time, pooled) = Qwen4BenchMetrics::pool_splits(&splits)
        .map_err(|e| CliError::ValidationFailed(e.to_string()))?;
    Ok((
        calculate_benchmark_stats(iteration_times, total_tokens, first_token_time, config)?,
        pooled,
    ))
}

#[cfg(feature = "inference")]
fn run_gguf_benchmark(
    path: &Path,
    config: &BenchConfig,
    use_cuda: bool,
    tracer: &TracerImpl,
) -> Result<(BenchResult, ExecutedBackend)> {
    use realizar::gguf::{GGUFModel, QuantizedGenerateConfig};

    if !config.quiet {
        eprintln!("{}", "Loading GGUF model...".yellow());
    }
    let start = Instant::now();

    // #9100: route qwen4exp split/single GGUFs through Qwen4SplitReader before the parse below.
    if crate::commands::qwen4_run::is_qwen4_gguf_path(path) {
        let res = run_qwen4_benchmark(path, config, start, tracer)?.0;
        let b = ExecutedBackend::cpu_or_fallback(use_cuda, "qwen4exp is CPU-only");
        return Ok((res, b));
    }

    // Parse the header for tokenization. The runs below load the weights themselves, so the
    // file is mapped here only for the parse: a copy of it on the heap would sit beside the
    // model for the whole timed run.
    let gguf = {
        let map = aprender::bundle::MappedFile::open(path)
            .map_err(|e| CliError::ValidationFailed(format!("Failed to read model: {e}")))?;
        GGUFModel::from_bytes(map.as_slice())
            .map_err(|e| CliError::ValidationFailed(format!("Failed to parse GGUF: {e}")))?
    };

    // Tokenize prompt
    let bos = aprender::demo::SpecialTokens::qwen2().bos_id;
    let prompt_tokens: Vec<u32> = gguf
        .encode(&config.prompt)
        .unwrap_or_else(|| vec![bos, 9707, 11, 358, 1079, 264, 11761, 18328, 13, 9842]);

    // #4270: a Qwen3.5 hybrid is timed through the one engine. The dense and MoE
    // paths below build their own models, which have no Gated DeltaNet layers.
    if realizar::gguf::hybrid_forward_handles(gguf.architecture().unwrap_or_default()) {
        let mapped = realizar::gguf::MappedGGUFModel::from_path(path)
            .map_err(|e| CliError::ValidationFailed(format!("Failed to mmap model: {e}")))?;
        let gen_config = QuantizedGenerateConfig {
            max_tokens: config.max_tokens.min(128),
            temperature: 0.0,
            top_k: 1,
            ..Default::default()
        };
        return run_qwen35_session_benchmark(
            &mapped,
            &prompt_tokens,
            &gen_config,
            config,
            use_cuda,
            start,
            tracer,
        );
    }

    // #1749: MoE dispatch — Qwen3-Coder-30B-A3B + other MoE GGUFs have
    // 3D `*_exps` tensors and no 2D dense FFN tensors. The dense
    // `forward_single_with_cache` path used by `generate_with_cache`
    // panics in `matmul_fused.rs:211` on these. Route MoE models to the
    // MoE-aware bench helpers in `bench_moe.rs` which call
    // `forward_qwen3_moe[_cuda]` autoregressively.
    if is_moe_gguf(&gguf) {
        if !config.quiet {
            eprintln!(
                "{} MoE detected (expert_count={}, top-k={}) — routing through forward_qwen3_moe",
                "Bench mode:".cyan().bold(),
                gguf.expert_count().unwrap_or(0),
                gguf.expert_used_count().unwrap_or(0)
            );
        }
        return run_gguf_moe_benchmark(path, config, use_cuda, &prompt_tokens, tracer);
    }

    let gen_config = QuantizedGenerateConfig {
        max_tokens: config.max_tokens.min(128),
        temperature: 0.0,
        top_k: 1,
        ..Default::default()
    };

    #[cfg(feature = "cuda")]
    if use_cuda {
        let on_fb = |e: &CliError| {
            if !config.quiet {
                eprintln!(
                    "{}",
                    format!("CUDA init failed, falling back to CPU: {e}").yellow()
                );
            }
        };
        return dispatch_cuda_with_fallback(
            || {
                run_cuda_benchmark(
                    &gguf,
                    &prompt_tokens,
                    &gen_config,
                    config,
                    start,
                    path,
                    tracer,
                )
            },
            on_fb,
            || {
                run_cpu_benchmark(
                    &prompt_tokens,
                    &gen_config,
                    config,
                    Instant::now(),
                    path,
                    tracer,
                )
            },
        );
    }
    let res = run_cpu_benchmark(&prompt_tokens, &gen_config, config, start, path, tracer)?;
    Ok((res, cpu_backend_for(use_cuda)))
}

/// Resolve prompt tokens from APR model's tokenizer, with fallbacks.
#[cfg(feature = "inference")]
fn resolve_apr_prompt_tokens(path: &Path, prompt: &str) -> Vec<u32> {
    use realizar::apr::AprV2Model;

    if let Some(tokenizer) = realizar::safetensors::find_sibling_file(path, "tokenizer.json")
        .and_then(|tp| AprV2Model::load_tokenizer_from_path(&tp))
    {
        tokenizer.encode(prompt)
    } else if let Some((vocab, _, _)) = AprV2Model::load_tokenizer_from_sibling(path) {
        let token_to_id: std::collections::HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        prompt
            .split_whitespace()
            .filter_map(|w| token_to_id.get(w).copied())
            .collect()
    } else {
        vec![1, 2, 3, 4, 5]
    }
}

/// Run a fail-closed token-generation measurement loop for any benchmark backend.
///
/// Any generation error aborts immediately instead of silently substituting empty
/// outputs or fabricating forward-pass token counts.
#[cfg(feature = "inference")]
fn measure_generate_loop<E: std::fmt::Display>(
    format_label: &str,
    prompt_len: usize,
    config: &BenchConfig,
    tracer: &TracerImpl,
    trace_name: &str,
    mut step: impl FnMut() -> std::result::Result<Vec<u32>, E>,
    mut on_iter: impl FnMut(usize, usize, Duration),
) -> Result<(Vec<Duration>, usize, Duration)> {
    let mut iteration_times = Vec::with_capacity(config.iterations);
    let mut total_tokens = 0usize;
    let mut first_token_time = Duration::ZERO;
    let budget_us = config.max_tokens as u64 * 100_000;

    for i in 0..config.iterations {
        let traced = tracer.trace(trace_name, budget_us, &mut step);
        let output = traced.result.map_err(|e| {
            CliError::ValidationFailed(format!(
                "{format_label} generation failed on iteration {i}: {e}"
            ))
        })?;
        let tokens_generated = output.len().saturating_sub(prompt_len);
        let iter_time = Duration::from_micros(traced.duration_us);
        iteration_times.push(iter_time);
        total_tokens += tokens_generated;
        if i == 0 {
            first_token_time =
                Duration::from_secs_f64(iter_time.as_secs_f64() / tokens_generated.max(1) as f64);
        }
        on_iter(i, tokens_generated, iter_time);
    }

    Ok((iteration_times, total_tokens, first_token_time))
}

/// Run a fail-closed forward-pass measurement loop (e.g. SafeTensors CPU).
///
/// Any forward error aborts immediately instead of reporting full prompt tokens and exit 0.
#[cfg(feature = "inference")]
fn measure_forward_loop<T, E: std::fmt::Display>(
    format_label: &str,
    prompt_len: usize,
    config: &BenchConfig,
    tracer: &TracerImpl,
    trace_name: &str,
    mut step: impl FnMut() -> std::result::Result<T, E>,
    mut on_iter: impl FnMut(usize, Duration),
) -> Result<(Vec<Duration>, usize, Duration)> {
    let mut iteration_times = Vec::with_capacity(config.iterations);
    let budget_us = config.max_tokens as u64 * 100_000;

    for i in 0..config.iterations {
        let traced = tracer.trace(trace_name, budget_us, &mut step);
        traced.result.map_err(|e| {
            CliError::ValidationFailed(format!(
                "{format_label} forward failed on iteration {i}: {e}"
            ))
        })?;
        let iter_time = Duration::from_micros(traced.duration_us);
        iteration_times.push(iter_time);
        on_iter(i, iter_time);
    }
    let first_token_time = iteration_times.first().copied().unwrap_or(Duration::ZERO);
    Ok((
        iteration_times,
        config.iterations * prompt_len,
        first_token_time,
    ))
}

/// Try CUDA benchmark, returning None if GPU produced 0 tokens (extracted to reduce complexity).
#[cfg_attr(coverage_nightly, coverage(off))]
#[cfg(all(feature = "inference", feature = "cuda"))]
fn try_cuda_benchmark(
    path: &Path,
    config: &BenchConfig,
    tracer: &TracerImpl,
) -> Result<Option<BenchResult>> {
    let result = run_apr_cuda_benchmark(path, config, tracer)?;
    if result.total_tokens > 0 {
        return Ok(Some(result));
    }
    if !config.quiet {
        eprintln!(
            "{}",
            "GPU generated 0 tokens, falling back to CPU...".yellow()
        );
    }
    Ok(None)
}

/// APR format benchmark
/// GH-192: Now supports CUDA GPU acceleration and uses KV cache for O(n) generation
#[cfg(feature = "inference")]
fn run_apr_benchmark(
    path: &Path,
    config: &BenchConfig,
    use_cuda: bool,
    tracer: &TracerImpl,
) -> Result<(BenchResult, ExecutedBackend)> {
    use realizar::apr_transformer::{AprTransformer, GenerateConfig};

    #[allow(unused_mut)]
    let mut backend = cpu_backend_for(use_cuda);
    #[cfg(feature = "cuda")]
    if use_cuda {
        if let Some(result) = try_cuda_benchmark(path, config, tracer)? {
            return Ok((result, ExecutedBackend::cuda()));
        }
        backend = ExecutedBackend::cuda_fallback("GPU generated 0 tokens");
    }

    if !config.quiet {
        eprintln!("{}", "Loading APR model (CPU)...".yellow());
    }
    let start = Instant::now();

    let transformer = AprTransformer::from_apr_file(path)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to load APR: {e}")))?;

    let load_time = start.elapsed();
    if !config.quiet {
        eprintln!(
            "{} in {:.2}s",
            "Model ready".green(),
            load_time.as_secs_f32()
        );
        eprintln!();
    }

    let prompt_tokens = resolve_apr_prompt_tokens(path, &config.prompt);

    let gen_config = GenerateConfig {
        max_tokens: config.max_tokens.min(32),
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        // #3760: the sampler draws now; no seed is plumbed from this caller.
        seed: realizar::apr_transformer::DEFAULT_SEED,
        repetition_penalty: 1.0,
        trace: false,
        stop_tokens: vec![],
        cancel: realizar::generate::CancelToken::never(),
    };

    // Warmup (untraced)
    run_bench_warmup(config, config.warmup, || {
        let _ = transformer.generate_with_cache(&prompt_tokens, &gen_config);
    });

    let (iteration_times, total_tokens, first_token_time) =
        run_apr_measurement(&transformer, &prompt_tokens, &gen_config, config, tracer)?;

    let result =
        calculate_benchmark_stats(iteration_times, total_tokens, first_token_time, config)?;
    Ok((result, backend))
}

/// Run the measurement phase of APR benchmark, collecting timing and token data.
#[cfg(feature = "inference")]
fn run_apr_measurement(
    transformer: &realizar::apr_transformer::AprTransformer,
    prompt_tokens: &[u32],
    gen_config: &realizar::apr_transformer::GenerateConfig,
    config: &BenchConfig,
    tracer: &TracerImpl,
) -> Result<(Vec<Duration>, usize, Duration)> {
    if !config.quiet {
        eprintln!("{}", "Running benchmark...".yellow());
    }
    let (iteration_times, total_tokens, first_token_time) = measure_generate_loop(
        "APR CPU",
        prompt_tokens.len(),
        config,
        tracer,
        "bench_apr_iter",
        || transformer.generate_with_cache(prompt_tokens, gen_config),
        |i, tokens_generated, iter_time| {
            print_bench_progress(config, i, tokens_generated, iter_time)
        },
    )?;
    if !config.quiet {
        eprintln!();
        eprintln!();
    }

    Ok((iteration_times, total_tokens, first_token_time))
}

/// APR format CUDA benchmark using fused Q4K kernels (GH-87)
///
/// F-KERNEL-DISPATCH-001: Uses OwnedQuantizedModelCuda (fused Q4K/Q6K GEMV)
/// instead of AprV2ModelCuda (generic transformer). The two paths differ by
/// orders of magnitude, but no rate literal belongs here: a number in a comment
/// is a claim no measurement resolves, and these were never re-measured after
/// the kernels changed. `apr bench` reports the rate for the build in hand.
/// Loading path: MappedAprModel → OwnedQuantizedModel::from_apr() → OwnedQuantizedModelCuda.
#[cfg_attr(coverage_nightly, coverage(off))]
#[cfg(all(feature = "inference", feature = "cuda"))]
fn run_apr_cuda_benchmark(
    path: &Path,
    config: &BenchConfig,
    tracer: &TracerImpl,
) -> Result<BenchResult> {
    use realizar::apr::{AprV2Model, MappedAprModel};
    use realizar::gguf::{OwnedQuantizedModel, OwnedQuantizedModelCuda, QuantizedGenerateConfig};

    if !config.quiet {
        eprintln!(
            "{}",
            "Loading APR model (GPU, fused Q4K kernels)...".yellow()
        );
    }
    let start = Instant::now();

    // GH-87: Load via MappedAprModel -> OwnedQuantizedModel for fused kernel path
    let mapped = MappedAprModel::from_path(path)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to map APR: {e}")))?;

    let tensor_count = mapped.tensors.len();

    // Use embedded tokenizer if available, else fall back to sibling/default
    let prompt_tokens: Vec<u32> = {
        let cpu_model = AprV2Model::load(path).map_err(|e| {
            CliError::ValidationFailed(format!("Failed to load APR for tokenizer: {e}"))
        })?;
        if let Some(tokenizer) = cpu_model.load_embedded_bpe_tokenizer() {
            tokenizer.encode(&config.prompt)
        } else {
            resolve_apr_prompt_tokens(path, &config.prompt)
        }
    };

    let model = OwnedQuantizedModel::from_apr(&mapped).map_err(|e| {
        CliError::ValidationFailed(format!("Failed to create quantized model from APR: {e}"))
    })?;

    let mut cuda_model = OwnedQuantizedModelCuda::new(model, 0)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to init CUDA: {e}")))?;

    let gen_config = QuantizedGenerateConfig {
        max_tokens: config.max_tokens.min(128),
        temperature: 0.0,
        top_k: 1,
        ..Default::default()
    };

    let load_time = start.elapsed();
    if !config.quiet {
        eprintln!(
            "{} in {:.2}s ({} tensors, GPU device 0, fused Q4K kernels)",
            "Model ready".green(),
            load_time.as_secs_f32(),
            tensor_count
        );
        eprintln!();
    }

    // Warmup (untraced)
    run_bench_warmup(config, config.warmup, || {
        let _ = cuda_model.generate_gpu_resident(&prompt_tokens, &gen_config);
    });

    // Measurement
    if !config.quiet {
        eprintln!("{}", "Running benchmark (GPU)...".yellow());
    }
    let (iteration_times, total_tokens, first_token_time) = measure_generate_loop(
        "APR GPU",
        prompt_tokens.len(),
        config,
        tracer,
        "bench_apr_gpu_iter",
        || cuda_model.generate_gpu_resident(&prompt_tokens, &gen_config),
        |i, tokens_generated, iter_time| {
            print_bench_progress(config, i, tokens_generated, iter_time)
        },
    )?;
    if !config.quiet {
        eprintln!();
        eprintln!();
    }

    calculate_benchmark_stats(iteration_times, total_tokens, first_token_time, config)
}
