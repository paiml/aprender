/// Download sharded model files from HuggingFace (GH-127)
///
/// Parses the index.json to get list of shard files and downloads each one.
/// Returns path to the index file which can be used to locate all shards.
fn download_sharded_model(cache_dir: &Path, index_path: &Path, base_url: &str) -> Result<PathBuf> {
    // Read and parse index file
    let index_content = std::fs::read_to_string(index_path)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to read index file: {e}")))?;

    // Parse weight_map to get unique shard filenames
    // Format: {"metadata": {...}, "weight_map": {"tensor.name": "model-00001-of-00006.safetensors", ...}}
    let shard_files: HashSet<String> = extract_shard_files(&index_content);

    if shard_files.is_empty() {
        return Err(CliError::ValidationFailed(
            "Sharded model index contains no shard files".to_string(),
        ));
    }

    let total_shards = shard_files.len();
    eprintln!("  Found {} shard files to download", total_shards);

    // Download each shard
    for (i, shard_file) in shard_files.iter().enumerate() {
        let shard_url = format!("{base_url}/{shard_file}");
        let shard_path = cache_dir.join(shard_file);

        // Skip if already cached
        if shard_path.exists() {
            eprintln!("  [{}/{}] {} (cached)", i + 1, total_shards, shard_file);
            continue;
        }

        eprintln!(
            "  [{}/{}] Downloading {}...",
            i + 1,
            total_shards,
            shard_file
        );
        download_file(&shard_url, &shard_path)?;
    }

    // Return path to index file (caller uses this to locate shards)
    Ok(index_path.to_path_buf())
}

/// Find the content of a brace-delimited section, handling nesting.
fn find_brace_content(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let content = &text[start + 1..];
    let mut depth = 1usize;
    for (i, c) in content.char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth == 1 => return Some(&content[..i]),
            '}' => depth -= 1,
            _ => {}
        }
    }
    None
}

/// Extract a shard filename from a "key": "value" pair.
fn extract_shard_filename(kv_pair: &str) -> Option<String> {
    let colon_pos = kv_pair.rfind(':')?;
    let value = kv_pair[colon_pos + 1..].trim();
    let filename = value.trim_matches(|c: char| c == '"' || c.is_whitespace());
    if filename.ends_with(".safetensors")
        && !filename.is_empty()
        && !filename.contains('/')
        && !filename.contains('\\')
        && !filename.contains("..")
    {
        Some(filename.to_string())
    } else {
        None
    }
}

/// Extract unique shard filenames from index.json weight_map
fn extract_shard_files(json: &str) -> HashSet<String> {
    let Some(weight_map_start) = json.find("\"weight_map\"") else {
        return HashSet::new();
    };
    let Some(entries) = find_brace_content(&json[weight_map_start..]) else {
        return HashSet::new();
    };
    entries
        .split(',')
        .filter_map(extract_shard_filename)
        .collect()
}

/// Download model from arbitrary URL
///
/// Caches to ~/.apr/cache/url/<hash>/<filename>
fn download_url_model(url: &str) -> Result<PathBuf> {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    // Hash URL for cache directory
    let mut hasher = DefaultHasher::new();
    url.hash(&mut hasher);
    let url_hash = format!("{:016x}", hasher.finish());

    // Extract filename from URL or use default
    let filename = url
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty() && s.contains('.'))
        .unwrap_or("model.safetensors");

    let cache_dir = dirs::home_dir()
        .ok_or_else(|| CliError::ValidationFailed("Cannot find home directory".to_string()))?
        .join(".apr")
        .join("cache")
        .join("url")
        .join(&url_hash);

    std::fs::create_dir_all(&cache_dir)?;

    let model_path = cache_dir.join(filename);

    // Download model
    eprintln!("  Downloading {}...", filename);
    download_file(url, &model_path)?;

    eprintln!("{}", "  Download complete!".green());

    Ok(model_path)
}

/// Download a file from URL to local path
fn download_file(url: &str, path: &Path) -> Result<()> {
    use std::io::Write;

    // Use ureq for simple HTTP requests (already a dependency via hf-hub)
    let response = ureq::get(url)
        .call()
        .map_err(|e| CliError::ValidationFailed(format!("Download failed ({url}): {e}")))?;

    if response.status().as_u16() != 200 {
        return Err(CliError::ValidationFailed(format!(
            "Download failed with status {}: {}",
            response.status().as_u16(),
            url
        )));
    }

    let mut file = std::fs::File::create(path)?;
    let mut reader = response.into_body().into_reader();
    std::io::copy(&mut reader, &mut file)?;

    Ok(())
}

/// Find model file in directory
#[allow(clippy::unnecessary_wraps)] // Consistent with error-returning callers
fn find_model_in_dir(dir: &Path) -> Result<PathBuf> {
    for ext in &["apr", "safetensors", "gguf"] {
        let pattern = dir.join(format!("*.{ext}"));
        if let Some(path) = glob_first(&pattern) {
            return Ok(path);
        }
    }
    // Return directory itself if no model found
    Ok(dir.to_path_buf())
}

/// Get first match from glob pattern
fn glob_first(pattern: &Path) -> Option<PathBuf> {
    glob::glob(pattern.to_str()?).ok()?.next()?.ok()
}

/// Inference output with text and metrics
/// BUG-RUN-001 FIX: Return actual token count from inference engine
/// GH-250: Enhanced with tok_per_sec and used_gpu for JSON output
pub(crate) struct InferenceOutput {
    pub(crate) text: String,
    pub(crate) tokens_generated: Option<usize>,
    pub(crate) inference_ms: Option<f64>,
    pub(crate) tok_per_sec: Option<f64>,
    pub(crate) used_gpu: Option<bool>,
    /// #3826: whether a GPU backend was ATTEMPTED, whatever the outcome.
    pub(crate) gpu_attempted: Option<bool>,
    /// GH-250: Generated token IDs for parity checking
    pub(crate) generated_tokens: Option<Vec<u32>>,
    /// Decoded text for each entry of `generated_tokens`, in the same order.
    ///
    /// Populated only when `--stream` asked for it (see
    /// [`decode_token_pieces`]) — every other mode renders the whole `text`.
    pub(crate) token_texts: Option<Vec<String>>,
    /// Prompt and completion counts plus the finish reason (#3718).
    pub(crate) usage: RunUsage,
    /// #4026: see `RunResult::logprobs`.
    pub(crate) logprobs: Option<serde_json::Value>,
    /// #3793: the refusal a constrained output earned after it was produced.
    pub(crate) constraint_refusal: Option<crate::error::ConstraintRefusal>,
}

/// Execute inference on model
/// BUG-RUN-001 FIX: Now returns InferenceOutput with actual token count
fn execute_inference(
    model_path: &Path,
    input_path: Option<&PathBuf>,
    options: &RunOptions,
) -> Result<InferenceOutput> {
    // Check model file size for mmap decision
    let metadata = std::fs::metadata(model_path)?;
    let use_mmap = metadata.len() > 50 * 1024 * 1024; // 50MB threshold

    // F-UX-26: Only show mmap info in verbose mode (NOISY-GUARD)
    if use_mmap && options.verbose {
        eprintln!(
            "{}",
            format!("Using mmap for {}MB model", metadata.len() / 1024 / 1024).dimmed()
        );
    }

    // Try realizar inference if feature enabled
    #[cfg(feature = "inference")]
    {
        return execute_with_realizar(model_path, input_path, options, use_mmap);
    }

    // Fallback: placeholder when realizar not available
    #[cfg(not(feature = "inference"))]
    {
        // #3793: no engine here to mask with, so a constraint is refused by name, never
        // dropped for the placeholder below.
        if options.constraint.is_set() {
            return Err(CliError::ConstraintRefused(
                crate::error::ConstraintRefusal {
                    kind: "StructuredOutputNotCompiled",
                    message: "StructuredOutputNotCompiled: this build has no `inference` \
                              feature, so a schema or grammar cannot be enforced (refused \
                              rather than ignored)"
                        .to_string(),
                    removed_by: Some("build apr with the `inference` feature".to_string()),
                    finish_reason: None,
                },
            ));
        }
        let input_desc =
            input_path.map_or_else(|| "stdin".to_string(), |p| p.display().to_string());

        Ok(InferenceOutput {
            logprobs: None,
            text: format!(
                "[Inference requires --features inference]\nModel: {}\nInput: {}\nFormat: {}\nGPU: {}",
                model_path.display(),
                input_desc,
                options.output_format,
                if options.no_gpu { "disabled" } else { "auto" }
            ),
            tokens_generated: None,
            inference_ms: None,
            tok_per_sec: None,
            used_gpu: None,
            gpu_attempted: None,
            generated_tokens: None,
            token_texts: None,
            usage: RunUsage::default(),
            constraint_refusal: None,
        })
    }
}

/// Decode each generated token id to its own text piece, using the model's own
/// tokenizer.
///
/// # Why
///
/// `apr run --stream` emitted one NDJSON event per token whose `text` field was
/// **always** the empty string — the token ids were right (the terminal `final`
/// event decoded them into the full reply) but the per-token decode was simply
/// never done. A consumer rendering `text` as events arrive saw nothing at all
/// until the run finished, which is the entire point of the flag.
///
/// Single-token decode is the same thing the HTTP streaming path does
/// (`decode_token(&tokenizer, token_id, clean)` in the SSE handler), so a
/// `--stream` consumer and an SSE consumer see the same pieces. A multi-byte
/// character split across two tokens decodes to a replacement char in the piece
/// that carries only part of it; the `final` event always carries the
/// authoritative full text.
///
/// Returns `None` when no tokenizer can be resolved for the model — the caller
/// then leaves `text` empty rather than inventing pieces.
#[cfg(feature = "inference")]
fn decode_token_pieces(model_path: &Path, ids: &[u32]) -> Option<Vec<String>> {
    if ids.is_empty() {
        return Some(Vec::new());
    }

    // GGUF carries its vocabulary inside the file.
    if let Ok(mapped) = realizar::gguf::MappedGGUFModel::from_path(model_path) {
        return Some(ids.iter().map(|&id| mapped.model.decode(&[id])).collect());
    }

    // APR / SafeTensors: sibling tokenizer.json (hash-prefixed or plain).
    if let Some(tok) = realizar::apr::AprV2Model::load_tokenizer(model_path) {
        return Some(ids.iter().map(|&id| tok.decode(&[id])).collect());
    }

    None
}

/// Map a realizar inference failure onto `CliError::InferenceFailed`.
///
/// #2403: the variant already renders as `"Inference failed: {0}"`
/// (`error.rs:45`), so wrapping the payload in another `"Inference failed: "`
/// printed the context twice — `apr run` on an unsupported architecture
/// emitted `error: Inference failed: Inference failed: Format error: ...`,
/// which is what MCP clients relayed verbatim. The payload must carry the
/// underlying diagnosis only.
#[cfg(feature = "inference")]
pub(crate) fn inference_error<E: std::fmt::Display>(e: E) -> CliError {
    CliError::InferenceFailed(e.to_string())
}

/// The realizar config `apr run` builds from its options (#3743).
///
/// The prompt is the `--prompt`/positional text or the `-i` file's contents, verbatim;
/// whether the model's chat template applies travels as `force_chat_template`, never
/// as a pre-wrapped prompt (#3672). Split out so the three spellings of a chat prompt
/// can be checked to reach realizar identically.
#[cfg(feature = "inference")]
pub(crate) fn realizar_config(
    model_path: &Path,
    input_path: Option<&PathBuf>,
    options: &RunOptions,
) -> Result<realizar::InferenceConfig> {
    use realizar::InferenceConfig;

    // Get prompt from options or input file
    let prompt = if let Some(ref p) = options.prompt {
        Some(p.clone())
    } else if let Some(path) = input_path {
        Some(std::fs::read_to_string(path)?)
    } else {
        None
    };

    // #3793: --json-schema / --grammar, read and checked before the model loads
    let request = crate::commands::constrained_run::constraint_request(&options.constraint)?;

    // Build inference config
    let mut config = InferenceConfig::new(model_path);
    if let Some(ref r) = request {
        config = config.with_constraint(r.clone());
    }
    if let Some(ref p) = prompt {
        config = config.with_prompt(p);
    }
    config = config
        .with_max_tokens(options.max_tokens)
        .with_verbose(options.verbose) // NOISY-GUARD F-UX-27: explicit --verbose flag
        // PMAT-823: forward ALL sampling flags. Previously only max_tokens was
        // forwarded, so `apr run --temperature/--top-k/--top-p/--seed/
        // --repeat-penalty/--repeat-last-n` were silently no-ops (the config
        // defaulted to greedy argmax: temperature 0.0, top_k 1).
        .with_temperature(options.temperature)
        .with_top_k(options.top_k)
        .with_top_p(options.top_p)
        .with_seed(options.seed)
        .with_repeat_penalty(options.repeat_penalty)
        .with_repeat_last_n(options.repeat_last_n)
        .with_force_chat_template(options.chat_template)
        .with_thinking(options.thinking)
        .with_logprobs_top_k(options.logprobs_top_k);

    if options.no_gpu {
        config = config.without_gpu();
    }

    // #3757: the wgpu fallback is attempted only on an explicit accelerator
    // request, so the bare `apr run model.gguf` no longer pays a 1.7 GB F32
    // dequant for a backend that fails its own cpu-parity gate.
    config = config.with_accel_forced(options.accel_forced);

    if options.trace {
        config = config.with_trace(true);
    }

    // Pass trace output path if specified (PMAT-SHOWCASE-METHODOLOGY-001)
    if let Some(ref trace_path) = options.trace_output {
        config = config.with_trace_output(trace_path);
    }
    Ok(config)
}

/// Execute inference using realizar engine
///
/// Per spec APR-CLI-DELEGATE-001: All inference delegates to realizar's
/// high-level API. This eliminates ~1500 lines of duplicated code.
/// BUG-RUN-001 FIX: Now returns InferenceOutput with actual token count
#[cfg(feature = "inference")]
pub(crate) fn build_qwen4_inference_output(
    tokens: Vec<u32>,
    text: String,
    prompt_n: usize,
    ms: f64,
    used_gpu: bool,
    accel_forced: bool,
) -> InferenceOutput {
    let tok_len = tokens.len();
    let tok_s = (ms > 0.0)
        .then(|| tok_len as f64 / (ms / 1000.0))
        .unwrap_or(0.0);
    InferenceOutput {
        text,
        tokens_generated: Some(tok_len),
        inference_ms: Some(ms),
        tok_per_sec: Some(tok_s),
        used_gpu: Some(used_gpu),
        gpu_attempted: Some(accel_forced),
        generated_tokens: Some(tokens),
        token_texts: None,
        usage: RunUsage {
            prompt_tokens: Some(prompt_n),
            completion_tokens: Some(tok_len),
            ..Default::default()
        },
        logprobs: None,
        constraint_refusal: None,
    }
}

#[cfg(feature = "inference")]
pub(crate) fn execute_qwen4_with_runner(
    model_path: &Path,
    options: &RunOptions,
    run_fn: impl FnOnce(&Path, &str, usize, bool, bool) -> Result<(Vec<u32>, String, usize, f64, bool)>,
) -> Result<InferenceOutput> {
    let (tokens, text, prompt_n, ms, used_gpu) = run_fn(
        model_path,
        options.prompt.as_deref().unwrap_or(""),
        options.max_tokens,
        options.stream,
        options.accel_forced,
    )?;
    Ok(build_qwen4_inference_output(
        tokens,
        text,
        prompt_n,
        ms,
        used_gpu,
        options.accel_forced,
    ))
}

#[cfg(feature = "inference")]
fn execute_with_realizar(
    model_path: &Path,
    input_path: Option<&PathBuf>,
    options: &RunOptions,
    _use_mmap: bool,
) -> Result<InferenceOutput> {
    use realizar::infer::run_inference_report;

    if super::qwen4_run::is_qwen4_gguf_path(model_path) {
        // #8079: the prompt, `-i`, `--chat` and `--thinking` mean what they mean on any GGUF.
        // An option is obeyed or refused by name, and refused before the model loads.
        super::qwen4_run::refuse_unbuilt_options(options)?;
        let sampling = super::qwen4_run::Qwen4Sampling {
            temperature: options.temperature,
            top_k: options.top_k,
            top_p: options.top_p,
            seed: options.seed,
        };
        let config = realizar_config(model_path, input_path, options)?;
        let (chat, thinking) = (config.force_chat_template, config.thinking);
        let prompt = config.prompt.unwrap_or_default();
        let mut ended = None;
        let mut output =
            execute_qwen4_with_runner(model_path, options, |path, _, max, stream, gpu| {
                let (run, why) = super::qwen4_run::run_qwen4_gguf_chat(
                    path, &prompt, max, stream, gpu, chat, thinking, sampling,
                )?;
                ended = Some(why);
                Ok(run)
            })?;
        output.usage.finish_reason = ended;
        return Ok(output);
    }

    let config = realizar_config(model_path, input_path, options)?;

    // Run inference via realizar
    // #3718: the report carries what only the decode path knows (finish reason,
    // context window); the prompt count is `input_token_count`, taken after the
    // chat template, so it is the number the model actually read.
    let _ = realizar::session::take_last_turn_steps(); // #4026: never an earlier run's steps
    let (result, report) = run_inference_report(&config)
        .map_err(crate::commands::constrained_run::inference_or_refusal)?;
    let (prompt_ids, generated_ids) = result
        .tokens
        .split_at(result.input_token_count.min(result.tokens.len()));
    let logprobs = run_logprobs(
        options.logprobs_top_k,
        &result.format,
        prompt_ids,
        generated_ids,
        report.finish_reason == Some(realizar::infer::run_report::FinishReason::Stop),
        realizar::session::take_last_turn_steps(),
    )?;
    // #3793: a cut document is Truncated; a complete one must pass the second reader
    let constraint_refusal = config.constraint.as_ref().and_then(|r| {
        crate::commands::constrained_run::constraint_verdict(
            r,
            report.finish_reason,
            &result.text,
            options.max_tokens,
        )
    });

    // Report performance if benchmarking
    if options.benchmark {
        eprintln!(
            "{}",
            format!(
                "Generated {} tokens in {:.1}ms ({:.1} tok/s)",
                result.generated_token_count, result.inference_ms, result.tok_per_sec
            )
            .green()
        );
    }

    // BUG-RUN-001 FIX: Return actual token count from realizar instead of word approximation
    // GH-250: Include tok_per_sec, GPU usage, and generated token IDs for JSON output
    let generated_tokens = if result.tokens.len() > result.input_token_count {
        Some(result.tokens[result.input_token_count..].to_vec())
    } else {
        Some(Vec::new())
    };
    // Only `--stream` renders per-token text, and resolving the tokenizer costs
    // a second open of the model file — so do not pay it on every run.
    let token_texts = if options.stream {
        generated_tokens
            .as_deref()
            .and_then(|ids| decode_token_pieces(model_path, ids))
    } else {
        None
    };
    Ok(InferenceOutput {
        text: result.text,
        tokens_generated: Some(result.generated_token_count),
        inference_ms: Some(result.inference_ms),
        tok_per_sec: Some(result.tok_per_sec),
        used_gpu: Some(result.used_gpu),
        gpu_attempted: Some(result.gpu_attempted),
        generated_tokens,
        token_texts,
        usage: RunUsage {
            prompt_tokens: Some(result.input_token_count),
            completion_tokens: Some(result.generated_token_count),
            finish_reason: report.finish_reason.map(|r| r.as_str()),
            context_length: report.context_length,
            // #3981: realizar's generation window, and what the rest of its window was.
            generation_ms: result.generation_ms.map(|g| g.round() as u64),
            setup_ms: result
                .generation_ms
                .map(|g| (result.inference_ms - g).max(0.0).round() as u64),
        },
        logprobs,
        constraint_refusal,
    })
}

/// #4026: the `logprobs` object of `apr run --json`, or a refusal by name when
/// `--logprobs K` was asked and the path that served the run recorded nothing.
/// An empty list is never reported for a path that could not see the logits, and
/// steps whose chosen tokens are not this run's generated tokens (another turn's,
/// such as a warmup or a retry on the same thread) are refused, never reported.
///
/// One exception: a turn that ended on a stop token (`stopped`) may record one
/// step more than it reports, because the dense GGUF route drops the stop token
/// from the reply but the session recorded the step that chose it. That trailing
/// step is dropped, so the steps always cover the reported tokens and nothing
/// else; the hybrid route keeps the stop token in the reply and matches 1:1.
#[cfg(feature = "inference")]
fn run_logprobs(
    top_k: usize,
    format: &str,
    prompt_token_ids: &[u32],
    generated_token_ids: &[u32],
    stopped: bool,
    steps: Option<Vec<realizar::gguf::StepLogprobs>>,
) -> Result<Option<serde_json::Value>> {
    if top_k == 0 {
        return Ok(None);
    }
    let steps = steps.ok_or_else(|| {
        CliError::InvalidInput(format!(
            "--logprobs {top_k}: the {format} path that served this run does not record \
             per-step logprobs (only the GGUF session engine does, on CPU and CUDA) — \
             refused rather than reported empty (#4026)"
        ))
    })?;
    let mut steps = steps;
    if stopped && steps.len() == generated_token_ids.len() + 1 {
        steps.pop();
    }
    if !steps
        .iter()
        .map(|s| s.chosen)
        .eq(generated_token_ids.iter().copied())
    {
        return Err(CliError::InvalidInput(format!(
            "--logprobs {top_k}: the {} recorded steps do not match the {} tokens this run \
             generated — refused rather than reported against the wrong tokens (#4026)",
            steps.len(),
            generated_token_ids.len()
        )));
    }
    Ok(Some(serde_json::json!({
        "top_k": top_k,
        "prompt_token_ids": prompt_token_ids,
        "steps": steps,
    })))
}

#[cfg(all(test, feature = "inference"))]
mod tests_2403 {
    use super::inference_error;

    /// #2403 — `apr run` on a qwen3.5 GGUF emitted
    /// `error: Inference failed: Inference failed: Format error: ...`, and MCP
    /// relayed that doubled prefix verbatim. The context belongs to the error
    /// variant's Display, not to the payload.
    #[test]
    fn inference_context_appears_exactly_once() {
        let rendered =
            inference_error("Format error: Architecture 'qwen35' uses SSM/Gated Delta Net layers")
                .to_string();

        assert_eq!(
            rendered.matches("Inference failed:").count(),
            1,
            "context applied more than once: {rendered}"
        );
        assert_eq!(
            rendered,
            "Inference failed: Format error: Architecture 'qwen35' uses SSM/Gated Delta Net layers"
        );
    }
}

#[cfg(all(test, feature = "inference"))]
mod tests_4026 {
    use super::run_logprobs;
    use realizar::gguf::{StepLogprobs, TopLogprob};

    #[test]
    fn logprobs_off_reports_nothing_even_without_steps() {
        assert_eq!(
            run_logprobs(0, "GGUF", &[1], &[2], false, None).expect("ok"),
            None
        );
    }

    #[test]
    fn logprobs_on_a_path_that_records_nothing_is_refused_by_name() {
        let err = run_logprobs(3, "SafeTensors", &[1], &[2], false, None).expect_err("refused");
        let msg = err.to_string();
        assert!(msg.contains("SafeTensors"), "{msg}");
        assert!(msg.contains("--logprobs 3"), "{msg}");
    }

    fn step(step: usize, chosen: u32) -> StepLogprobs {
        StepLogprobs {
            step,
            chosen,
            top: vec![TopLogprob {
                token_id: chosen,
                logit: 4.0,
                logprob: -0.25,
            }],
            chosen_logprob: -0.25,
            logsumexp_full: 4.25,
        }
    }

    #[test]
    fn logprobs_report_the_prompt_ids_and_every_step() {
        let v = run_logprobs(1, "GGUF", &[5, 6], &[17], false, Some(vec![step(0, 17)]))
            .expect("ok")
            .expect("some");
        assert_eq!(v["top_k"], 1);
        assert_eq!(v["prompt_token_ids"], serde_json::json!([5, 6]));
        assert_eq!(v["steps"][0]["chosen"], 17);
        assert_eq!(v["steps"][0]["top"][0]["token_id"], 17);
        assert_eq!(v["steps"][0]["top"][0]["logprob"], -0.25);
    }

    /// A step list from another turn on this thread (one step short, or one too
    /// many) is refused, never reported against this run's tokens.
    #[test]
    fn logprobs_from_a_turn_of_another_length_are_refused() {
        for steps in [
            vec![step(0, 17)],
            vec![step(0, 17), step(1, 18), step(2, 19)],
        ] {
            let msg = run_logprobs(2, "GGUF", &[5], &[17, 18], false, Some(steps))
                .expect_err("refused")
                .to_string();
            assert!(msg.contains("--logprobs 2"), "{msg}");
            assert!(msg.contains("do not match the 2 tokens"), "{msg}");
        }
    }

    /// Same length, a different chosen token: still another turn's steps.
    #[test]
    fn logprobs_whose_chosen_tokens_differ_are_refused() {
        let steps = vec![step(0, 17), step(1, 99)];
        let err =
            run_logprobs(2, "GGUF", &[5], &[17, 18], false, Some(steps)).expect_err("refused");
        assert!(err.to_string().contains("2 recorded steps"), "{err}");
    }

    /// B1 (review 2 at 206172a585): a dense GGUF turn that ends on EOS drops the
    /// stop token from its reply but recorded the step that chose it (2 = EOS
    /// here). That one trailing step is dropped and the rest are reported.
    #[test]
    fn logprobs_of_a_turn_that_ended_on_a_dropped_stop_token_are_reported() {
        let steps = vec![step(0, 17), step(1, 18), step(2, 2)];
        let v = run_logprobs(2, "GGUF", &[5], &[17, 18], true, Some(steps))
            .expect("ok")
            .expect("some");
        assert_eq!(v["steps"].as_array().map(Vec::len), Some(2));
        assert_eq!(v["steps"][1]["chosen"], 18);
    }

    /// The stop exception covers exactly one trailing step: two too many, one
    /// short, a wrong chosen token before the stop, or one too many on a turn
    /// that did not stop (budget) are all still refused.
    #[test]
    fn the_stop_exception_still_refuses_a_real_mismatch() {
        for (stopped, steps) in [
            (true, vec![step(0, 17), step(1, 18), step(2, 2), step(3, 2)]),
            (true, vec![step(0, 17)]),
            (true, vec![step(0, 17), step(1, 99), step(2, 2)]),
            (false, vec![step(0, 17), step(1, 18), step(2, 2)]),
        ] {
            let msg = run_logprobs(2, "GGUF", &[5], &[17, 18], stopped, Some(steps))
                .expect_err("refused")
                .to_string();
            assert!(msg.contains("do not match the 2 tokens"), "{msg}");
        }
    }
}
