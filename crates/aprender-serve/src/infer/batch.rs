/// Batch inference: load model once, process multiple prompts sequentially.
///
/// Eliminates per-invocation model load + CUDA JIT overhead (~80s on gx10)
/// by keeping the model resident across all prompts.
/// Supports both GGUF and APR model formats.

/// Configuration for batch inference
#[derive(Debug, Clone)]
pub struct BatchInferenceConfig {
    /// Path to model file
    pub model_path: PathBuf,
    /// Maximum tokens to generate per prompt
    pub max_tokens: usize,
    /// Sampling temperature
    pub temperature: f32,
    /// Top-k sampling
    pub top_k: usize,
    /// Disable GPU
    pub no_gpu: bool,
    /// Verbose output
    pub verbose: bool,
    /// Additional stop tokens
    pub stop_tokens: Vec<u32>,
    /// #10159: `--thinking on|off` (`None` preserves the default batch ChatML rendering)
    pub thinking: Option<bool>,
    /// #10159: optional `--json-schema` / `--grammar` constraint applied per prompt
    pub constraint: Option<crate::constrain::ConstraintRequest>,
}

/// Single prompt in a batch
#[derive(Debug, Clone, serde::Deserialize)]
pub struct BatchPrompt {
    /// The prompt text
    pub prompt: String,
    /// Optional task ID (passed through to output)
    #[serde(default)]
    pub task_id: Option<String>,
    /// Optional per-prompt max tokens override
    #[serde(default)]
    pub max_tokens: Option<usize>,
}

/// Single result from batch inference
#[derive(Debug, Clone, serde::Serialize)]
pub struct BatchResult {
    /// Task ID (passed through from input)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Generated text
    pub text: String,
    /// Number of tokens generated
    pub tokens_generated: usize,
    /// Tokens per second
    pub tok_per_sec: f64,
    /// Inference time in milliseconds (generation only, excludes model load)
    pub inference_ms: f64,
    /// Whether GPU was used
    pub used_gpu: bool,
    /// Error message if this prompt failed
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Aggregate stats for the entire batch
#[derive(Debug, Clone)]
pub struct BatchStats {
    /// Total number of prompts processed
    pub total_prompts: usize,
    /// Number of successful generations
    pub successful: usize,
    /// Number of failed generations
    pub failed: usize,
    /// Total tokens generated across all prompts
    pub total_tokens_generated: usize,
    /// Total inference time in milliseconds (excludes model load)
    pub total_inference_ms: f64,
    /// Model load time in milliseconds
    pub model_load_ms: f64,
}

/// Loaded batch model: holds GPU and/or CPU model handles.
struct BatchModel {
    #[cfg(feature = "cuda")]
    gpu: Option<crate::gguf::dense_session::DenseSession>,
    /// GH-560: wgpu (Vulkan) fallback for batch inference
    #[cfg(feature = "gpu")]
    wgpu: Option<WgpuBatchState>,
    /// #4268: both dense backends are the one engine now. A session keeps the
    /// state of the prompt before, so a prompt sharing its prefix (a system
    /// prompt, a template header) prefills only the rest.
    cpu: Option<crate::gguf::dense_session::DenseSession>,
}

// GH-560: wgpu batch state extracted to batch_wgpu.rs (< 500 line gate)
#[cfg(feature = "gpu")]
include!("batch_wgpu.rs");

// #10159: constrained & --thinking batch helpers extracted to batch_constrained.rs
include!("batch_constrained.rs");

impl BatchModel {
    fn generate(
        &mut self,
        input_tokens: &[u32],
        config: &crate::gguf::QuantizedGenerateConfig,
    ) -> std::result::Result<(Vec<u32>, bool), RealizarError> {
        #[cfg(feature = "cuda")]
        if let Some(ref mut gpu) = self.gpu {
            // #4268: a GPU failure leaves this prompt (and the rest of the
            // batch) on the CPU, loudly, where it used to fail the prompt.
            return crate::gguf::dense_session::dense_turn(gpu, input_tokens, config).map_err(
                |e| RealizarError::InferenceError(format!("GPU generation failed: {}", e)),
            );
        }

        // GH-560: wgpu fallback before CPU
        #[cfg(feature = "gpu")]
        if let Some(ref mut wgpu) = self.wgpu {
            return wgpu.generate(input_tokens, config)
                .map(|tokens| (tokens, true));
        }

        if let Some(ref mut cpu) = self.cpu {
            return crate::gguf::dense_session::dense_turn(cpu, input_tokens, config)
                .map(|(tokens, _)| (tokens, false))
                .map_err(|e| {
                    RealizarError::InferenceError(format!("CPU generation failed: {}", e))
                });
        }

        Err(RealizarError::InferenceError("No model available".to_string()))
    }
}

/// Run batch inference, auto-detecting model format (GGUF or APR).
///
/// Loads the model once, then processes each prompt from the reader.
/// Results are written as JSONL to the writer, one line per prompt.
pub fn run_batch_inference<R, W>(
    config: &BatchInferenceConfig,
    reader: R,
    writer: W,
) -> Result<BatchStats>
where
    R: std::io::BufRead,
    W: std::io::Write,
{
    validate_model_path(&config.model_path)?;

    let format = {
        let mut file = std::fs::File::open(&config.model_path).map_err(|e| {
            RealizarError::IoError { message: format!("Failed to open model: {}", e) }
        })?;
        let mut magic = [0u8; 8];
        std::io::Read::read_exact(&mut file, &mut magic).map_err(|e| {
            RealizarError::IoError { message: format!("Failed to read magic: {}", e) }
        })?;
        crate::format::detect_format(&magic).map_err(|e| RealizarError::FormatError {
            reason: format!("Format detection failed: {}", e),
        })?
    };

    match format {
        ModelFormat::Gguf => run_batch_gguf(config, reader, writer),
        ModelFormat::Apr => run_batch_apr(config, reader, writer),
        other => Err(RealizarError::FormatError {
            reason: format!("Batch inference not supported for {:?} format", other),
        }),
    }
}

/// Batch inference for GGUF models.
fn run_batch_gguf<R, W>(
    config: &BatchInferenceConfig,
    reader: R,
    mut writer: W,
) -> Result<BatchStats>
where
    R: std::io::BufRead,
    W: std::io::Write,
{
    use crate::gguf::{MappedGGUFModel, OwnedQuantizedModel};

    let load_start = Instant::now();
    if config.verbose {
        eprintln!("[batch] Loading GGUF model: {}", config.model_path.display());
    }

    let mapped = MappedGGUFModel::from_path(&config.model_path)?;
    prefault_mmap(mapped.data());
    let model = OwnedQuantizedModel::from_mapped(&mapped)?;

    let mut stop_tokens: Vec<u32> = model.config.eos_token_id.into_iter().collect();
    if let Some(eos) = mapped.model.eos_token_id() {
        if !stop_tokens.contains(&eos) {
            stop_tokens.push(eos);
        }
    }
    for &t in &config.stop_tokens {
        if !stop_tokens.contains(&t) {
            stop_tokens.push(t);
        }
    }

    let model_name = config
        .model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let format_prompt = |prompt: &str| -> Result<String> {
        if config.thinking.is_some() {
            let messages = [crate::chat_template::ChatMessage::user(prompt)];
            gguf_chat_text(&mapped.model, model_name, &messages, config.thinking)
        } else {
            batch_chatml_prompt(prompt)
        }
    };
    // #10159: fail-closed upfront if --thinking on is requested on an incompatible template.
    if config.thinking.is_some() {
        let _ = format_prompt("")?;
    }

    let constraint_env = if let Some(ref req) = config.constraint {
        let env = mapped.constraint_env().map_err(RealizarError::Constraint)?;
        // Preflight-compile once so SchemaUnsupported / NotCompiled fails closed before loading.
        let _ = req.compile(&env).map_err(RealizarError::Constraint)?;
        Some(env)
    } else {
        None
    };

    let num_layers = model.config.num_layers;
    let vocab_size = model.config.vocab_size;
    let batch_model = init_batch_model(model, &stop_tokens, config)?;

    // If no backend has the model, reload for CPU
    let has_gpu_gguf = {
        let mut has = false;
        #[cfg(feature = "cuda")]
        { has = has || batch_model.gpu.is_some(); }
        #[cfg(feature = "gpu")]
        { has = has || batch_model.wgpu.is_some(); }
        has
    };
    let batch_model = if batch_model.cpu.is_none() && !has_gpu_gguf {
        let m = OwnedQuantizedModel::from_mapped(&mapped)?;
        BatchModel {
            #[cfg(feature = "cuda")] gpu: None,
            #[cfg(feature = "gpu")] wgpu: None,
            cpu: Some(dense_cpu(m)),
        }
    } else {
        batch_model
    };

    let model_load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    if config.verbose {
        let gguf_arch = mapped.model.architecture().unwrap_or("transformer");
        eprintln!(
            "[batch] Model loaded in {:.1}ms (arch={}, layers={}, vocab={})",
            model_load_ms, gguf_arch, num_layers, vocab_size,
        );
    }

    let encode = |text: &str| -> Option<Vec<u32>> { mapped.encode(text) };
    let decode = |tokens: &[u32]| -> String { mapped.model.decode(tokens) };

    let marks = ControlMarks::from_gguf(&mapped.model);
    run_batch_loop_with(
        config,
        reader,
        &mut writer,
        &stop_tokens,
        model_load_ms,
        batch_model,
        &encode,
        &decode,
        &marks,
        &format_prompt,
        constraint_env.as_deref(),
    )
}

/// Batch inference for APR models.
fn run_batch_apr<R, W>(
    config: &BatchInferenceConfig,
    reader: R,
    mut writer: W,
) -> Result<BatchStats>
where
    R: std::io::BufRead,
    W: std::io::Write,
{
    use crate::apr::MappedAprModel;
    use crate::gguf::OwnedQuantizedModel;

    // #10159: APR has no ConstraintEnv yet — fail closed, never run unconstrained.
    if config.constraint.is_some() {
        return Err(RealizarError::Constraint(
            crate::constrain::ConstraintError::UnsupportedPath {
                path: "apr-batch".to_string(),
                removed_by: "not scheduled: APR format has no ConstraintEnv yet; use GGUF for \
                             constrained --batch-jsonl"
                    .to_string(),
            },
        ));
    }

    let model_name = config
        .model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let (apr_arch_meta, own_template) = if config.thinking.is_some() {
        load_apr_chat_template(&config.model_path)
    } else {
        (String::new(), None)
    };
    let format_prompt = |prompt: &str| -> Result<String> {
        if config.thinking.is_some() {
            format_apr_batch_prompt(
                model_name,
                &apr_arch_meta,
                own_template.as_deref(),
                prompt,
                config.thinking,
            )
        } else {
            batch_chatml_prompt(prompt)
        }
    };
    if config.thinking.is_some() {
        let _ = format_prompt("")?;
    }

    let load_start = Instant::now();
    if config.verbose {
        eprintln!("[batch] Loading APR model: {}", config.model_path.display());
    }

    let mapped_apr = MappedAprModel::from_path(&config.model_path)?;
    let model = OwnedQuantizedModel::from_apr(&mapped_apr)?;

    let stop_tokens = resolve_apr_stop_tokens(
        model.config.eos_token_id,
        &config.stop_tokens,
        &config.model_path,
    );

    let num_layers = model.config.num_layers;
    let vocab_size = model.config.vocab_size;
    let arch = model.config.architecture.clone();
    let batch_model = init_batch_model(model, &stop_tokens, config)?;

    // If no backend has the model, reload for CPU
    let has_gpu_backend = {
        let mut has = false;
        #[cfg(feature = "cuda")]
        { has = has || batch_model.gpu.is_some(); }
        #[cfg(feature = "gpu")]
        { has = has || batch_model.wgpu.is_some(); }
        has
    };
    let batch_model = if batch_model.cpu.is_none() && !has_gpu_backend {
        let m = OwnedQuantizedModel::from_apr(&mapped_apr)?;
        BatchModel {
            #[cfg(feature = "cuda")] gpu: None,
            #[cfg(feature = "gpu")] wgpu: None,
            cpu: Some(dense_cpu(m)),
        }
    } else {
        batch_model
    };

    let model_load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    if config.verbose {
        eprintln!(
            "[batch] Model loaded in {:.1}ms (arch={}, layers={}, vocab={})",
            model_load_ms, arch, num_layers, vocab_size,
        );
    }

    // Kept once loaded: building a tokenizer parses the file's whole vocabulary, and doing it
    // per prompt paid for that twice a line. A load that fails is tried again by the next prompt.
    let encoder = std::cell::OnceCell::new();
    let encode = |text: &str| -> Option<Vec<u32>> {
        let load = || crate::apr::AprV2Model::load_text_encoder(&config.model_path);
        keep_loaded(&encoder, load).map(|e| e.encode(text))
    };
    let decoder = AprDecoder::default();
    let decode = |tokens: &[u32]| -> String {
        decode_apr_tokens_with(decoder.tokenizer(&config.model_path), tokens)
    };

    let marks = ControlMarks::from_model_file(&config.model_path);
    run_batch_loop_with(
        config,
        reader,
        &mut writer,
        &stop_tokens,
        model_load_ms,
        batch_model,
        &encode,
        &decode,
        &marks,
        &format_prompt,
        None,
    )
}


/// Initialize batch model with GPU/CPU fallback.
/// CUDA loaded: report it, run the first-token probe, and keep the GPU unless the probe MISMATCHED
/// (then wgpu, then CPU). Extracted from `init_batch_model` (complexity ratchet, #4046); behaviour unchanged.
#[cfg(feature = "cuda")]
fn batch_from_cuda(
    mut cuda_model: crate::gguf::OwnedQuantizedModelCuda,
    stop_tokens: &[u32],
    config: &BatchInferenceConfig,
) -> BatchModel {
    use crate::gguf::QuantizedGenerateConfig;
    if config.verbose {
        eprintln!(
            "[batch] GPU: {} ({} MB VRAM)",
            cuda_model.device_name(), cuda_model.vram_mb()
        );
    }
    let probe_config = QuantizedGenerateConfig {
        max_tokens: 1, temperature: 0.0, top_k: 1,
        stop_tokens: stop_tokens.to_vec(), trace: false,
        ..Default::default()
    };
    // batch model-init has no prompt yet → BOS-probe fallback (PMAT-742).
    // #3973: a BOS-only probe has no real position, so this is ALWAYS
    // NotMeasured: batch serving was gated on a check that could not fail.
    // Routing is unchanged (it still serves on the GPU), and it now SAYS
    // it is unvalidated instead of passing silently.
    match validate_gpu_first_token(&mut cuda_model, &probe_config, &[]) {
        crate::infer::F2Outcome::Mismatch => {},
        outcome => {
            if let crate::infer::F2Outcome::NotMeasured { reason } = &outcome {
                eprintln!("[batch] F2 validation NOT MEASURED at model init — {reason}. GPU serving is UNVALIDATED (#3973)");
            }
            let gpu = crate::gguf::dense_session::DenseSession::new(
                crate::gguf::dense_session::DenseForward::cuda(cuda_model),
            );
            return BatchModel { gpu: Some(gpu), #[cfg(feature = "gpu")] wgpu: None, cpu: None };
        },
    }
    eprintln!("[batch] CUDA validation failed, trying wgpu...");
    batch_wgpu_or_cpu(cuda_model.into_model(), config)
}

/// No usable CUDA model: wgpu if it initialises, else the CPU.
/// GH-560 FIXED: wgpu batch works. Try wgpu before CPU fallback.
/// Extracted from `init_batch_model` (complexity ratchet, #4046); behaviour unchanged.
#[cfg(feature = "cuda")]
fn batch_wgpu_or_cpu(model: crate::gguf::OwnedQuantizedModel, config: &BatchInferenceConfig) -> BatchModel {
    #[cfg(feature = "gpu")]
    if config.constraint.is_none() {
        if let Some(wgpu_state) = try_init_wgpu_batch(&model, config) {
            return BatchModel { gpu: None, wgpu: Some(wgpu_state), cpu: None };
        }
    }
    #[cfg(not(feature = "gpu"))]
    let _ = config;
    BatchModel { gpu: None, #[cfg(feature = "gpu")] wgpu: None, cpu: Some(dense_cpu(model)) }
}

/// A CUDA build: CUDA when the GPU is allowed and the quant is not legacy (wgpu, then the CPU,
/// when CUDA does not load); else wgpu when the GPU is allowed (GH-560), else the CPU.
/// Extracted from `init_batch_model` (pre-commit complexity cap, #3568); behaviour unchanged.
#[cfg(feature = "cuda")]
fn batch_cuda_first(
    mut model: crate::gguf::OwnedQuantizedModel,
    stop_tokens: &[u32],
    config: &BatchInferenceConfig,
) -> BatchModel {
    use crate::gguf::OwnedQuantizedModelCuda;
    if !config.no_gpu && OwnedQuantizedModelCuda::is_available() {
        model.materialize_aprq8_lm_head_for_gpu();
    }
    if !config.no_gpu && !model_has_legacy_quant(&model) {
        return match OwnedQuantizedModelCuda::with_max_seq_len(model, 0, 2048) {
            Ok(cuda_model) => batch_from_cuda(cuda_model, stop_tokens, config),
            Err(e) => {
                if config.verbose {
                    eprintln!("[batch] CUDA unavailable: {}, trying wgpu...", e);
                }
                batch_wgpu_or_cpu(e.into_model(), config)
            }
        };
    }
    // No CUDA attempted. GH-560: wgpu before the CPU, unless the GPU is off
    if !config.no_gpu {
        return batch_wgpu_or_cpu(model, config);
    }
    BatchModel { gpu: None, #[cfg(feature = "gpu")] wgpu: None, cpu: Some(dense_cpu(model)) }
}

/// #4268: a dense CPU model as a session of the one engine.
fn dense_cpu(model: crate::gguf::OwnedQuantizedModel) -> crate::gguf::dense_session::DenseSession {
    crate::gguf::dense_session::DenseSession::new(crate::gguf::dense_session::DenseForward::cpu(
        std::sync::Arc::new(model),
    ))
}

fn init_batch_model(
    #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
    mut model: crate::gguf::OwnedQuantizedModel,
    stop_tokens: &[u32],
    config: &BatchInferenceConfig,
) -> Result<BatchModel> {
    // GH-560 FIXED (2026-03-28): wgpu batch works after FFN buffer + KV cache fix.
    // Try wgpu before CUDA to avoid CUDA JIT overhead + parity gate on sm_121.
    // Disable with WGPU_BATCH=0 to skip wgpu and go straight to CUDA.
    #[cfg(feature = "gpu")]
    if !config.no_gpu
        && config.constraint.is_none()
        && std::env::var("WGPU_BATCH").map(|v| v != "0").unwrap_or(true)
        && trueno::backends::gpu::GpuDevice::is_available()
    {
        model.materialize_aprq8_lm_head_for_gpu();
        if !model_has_legacy_quant(&model) {
            if let Some(wgpu_state) = try_init_wgpu_batch(&model, config) {
                return Ok(BatchModel {
                    #[cfg(feature = "cuda")]
                    gpu: None,
                    wgpu: Some(wgpu_state),
                    cpu: None,
                });
            }
        }
    }

    #[cfg(feature = "cuda")]
    {
        Ok(batch_cuda_first(model, stop_tokens, config))
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (stop_tokens, config);
        Ok(BatchModel { #[cfg(feature = "gpu")] wgpu: None, cpu: Some(dense_cpu(model)) })
    }
}

use crate::control_marks::{refuse_control_marks, ControlMarks};

/// Core batch processing loop (default ChatML prompt formatter, no constraint).
#[allow(clippy::too_many_arguments)]
fn run_batch_loop<R, W, E, D>(
    config: &BatchInferenceConfig,
    reader: R,
    writer: &mut W,
    stop_tokens: &[u32],
    model_load_ms: f64,
    batch_model: BatchModel,
    encode: &E,
    decode: &D,
    marks: &ControlMarks,
) -> Result<BatchStats>
where
    R: std::io::BufRead,
    W: std::io::Write,
    E: Fn(&str) -> Option<Vec<u32>>,
    D: Fn(&[u32]) -> String,
{
    if config.constraint.is_some() {
        return Err(RealizarError::Constraint(
            crate::constrain::ConstraintError::UnsupportedPath {
                path: "batch-loop-unconstrained".to_string(),
                removed_by: "use run_batch_loop_with with a compiled ConstraintEnv".to_string(),
            },
        ));
    }
    if config.thinking.is_some() {
        return Err(RealizarError::UnsupportedOperation {
            operation: "run_batch_loop".to_string(),
            reason: "--thinking requires run_batch_loop_with with a chat-template formatter"
                .to_string(),
        });
    }
    run_batch_loop_with(
        config,
        reader,
        writer,
        stop_tokens,
        model_load_ms,
        batch_model,
        encode,
        decode,
        marks,
        &batch_chatml_prompt,
        None,
    )
}

/// Core batch processing loop with pluggable prompt formatter (`--thinking`) and optional
/// compiled vocabulary `ConstraintEnv` (`--json-schema` / `--grammar`).
#[allow(clippy::too_many_arguments)]
fn run_batch_loop_with<R, W, E, D, F>(
    config: &BatchInferenceConfig,
    reader: R,
    writer: &mut W,
    stop_tokens: &[u32],
    model_load_ms: f64,
    mut batch_model: BatchModel,
    encode: &E,
    decode: &D,
    marks: &ControlMarks,
    format_prompt: &F,
    constraint_env: Option<&crate::constrain::ConstraintEnv>,
) -> Result<BatchStats>
where
    R: std::io::BufRead,
    W: std::io::Write,
    E: Fn(&str) -> Option<Vec<u32>>,
    D: Fn(&[u32]) -> String,
    F: Fn(&str) -> Result<String>,
{
    use crate::gguf::QuantizedGenerateConfig;

    let mut stats = BatchStats {
        total_prompts: 0, successful: 0, failed: 0,
        total_tokens_generated: 0, total_inference_ms: 0.0, model_load_ms,
    };

    for line in reader.lines() {
        let line = match line {
            Ok(l) if l.trim().is_empty() => continue,
            Ok(l) => l,
            Err(e) => { eprintln!("[batch] Error reading input: {}", e); break; }
        };

        stats.total_prompts += 1;
        let prompt_idx = stats.total_prompts;

        let batch_prompt: BatchPrompt = match serde_json::from_str(&line) {
            Ok(p) => p,
            Err(e) => {
                stats.failed += 1;
                let result = batch_error_result(None, format!("JSON parse error: {e}"), 0.0);
                write_batch_result(writer, &result, false)?;
                continue;
            }
        };

        let max_tokens = batch_prompt.max_tokens.unwrap_or(config.max_tokens);

        let message = [vec!["user", batch_prompt.prompt.as_str()]];
        let encoded = refuse_control_marks(marks, &message, "").and_then(|()| {
            let chat_prompt = format_prompt(&batch_prompt.prompt).map_err(|e| e.to_string())?;
            let tokens = encode(&chat_prompt).ok_or_else(|| "Tokenizer encode failed".to_string())?;
            Ok((chat_prompt, tokens))
        });
        let (chat_prompt, input_tokens) = match encoded {
            Ok(pair) => pair,
            Err(error) => {
                stats.failed += 1;
                let result = batch_error_result(batch_prompt.task_id, error, 0.0);
                write_batch_result(writer, &result, false)?;
                continue;
            }
        };

        let gen_config = QuantizedGenerateConfig {
            max_tokens, temperature: config.temperature, top_k: config.top_k,
            stop_tokens: stop_tokens.to_vec(), trace: false,
            ..Default::default()
        };

        let infer_start = Instant::now();
        let outcome = execute_batch_prompt(
            &mut batch_model,
            config,
            &chat_prompt,
            &input_tokens,
            &gen_config,
            constraint_env,
            decode,
        );
        let inference_ms = infer_start.elapsed().as_secs_f64() * 1000.0;
        let result = record_batch_outcome(&mut stats, batch_prompt.task_id, outcome, inference_ms);

        write_batch_result(writer, &result, true)?;

        if prompt_idx % 10 == 0 {
            eprintln!("[batch] {prompt_idx}/? processed ({} ok, {} failed)",
                stats.successful, stats.failed);
        }
    }

    eprintln!(
        "[batch] Complete: {} prompts, {} ok, {} failed, {:.1}s total inference, {:.1}s model load",
        stats.total_prompts, stats.successful, stats.failed,
        stats.total_inference_ms / 1000.0, stats.model_load_ms / 1000.0
    );

    Ok(stats)
}
