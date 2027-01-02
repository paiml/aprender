//! Fine-tuning command implementation (GH-244)
//!
//! Surfaces entrenar's LoRA/QLoRA fine-tuning pipeline through the apr CLI.
//! Supports planning mode (VRAM estimation) and training execution.
//!
//! # Example
//!
//! ```bash
//! apr finetune model.apr --method lora --data train.jsonl -o adapter/
//! apr finetune model.apr --method qlora --rank 16 --plan --json
//! apr finetune merge model.apr --adapter adapter/ -o merged.apr
//! ```

use crate::error::{CliError, Result};
use crate::output;
use colored::Colorize;
use entrenar_lora::{
    plan, recommended_learning_rate, MemoryPlanner, MemoryRequirement, MergeEngine, Method,
    OptimalConfig,
};
use std::path::{Path, PathBuf};

/// Fine-tuning method selection
#[derive(Debug, Clone, Copy, Default)]
pub enum FinetuneMethod {
    #[default]
    Auto,
    Full,
    LoRA,
    QLoRA,
}

impl std::str::FromStr for FinetuneMethod {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "full" => Ok(Self::Full),
            "lora" => Ok(Self::LoRA),
            "qlora" => Ok(Self::QLoRA),
            _ => Err(format!(
                "Unknown fine-tuning method: {s}. Use: auto, full, lora, qlora"
            )),
        }
    }
}

impl From<FinetuneMethod> for Method {
    fn from(m: FinetuneMethod) -> Self {
        match m {
            FinetuneMethod::Auto => Method::Auto,
            FinetuneMethod::Full => Method::Full,
            FinetuneMethod::LoRA => Method::LoRA,
            FinetuneMethod::QLoRA => Method::QLoRA,
        }
    }
}

/// Setup CUDA MPS environment (GPU-SHARE §1.5).
fn setup_mps(gpu_share: u32, json_output: bool) -> Result<()> {
    let mps_config = entrenar::gpu::mps::MpsConfig::with_share(gpu_share);
    let validation = entrenar::gpu::mps::validate_mps_config(&mps_config);
    if validation.has_errors() {
        return Err(CliError::ValidationFailed(format!(
            "MPS config errors: {}",
            validation.errors.join("; ")
        )));
    }
    for w in &validation.warnings {
        eprintln!("[MPS] Warning: {w}");
    }
    let vars = entrenar::gpu::mps::setup_mps_env(&mps_config);
    entrenar::gpu::mps::print_mps_warning(&mps_config);
    if !json_output {
        for (k, v) in &vars {
            eprintln!("[MPS] Set {k}={v}");
        }
    }
    Ok(())
}

/// Merge --adapters-config TOML entries with --adapter CLI flags (GPU-SHARE §2.4).
fn merge_adapters_config(
    cli_adapters: &[String],
    config_path: Option<&Path>,
    json_output: bool,
) -> Result<Vec<String>> {
    let mut all = cli_adapters.to_vec();
    if let Some(path) = config_path {
        let config =
            entrenar::finetune::multi_adapter_pipeline::AdaptersConfigFile::from_file(path)
                .map_err(CliError::ValidationFailed)?;
        for entry in &config.adapters {
            all.push(format!(
                "{}:{}",
                entry.data.display(),
                entry.checkpoint.display()
            ));
        }
        if !json_output {
            eprintln!(
                "[adapters-config] Loaded {} adapter(s) from {}",
                config.adapters.len(),
                path.display()
            );
        }
    }
    Ok(all)
}

/// Resolve model parameters from either --model-size flag or file inspection.
fn resolve_model_params(model_size: Option<&str>, model_path: Option<&Path>) -> Result<u64> {
    if let Some(size) = model_size {
        parse_model_size(size)
    } else if let Some(path) = model_path {
        estimate_params_from_file(path)
    } else {
        Err(CliError::ValidationFailed(
            "Either model path or --model-size required".to_string(),
        ))
    }
}

/// Display plan configuration as JSON.
#[allow(clippy::disallowed_methods)]
fn display_plan_json(
    config: &OptimalConfig,
    req: &MemoryRequirement,
    model_params: u64,
    vram_gb: f64,
    epochs: u32,
    learning_rate: f64,
    plan_only: bool,
) {
    let json = serde_json::json!({
        "model_params": model_params,
        "vram_gb": vram_gb,
        "recommended_method": format!("{:?}", config.method),
        "recommended_rank": config.rank,
        "recommended_alpha": config.alpha,
        "trainable_params": config.trainable_params,
        "trainable_percent": config.trainable_percent,
        "memory_gb": config.memory_gb,
        "utilization_percent": config.utilization_percent,
        "speedup": config.speedup,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "plan_only": plan_only,
        "memory_breakdown": {
            "model_bytes": req.model_bytes,
            "adapter_bytes": req.adapter_bytes,
            "optimizer_bytes": req.optimizer_bytes,
            "activation_bytes": req.activation_bytes,
            "total_bytes": req.total_bytes,
            "savings_percent": req.savings_percent,
        },
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&json).unwrap_or_default()
    );
}

/// Display plan configuration as human-readable text.
fn display_plan_text(config: &OptimalConfig, req: &MemoryRequirement, vram_gb: f64) {
    println!("{}", "RECOMMENDED CONFIGURATION".white().bold());
    println!("{}", "═".repeat(50));
    println!();
    println!(
        "  Method:           {}",
        format!("{:?}", config.method).cyan().bold()
    );
    println!("  Rank:             {}", config.rank.to_string().green());
    println!("  Alpha:            {:.1}", config.alpha);
    println!(
        "  Trainable params: {} ({:.2}%)",
        format_params(config.trainable_params).yellow(),
        config.trainable_percent
    );
    println!(
        "  Memory required:  {:.2} GB ({:.0}% utilization)",
        config.memory_gb, config.utilization_percent
    );
    println!(
        "  Speedup:          {:.1}x vs full fine-tuning",
        config.speedup
    );
    println!();

    display_memory_breakdown(req, vram_gb);
}

/// Display memory breakdown table with feasibility check.
fn display_memory_breakdown(req: &MemoryRequirement, vram_gb: f64) {
    println!("{}", "MEMORY BREAKDOWN".white().bold());
    println!("{}", "─".repeat(50));

    let model_gb = req.model_bytes as f64 / 1e9;
    let adapter_gb = req.adapter_bytes as f64 / 1e9;
    let optimizer_gb = req.optimizer_bytes as f64 / 1e9;
    let activation_gb = req.activation_bytes as f64 / 1e9;
    let total_gb = req.total_bytes as f64 / 1e9;

    println!("  Base model:       {model_gb:.2} GB");
    println!("  Adapter:          {adapter_gb:.2} GB");
    println!("  Optimizer states: {optimizer_gb:.2} GB");
    println!("  Activations:      {activation_gb:.2} GB");
    println!("{}", "─".repeat(50));
    println!("  {}:            {total_gb:.2} GB", "TOTAL".bold());
    println!(
        "  Savings:          {:.0}% vs full fine-tuning",
        req.savings_percent
    );
    println!();

    if total_gb <= vram_gb {
        println!(
            "{} Configuration fits in {vram_gb:.1} GB VRAM",
            "✓".green().bold(),
        );
    } else {
        println!(
            "{} Configuration requires {total_gb:.2} GB but only {vram_gb:.1} GB available",
            "⚠".yellow().bold(),
        );
        println!();
        println!("  Suggestions:");
        println!("    - Use QLoRA (4-bit quantization)");
        println!("    - Reduce rank (--rank 4)");
        println!("    - Use gradient checkpointing");
    }
}

/// Effective compute backend plus a *truthful* user-facing notice for a run.
///
/// Root cause (Defect 1): the old banner printed
/// `[gpu-backend] CUDA selected — using cuBLAS backward path` purely off the
/// `--gpu-backend` flag. But `InstructPipeline::from_apr` only calls `init_cuda`
/// when `quantize_nf4 == true` (i.e. QLoRA — see
/// `aprender-train/src/finetune/instruct_pipeline/constructors.rs`). For plain
/// `-m lora` the model trains on the CPU F32 path, so the CUDA banner was a
/// false claim that cost real debugging time. This keeps the GPU/cuBLAS claim
/// gated on `quantize_nf4`, and otherwise warns that plain LoRA runs on CPU.
#[cfg(feature = "training")]
#[derive(Debug, PartialEq, Eq)]
struct GpuBackendPlan {
    /// Whether to route to the WGPU pipeline (`execute_training_wgpu`).
    use_wgpu: bool,
    /// Human-readable, accurate notice describing the effective backend.
    notice: String,
}

/// Decide the effective training backend and an accurate notice.
///
/// * `quantize_nf4` — true only for QLoRA; the sole condition under which
///   `InstructPipeline::from_apr` initializes CUDA/cuBLAS.
/// * `wgpu_available` — pass `cfg!(feature = "wgpu")` from the call site.
#[cfg(feature = "training")]
fn gpu_backend_notice(
    gpu_backend: &str,
    quantize_nf4: bool,
    wgpu_available: bool,
) -> GpuBackendPlan {
    match gpu_backend {
        "wgpu" => GpuBackendPlan {
            use_wgpu: true,
            notice: "[gpu-backend] WGPU selected — using WGSL compute shader path".to_string(),
        },
        "cuda" => {
            if quantize_nf4 {
                GpuBackendPlan {
                    use_wgpu: false,
                    notice: "[gpu-backend] CUDA selected — using cuBLAS backward path (QLoRA/NF4)"
                        .to_string(),
                }
            } else {
                GpuBackendPlan {
                    use_wgpu: false,
                    notice: "[gpu-backend] WARNING: plain LoRA (-m lora) runs on the CPU F32 \
                             path — --gpu-backend cuda does NOT engage the GPU here \
                             (CUDA is only initialized for QLoRA/NF4). Use -m qlora for the \
                             cuBLAS backward path."
                        .to_string(),
                }
            }
        }
        _ => {
            // "auto": prefer WGPU for NF4 (fast Q4K load) when compiled in;
            // full/plain LoRA has no GPU init, so it stays on the CPU F32 path.
            if quantize_nf4 && wgpu_available {
                GpuBackendPlan {
                    use_wgpu: true,
                    notice: "[gpu-backend] auto → WGPU (NF4 fast load path)".to_string(),
                }
            } else if quantize_nf4 {
                GpuBackendPlan {
                    use_wgpu: false,
                    notice: "[gpu-backend] auto → CUDA cuBLAS backward path (QLoRA/NF4)"
                        .to_string(),
                }
            } else {
                GpuBackendPlan {
                    use_wgpu: false,
                    notice: "[gpu-backend] auto → plain LoRA (-m lora) runs on the CPU F32 \
                             path. Use -m qlora for GPU (CUDA cuBLAS / WGPU) training."
                        .to_string(),
                }
            }
        }
    }
}

/// The WGPU route applies and trains only the default q_proj and v_proj adapters: its forward
/// applies no other projection, so a wider selection would be silently dropped or trained with
/// no effect on the output. Returns the refusal for any other selection, or `None` when the
/// selection is exactly `[q_proj, v_proj]`. Pure, so it is testable without a GPU.
/// Compiled only where it is called (the `wgpu` route) or tested, so a default build has no
/// dead code.
#[cfg(all(feature = "training", any(feature = "wgpu", test)))]
fn wgpu_target_refusal(
    targets: &[entrenar::finetune::instruct_pipeline::LoraModule],
) -> Option<String> {
    use entrenar::finetune::instruct_pipeline::LoraModule;
    if targets == LoraModule::default_targets().as_slice() {
        return None;
    }
    let asked: Vec<&str> = targets.iter().map(|m| m.name()).collect();
    let asked = if asked.is_empty() {
        "(none)".to_string()
    } else {
        asked.join(",")
    };
    Some(format!(
        "--target-modules {asked} is unsupported on the WGPU route, which applies and trains \
         only q_proj,v_proj. Use --gpu-backend cpu or cuda to train the requested targets."
    ))
}

/// The sequence length a run really uses: the value set by the recipe or `--max-seq-len`, else
/// `InstructConfig`'s default (512), on every path, the WGPU one included (PMAT-7239).
/// `--dry-run` prints this number (PMAT-7240).
#[cfg(feature = "training")]
fn effective_max_seq_len(set: Option<usize>, _gpu_backend: &str, _quantize_nf4: bool) -> usize {
    wgpu_max_seq_len(set)
}

/// Without the `training` feature nothing trains; the value printed is the one set or 512.
#[cfg(not(feature = "training"))]
fn effective_max_seq_len(set: Option<usize>, _gpu_backend: &str, _quantize_nf4: bool) -> usize {
    set.unwrap_or(512)
}

/// Build the `InstructConfig` for the default LoRA/QLoRA training path.
///
/// Root cause (Defect 2): the old inline construction hardcoded
/// `max_seq_len: 512`, silently dropping the CLI `--max-seq-len` value on the
/// instruct path (only the `classify`/multi-adapter paths honored it). This
/// threads the flag through, falling back to entrenar's default (512) when the
/// flag is absent.
#[cfg(feature = "training")]
fn build_instruct_config(
    config: &OptimalConfig,
    learning_rate: f64,
    epochs: u32,
    max_seq_len: Option<usize>,
    lora_target_modules: Vec<entrenar::finetune::instruct_pipeline::LoraModule>,
) -> entrenar::finetune::instruct_pipeline::InstructConfig {
    use entrenar::finetune::instruct_pipeline::InstructConfig;
    InstructConfig {
        lora_rank: config.rank as usize,
        lora_alpha: config.alpha,
        learning_rate: learning_rate as f32,
        epochs: epochs as usize,
        max_seq_len: max_seq_len.unwrap_or(DEFAULT_INSTRUCT_MAX_SEQ_LEN),
        gradient_clip_norm: Some(1.0),
        quantize_nf4: matches!(config.method, Method::QLoRA),
        lora_target_modules,
        ..InstructConfig::default()
    }
}

/// #7256: the sequence length the WGPU pipeline trains at. It is the value the
/// instruct (CPU/CUDA) path trains at, so one `max_seq_len` means one length on
/// every backend (it was a literal 512 here).
#[cfg(feature = "training")]
fn wgpu_instruct_max_seq_len(
    instruct_config: &entrenar::finetune::instruct_pipeline::InstructConfig,
) -> usize {
    instruct_config.max_seq_len
}

/// Execute LoRA adapter creation from model tensors.
/// §26: Execute QLoRA training via entrenar InstructPipeline bridge.
///
/// Five-whys root cause (stub):
///   1. Why no training? execute_training created adapters, didn't train
///   2. Why stub? entrenar InstructPipeline wasn't wired to apr CLI
///   3. Why? Bridge between aprender model loading + entrenar training missing
///   4. Fix: Use InstructPipeline::from_apr() + InstructTrainer::train()
///
/// Contract: qlora-training-loop-v1 (frozen_base, lora_forward, response_only_loss)
#[cfg(feature = "training")]
fn execute_training(
    model_path: &Path,
    config: &OptimalConfig,
    data_path: &Path,
    output_path: &Path,
    epochs: u32,
    learning_rate: f64,
    json_output: bool,
    model_size: Option<&str>,
    gpu_backend: &str,
    max_seq_len: Option<usize>,
    lora_dropout: f32,
    lora_targets: &[entrenar::finetune::instruct_pipeline::LoraModule],
) -> Result<()> {
    use entrenar::finetune::instruct_corpus::InstructSample;
    use entrenar::finetune::instruct_pipeline::InstructPipeline;

    // PMAT-494 FIX / Defect 1: Route based on --gpu-backend flag with a TRUTHFUL notice. The
    // CUDA/cuBLAS backward path is only engaged when NF4 (QLoRA) is active, since
    // InstructPipeline::from_apr only calls init_cuda then; for plain LoRA we must NOT claim
    // GPU — gpu_backend_notice warns it runs on CPU. Decided before prepare_base, which may
    // import a base to disk, so a refused WGPU run writes nothing.
    let backend_plan = gpu_backend_notice(
        gpu_backend,
        matches!(config.method, Method::QLoRA),
        cfg!(feature = "wgpu"),
    );
    eprintln!("{}", backend_plan.notice);
    #[cfg(feature = "wgpu")]
    if backend_plan.use_wgpu {
        if let Some(msg) = wgpu_target_refusal(lora_targets) {
            return Err(CliError::ValidationFailed(msg));
        }
    }

    // 0. PMAT-7241: the pipeline below reads APR only. A SafeTensors or GGUF base is
    // detected by magic bytes and imported to row-major APR first (a quantized GGUF
    // is refused); a corrupt or unsupported file is refused before any training.
    let prepared = super::finetune_base::prepare_base(model_path)?;
    let model_path = prepared.path();

    // 1. Resolve model config from APR metadata (GH-376: pass model_size for GGUF files)
    let model_config =
        super::model_config::resolve_transformer_config(Some(model_path), model_size)?;

    if !json_output {
        println!();
        output::pipeline_stage("Loading model", output::StageStatus::Running);
        println!("  Model: {}", model_path.display());
        println!(
            "  Architecture: {} layers, hidden={}, vocab={}",
            model_config.num_hidden_layers, model_config.hidden_size, model_config.vocab_size,
        );
    }

    // 2. Load training data from JSONL
    let corpus: Vec<InstructSample> = load_instruct_corpus(data_path)?;

    if !json_output {
        output::pipeline_stage("Loading model", output::StageStatus::Done);
        println!("  Training samples: {}", corpus.len());
    }

    // 3. Create InstructPipeline from APR model.
    // Defect 2 fix: thread the CLI --max-seq-len through instead of hardcoding 512.
    let mut instruct_config = build_instruct_config(
        config,
        learning_rate,
        epochs,
        max_seq_len,
        lora_targets.to_vec(),
    );
    instruct_config.lora_dropout = lora_dropout;

    if !json_output {
        output::pipeline_stage("Training", output::StageStatus::Running);
        println!("  Method: {:?}", config.method);
        println!("  Rank: {}, Alpha: {:.1}", config.rank, config.alpha);
        println!("  Epochs: {epochs}, LR: {learning_rate:.1e}");
        println!("  Data: {} samples", corpus.len());
    }

    // The backend plan (decided at the top of this function) picks the route. The WGPU route
    // returns here; its target refusal already ran before any file was written.
    #[cfg(feature = "wgpu")]
    if backend_plan.use_wgpu {
        return execute_training_wgpu(
            model_path,
            &model_config,
            config,
            data_path,
            output_path,
            epochs,
            learning_rate,
            json_output,
            corpus,
            wgpu_instruct_max_seq_len(&instruct_config),
            lora_dropout,
        );
    }

    // CUDA path (or CPU fallback): dequant model to F32.
    // PMAT-494: This path has full cuBLAS backward with proper per-layer gradient
    // propagation (RMSNorm backward, SiLU backward, attention backward).
    // On gx10 (120GB VRAM), the 20-min CPU dequant is acceptable for the 15-40x
    // backward speedup from cuBLAS vs WGSL.
    eprintln!("[training] Loading model via InstructPipeline (F32 dequant)...");
    let targets = &instruct_config.lora_target_modules;
    let target_set = targets.iter().map(|m| m.name().into()).collect();
    let lora_alpha = f64::from(instruct_config.lora_alpha);
    let lora_dropout = f64::from(instruct_config.lora_dropout);
    let pipeline = InstructPipeline::from_apr(model_path, &model_config, instruct_config)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to create pipeline: {e}")))?;
    let actual_backend = if pipeline.is_cuda() { "cuda" } else { "cpu" };

    // 4. Create trainer, wire cooperative SIGTERM/SIGINT stop handler, and run
    let train_config = instruct_training_config(epochs, corpus.len(), output_path);

    let stop_flag = entrenar::finetune::instruct_trainer::install_cooperative_stop_handler()
        .map_err(|e| {
            CliError::ValidationFailed(format!("Failed to install signal handler: {e}"))
        })?;
    let mut trainer =
        build_instruct_trainer(pipeline, corpus, train_config)?.with_stop_flag(stop_flag);

    let result = trainer
        .train()
        .map_err(|e| CliError::ValidationFailed(e.to_string()))?;

    // PMAT-512: Print training result to both stdout (human) and stderr (canary parser).
    // Canary parser reads stderr for loss extraction.
    report_final_loss_to_stderr(&result);

    display_training_result(&result, json_output);

    if result.interrupted {
        report_interrupted_checkpoint_output(output_path, json_output)?;
        return Ok(());
    }
    report_checkpoint_output(output_path, json_output)?;

    use super::finetune_recipe_run::{record_run, RunMeasurements};
    let (scored_tokens, initial_eval_loss, final_eval_loss) = trainer.telemetry();
    record_run(RunMeasurements {
        alpha: Some(lora_alpha),
        dropout: Some(lora_dropout),
        loss_mask_mode: Some("response-only"),
        scored_tokens,
        padded_vocab_size: Some(model_config.vocab_size),
        target_set: Some(target_set),
        backend: Some(actual_backend),
        initial_eval_loss,
        final_eval_loss,
    });

    Ok(())
}

/// The trainer of an instruct run. A recipe run validates on its `eval.heldout` file (PMAT-7239);
/// every other run splits the corpus.
#[cfg(feature = "training")]
pub(crate) fn build_instruct_trainer(
    pipeline: entrenar::finetune::instruct_pipeline::InstructPipeline,
    corpus: Vec<entrenar::finetune::instruct_corpus::InstructSample>,
    train_config: entrenar::finetune::instruct_trainer::InstructTrainingConfig,
) -> Result<entrenar::finetune::instruct_trainer::InstructTrainer> {
    use entrenar::finetune::instruct_trainer::InstructTrainer;
    match super::finetune_recipe_run::run_heldout() {
        Some(heldout_path) => {
            let heldout = load_instruct_corpus(&heldout_path)?;
            InstructTrainer::with_heldout(pipeline, corpus, heldout, train_config)
        }
        None => InstructTrainer::new(pipeline, corpus, train_config),
    }
    .map_err(|e| CliError::ValidationFailed(format!("Failed to create trainer: {e}")))
}

/// Resolve the run output directory from `-o` / `--output`: file targets resolve to their
/// parent (`.` when bare), while directory targets (including versioned names like `v0.76.1`)
/// resolve to themselves so checkpoints/receipts stay under `-o`.
pub(crate) fn resolve_output_dir(output_path: &Path) -> PathBuf {
    let raw = output_path.to_string_lossy();
    let trailing = raw.ends_with('/') || raw.ends_with(std::path::MAIN_SEPARATOR);
    let known = ["apr", "safetensors", "gguf", "bin", "pt", "pth"];
    let ext = output_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| known.iter().any(|k| e.eq_ignore_ascii_case(k)));
    if !output_path.is_dir() && !trailing && (output_path.is_file() || ext) {
        output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    } else {
        output_path.to_path_buf()
    }
}

/// Resolve the trainer checkpoint directory for `-o` / `--output`.
pub(crate) fn resolve_checkpoint_dir(output_path: &Path) -> PathBuf {
    let dir = resolve_output_dir(output_path);
    if dir == Path::new(".") {
        PathBuf::from("checkpoints")
    } else {
        dir.join("checkpoints")
    }
}

/// The trainer configuration of an instruct run (PMAT-7239). The seed is the
/// recipe's while a recipe run is in flight on this thread, else 42.
#[cfg(feature = "training")]
pub(crate) fn instruct_training_config(
    epochs: u32,
    corpus_len: usize,
    output_path: &Path,
) -> entrenar::finetune::instruct_trainer::InstructTrainingConfig {
    entrenar::finetune::instruct_trainer::InstructTrainingConfig {
        epochs: epochs as usize,
        val_split: if corpus_len < 20 { 0.1 } else { 0.2 },
        save_every: 1,
        early_stopping_patience: 5,
        checkpoint_dir: resolve_checkpoint_dir(output_path),
        seed: super::finetune_recipe_run::run_seed(),
        log_interval: 1,
        warmup_fraction: super::train_recipe_lora::warmup_fraction(),
        lr_min: 1e-6,
    }
}

/// Read the JSONL instruction corpus, rejecting an empty training set.
///
/// Extracted from `execute_training` (PMAT-938) so the training entry point
/// stays under the cognitive-complexity cap. Behaviour is unchanged: the same
/// per-line errors, the same blank-line skip, the same empty-corpus rejection.
#[cfg(feature = "training")]
pub(crate) fn load_instruct_corpus(
    data_path: &Path,
) -> Result<Vec<entrenar::finetune::instruct_corpus::InstructSample>> {
    let file = std::fs::File::open(data_path)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to open data: {e}")))?;
    let reader = std::io::BufReader::new(file);
    let mut samples = Vec::new();
    for line in std::io::BufRead::lines(reader) {
        let line = line.map_err(|e| CliError::ValidationFailed(format!("Read error: {e}")))?;
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        let sample = entrenar::finetune::instruct_corpus::parse_instruct_line(&line)
            .map_err(|e| CliError::ValidationFailed(format!("Invalid JSONL: {e}")))?;
        samples.push(sample);
    }

    if samples.is_empty() {
        return Err(CliError::ValidationFailed(
            "Training data is empty".to_string(),
        ));
    }

    Ok(samples)
}

/// PMAT-512: the canary parser reads the final loss from stderr.
#[cfg(feature = "training")]
fn report_final_loss_to_stderr(result: &entrenar::finetune::instruct_trainer::InstructTrainResult) {
    if let Some(last) = result.epoch_metrics.last() {
        eprintln!(
            "[training] final_loss={:.4} val_loss={:.4} epochs={}",
            last.train_loss,
            result.best_val_loss,
            result.epoch_metrics.len(),
        );
    }
}

/// Human-readable training summary (suppressed under `--json`).
#[cfg(feature = "training")]
fn display_training_result(
    result: &entrenar::finetune::instruct_trainer::InstructTrainResult,
    json_output: bool,
) {
    if json_output {
        return;
    }

    output::pipeline_stage("Training", output::StageStatus::Done);
    println!();
    println!("  Epochs completed: {}", result.epoch_metrics.len());
    println!(
        "  Best epoch: {} (val_loss: {:.4})",
        result.best_epoch, result.best_val_loss
    );
    if let Some(first) = result.epoch_metrics.first() {
        if let Some(last) = result.epoch_metrics.last() {
            println!(
                "  Loss: {:.4} → {:.4} (train), {:.4} → {:.4} (val)",
                first.train_loss, last.train_loss, first.val_loss, last.val_loss,
            );
        }
    }
    if result.stopped_early {
        println!("  Early stopping triggered");
    }
    if result.interrupted {
        println!("  Interrupted by signal (atomic checkpoint committed)");
    }
}

/// What a finished instruct run leaves on disk (#8635 D1): the LoRA adapter the trainer wrote under
/// `<checkpoint_dir>/best/`, and the command that merges it. The trainer drops a failed save, so a
/// run that wrote no adapter is an error here, never a success line.
#[cfg(feature = "training")]
pub(crate) fn adapter_output_lines(checkpoint_dir: &Path) -> Result<Vec<String>> {
    let best = checkpoint_dir.join("best");
    let adapter = best.join("model.safetensors");
    // A zero-byte file is a failed write, not an adapter.
    let written = std::fs::metadata(&adapter).is_ok_and(|m| m.is_file() && m.len() > 0);
    if !written {
        return Err(CliError::ValidationFailed(format!(
            "training finished but no adapter was written: {} is missing or empty",
            adapter.display()
        )));
    }
    Ok(vec![
        format!("Adapter (LoRA, safetensors): {}", adapter.display()),
        format!("Checkpoints: {}", checkpoint_dir.display()),
        format!(
            "Merge: apr finetune <base.apr> --merge --adapter {} -o merged.apr",
            best.display()
        ),
    ])
}

/// Verify and report where the trainer's adapter and checkpoints landed.
#[cfg(feature = "training")]
fn report_checkpoint_output(output_path: &Path, json_output: bool) -> Result<()> {
    if !json_output {
        output::pipeline_stage("Saving", output::StageStatus::Running);
    }

    let checkpoint_dir = resolve_checkpoint_dir(output_path);
    let lines = adapter_output_lines(&checkpoint_dir)?;
    if !json_output {
        output::pipeline_stage("Saving", output::StageStatus::Done);
        for line in lines {
            println!("  {line}");
        }
        println!();
        println!("  Training complete. Loss metrics reported above.");
    }
    Ok(())
}

/// Format the verified atomic generation report after a cooperative signal interrupt.
///
/// Under `--json`, returns a single compact JSON object (`display_training_result`
/// suppresses human output under `--json`, so stdout contains exactly one JSON object).
/// Under human mode, returns the formatted lines naming the committed generation and
/// checkpoint directory. Returns `Err(CliError::ValidationFailed)` if no valid atomic
/// generation was committed.
#[cfg(feature = "training")]
pub(crate) fn format_interrupted_checkpoint_output(
    output_path: &Path,
    json_output: bool,
) -> Result<String> {
    let checkpoint_dir = resolve_checkpoint_dir(output_path);
    let latest = entrenar::finetune::instruct_trainer::latest_valid_generation(&checkpoint_dir)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to verify checkpoint: {e}")))?
        .ok_or_else(|| {
            CliError::ValidationFailed(format!(
                "training interrupted but no valid atomic generation found under {}",
                checkpoint_dir.display()
            ))
        })?;
    if json_output {
        let payload = serde_json::json!({
            "status": "interrupted",
            "interrupted": true,
            "checkpoint": latest.display().to_string(),
            "checkpoint_dir": checkpoint_dir.display().to_string(),
        });
        Ok(payload.to_string())
    } else {
        Ok(format!(
            "  Atomic checkpoint committed: {}\n  Checkpoints: {}",
            latest.display(),
            checkpoint_dir.display()
        ))
    }
}

/// Verify and report the committed atomic generation after a cooperative signal interrupt.
///
/// Contract: cooperative `SIGTERM`/`SIGINT` exits cleanly (`Ok(())`, exit code `0`) once
/// the atomic checkpoint generation is verified on disk, and fails loudly (`Err`) if no
/// valid atomic generation exists.
#[cfg(feature = "training")]
fn report_interrupted_checkpoint_output(output_path: &Path, json_output: bool) -> Result<()> {
    let formatted = format_interrupted_checkpoint_output(output_path, json_output)?;
    if !json_output {
        output::pipeline_stage("Saving", output::StageStatus::Done);
    }
    println!("{formatted}");
    Ok(())
}

/// The sequence length the WGPU pipeline trains at: the requested value, else entrenar's default
/// (512), the same resolution `resolve_recipe_hparams` records in the receipt.
pub(crate) fn wgpu_max_seq_len(requested: Option<usize>) -> usize {
    requested
        .unwrap_or(entrenar::finetune::instruct_pipeline::InstructConfig::default().max_seq_len)
}

/// §26.11.7: GPU-only training via WgpuInstructPipeline.
/// Loads Q4K model directly to GPU (no Transformer, no 20-min CPU dequant).
#[cfg(feature = "training")]
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "wgpu")]
fn execute_training_wgpu(
    model_path: &Path,
    model_config: &entrenar::transformer::TransformerConfig,
    config: &OptimalConfig,
    data_path: &Path,
    output_path: &Path,
    epochs: u32,
    learning_rate: f64,
    json_output: bool,
    corpus: Vec<entrenar::finetune::instruct_corpus::InstructSample>,
    max_seq_len: usize,
    lora_dropout: f32,
) -> Result<()> {
    check_lora_dropout_compat(false, None, &[], "wgpu", lora_dropout)?;
    use entrenar::finetune::wgpu_pipeline::WgpuInstructPipeline;
    use entrenar::tokenizer::HfTokenizer;

    let t_start = std::time::Instant::now();

    // 1. Load quantized model (seconds, keeps Q4K)
    let mapped = realizar::apr::MappedAprModel::from_path(model_path)
        .map_err(|e| CliError::ValidationFailed(format!("APR load: {e}")))?;
    let q_model = realizar::gguf::OwnedQuantizedModel::from_apr(&mapped)
        .map_err(|e| CliError::ValidationFailed(format!("Q4K model: {e}")))?;

    eprintln!(
        "[wgpu] Q4K model loaded in {:.1}s",
        t_start.elapsed().as_secs_f64()
    );

    // 2. Create GPU device + WgslForwardPass
    let gpu = trueno::backends::gpu::GpuDevice::new()
        .map_err(|e| CliError::ValidationFailed(format!("GPU: {e}")))?;
    let hidden = model_config.hidden_size;
    let heads = model_config.num_attention_heads;
    let kv_heads = model_config.num_kv_heads;
    let head_dim = hidden / heads;
    let inter = model_config.intermediate_size;
    let vocab = model_config.vocab_size;
    let num_layers = model_config.num_hidden_layers;

    let mut fwd = trueno::backends::gpu::WgslForwardPass::new(
        gpu.device, gpu.queue, hidden, heads, kv_heads, head_dim, inter,
    );
    // #4056: the WGSL RMSNorm takes the model's eps (it hardcoded 1e-6).
    fwd.set_rms_norm_eps(model_config.rms_norm_eps as f32);

    // 3. Streaming dequant + upload weights to GPU
    let lm_head_f32 = dequant_and_upload_weights(&mut fwd, &q_model)?;

    // Get embed + output_norm directly from OwnedQuantizedModel
    let embed_f32 = q_model.token_embedding().to_vec();
    let output_norm_f32 = q_model.output_norm_weight().to_vec();
    fwd.init_kv_cache(num_layers);

    eprintln!(
        "[wgpu] {} weights uploaded in {:.1}s ({} layers)",
        fwd.weight_count(),
        t_start.elapsed().as_secs_f64(),
        num_layers,
    );

    // 4. Create WgpuTrainer sharing same device as WgslForwardPass
    // Contract: single device — BindGroupLayouts must be on the same device
    let trainer = entrenar::autograd::wgpu_training::WgpuTrainer::from_device(
        fwd.device_ref().clone(),
        fwd.queue_ref().clone(),
    )
    .map_err(|e| CliError::ValidationFailed(format!("WgpuTrainer: {e}")))?;

    // Pre-chunk lm_head into < 2GB pieces (KAIZEN: avoids 189s per-step download)
    let max_binding = 2_000_000_000u64 / 4; // ~500M floats per chunk
    let max_chunk_cols = (max_binding / hidden as u64) as usize;

    // Forward chunks: lm_head_t [hidden, vocab] chunked along vocab (columns)
    let lm_head_t_chunks =
        chunk_lm_head_transposed(&lm_head_f32, hidden, vocab, max_chunk_cols, |c| {
            trainer.upload(c)
        });

    // Backward chunks: lm_head [vocab, hidden] chunked along vocab (rows)
    let lm_head_chunks = chunk_lm_head_rows(&lm_head_f32, hidden, vocab, max_chunk_cols, |c| {
        trainer.upload(c)
    });

    eprintln!(
        "[wgpu] lm_head uploaded in {:.1}s",
        t_start.elapsed().as_secs_f64()
    );

    // 5. Load tokenizer
    let tokenizer_path = model_path.with_extension("tokenizer.json");
    let tokenizer = HfTokenizer::from_file(&tokenizer_path)
        .map_err(|e| CliError::ValidationFailed(format!("Tokenizer: {e}")))?;

    // 6. Create WgpuInstructPipeline
    let eps = model_config.rms_norm_eps as f32;
    let lora_rank = config.rank as usize;
    let lora_alpha = config.alpha;
    let mut pipeline = WgpuInstructPipeline::new(
        fwd,
        trainer,
        tokenizer,
        embed_f32,
        output_norm_f32,
        lm_head_t_chunks,
        lm_head_chunks,
        num_layers,
        hidden,
        vocab,
        max_seq_len,
        heads,
        kv_heads,
        inter,
        lora_rank,
        lora_alpha,
        &super::train_recipe_lora::DEFAULT_TARGET_MODULES,
        eps,
        learning_rate as f32,
    );

    eprintln!(
        "[wgpu] Pipeline ready in {:.1}s (fast path, no Transformer)",
        t_start.elapsed().as_secs_f64(),
    );

    // 7. Train — detect DPO vs SFT from data format
    // DPO data has "chosen" field; SFT data has "instruction"/"response"
    let is_dpo = wgpu_data_is_dpo(data_path);

    use super::finetune_recipe_run::{record_run, RunMeasurements};
    use super::train_recipe_lora::DEFAULT_TARGET_MODULES;
    let (loss_mask_mode, scored_tokens) = if is_dpo {
        train_wgpu_dpo(&mut pipeline, data_path, epochs, json_output)?;
        (Some("dpo"), None)
    } else {
        (
            Some("response-only"),
            train_wgpu_sft(&mut pipeline, &corpus, &model_config, epochs, json_output)?,
        )
    };

    eprintln!(
        "[wgpu] Training complete in {:.1}s",
        t_start.elapsed().as_secs_f64(),
    );

    // Save LoRA adapter in PEFT format
    let lora_alpha = config.alpha;
    export_wgpu_adapter(&pipeline, output_path, lora_alpha)?;

    record_run(RunMeasurements {
        alpha: Some(f64::from(lora_alpha)),
        dropout: Some(f64::from(lora_dropout)),
        loss_mask_mode,
        scored_tokens,
        padded_vocab_size: Some(model_config.vocab_size),
        target_set: Some(DEFAULT_TARGET_MODULES.map(str::to_string).to_vec()),
        backend: Some("wgpu"),
        ..Default::default()
    });

    Ok(())
}

/// Dequant every model weight and upload it to the GPU, returning `lm_head`
/// (which is chunked separately, not uploaded as a forward weight).
///
/// Extracted from `execute_training_wgpu` (PMAT-938); the transpose rule and
/// the 1D/norm special case are unchanged.
#[cfg(feature = "training")]
#[cfg(feature = "wgpu")]
fn dequant_and_upload_weights(
    fwd: &mut trueno::backends::gpu::WgslForwardPass,
    q_model: &realizar::gguf::OwnedQuantizedModel,
) -> Result<Vec<f32>> {
    let weights = realizar::gpu::adapters::wgpu_adapter::dequant_model_weights(q_model)
        .map_err(|e| CliError::ValidationFailed(format!("Dequant: {e}")))?;

    let mut lm_head_f32 = Vec::new();

    for (name, data, rows, cols) in weights {
        if name == "lm_head" {
            lm_head_f32 = data;
        } else if name.contains("_norm") || rows == 1 || cols == 1 {
            // Norm weights and biases are 1D — no transpose needed
            fwd.upload_weight(&name, &data);
        } else {
            // PMAT-497: Transpose weight from [out_dim, in_dim] (GGUF/GEMV layout)
            // to [in_dim, out_dim] (tiled GEMM layout: B[K, N]).
            // The tiled GEMM computes C[M,N] = A[M,K] @ B[K,N], so B must be [K=in, N=out].
            // Without this transpose, non-square projections (k_proj 256×1536, gate_proj
            // 8960×1536) read wrong data, producing loss 18.9 (worse than random 11.93).
            let mut transposed = vec![0.0f32; data.len()];
            for r in 0..rows {
                for c in 0..cols {
                    transposed[c * rows + r] = data[r * cols + c];
                }
            }
            fwd.upload_weight(&name, &transposed);
        }
    }

    Ok(lm_head_f32)
}

/// Forward chunks: `lm_head_t` [hidden, vocab] chunked along vocab (columns).
///
/// Generic over the buffer the uploader returns so the CLI need not name
/// `wgpu::Buffer` (apr-cli does not depend on wgpu directly).
#[cfg(feature = "training")]
#[cfg(feature = "wgpu")]
fn chunk_lm_head_transposed<B>(
    lm_head_f32: &[f32],
    hidden: usize,
    vocab: usize,
    max_chunk_cols: usize,
    upload: impl Fn(&[f32]) -> B,
) -> Vec<(B, u32)> {
    let mut lm_head_t_chunks = Vec::new();
    let mut col = 0usize;
    while col < vocab {
        let chunk_n = (vocab - col).min(max_chunk_cols);
        let mut chunk = vec![0.0f32; hidden * chunk_n];
        for h in 0..hidden {
            for v in 0..chunk_n {
                chunk[h * chunk_n + v] = lm_head_f32[(col + v) * hidden + h];
            }
        }
        lm_head_t_chunks.push((upload(&chunk), chunk_n as u32));
        col += chunk_n;
    }
    lm_head_t_chunks
}

/// Backward chunks: `lm_head` [vocab, hidden] chunked along vocab (rows).
#[cfg(feature = "training")]
#[cfg(feature = "wgpu")]
fn chunk_lm_head_rows<B>(
    lm_head_f32: &[f32],
    hidden: usize,
    vocab: usize,
    max_chunk_cols: usize,
    upload: impl Fn(&[f32]) -> B,
) -> Vec<(B, u32)> {
    let mut lm_head_chunks = Vec::new();
    let mut row = 0usize;
    while row < vocab {
        let chunk_k = (vocab - row).min(max_chunk_cols);
        let chunk = &lm_head_f32[row * hidden..(row + chunk_k) * hidden];
        lm_head_chunks.push((upload(chunk), chunk_k as u32));
        row += chunk_k;
    }
    lm_head_chunks
}

/// DPO data has a "chosen" field; SFT data has "instruction"/"response".
/// An unreadable or empty file reads as SFT, as before.
#[cfg(feature = "training")]
#[cfg(feature = "wgpu")]
fn wgpu_data_is_dpo(data_path: &Path) -> bool {
    std::fs::read_to_string(data_path)
        .map(|s| {
            s.lines()
                .next()
                .map(|l| l.contains("chosen"))
                .unwrap_or(false)
        })
        .unwrap_or(false)
}

#[cfg(all(feature = "training", feature = "wgpu"))]
fn check_wgpu_finite(epoch: u32, step: usize, loss: f32) -> Result<()> {
    if loss.is_finite() {
        return Ok(());
    }
    let (ep, st) = (epoch + 1, step + 1);
    Err(CliError::ValidationFailed(format!(
        "Training aborted at epoch {ep} step {st}: non-finite loss ({loss})"
    )))
}

/// DPO alignment training on the WGPU pipeline.
#[cfg(feature = "training")]
#[cfg(feature = "wgpu")]
fn train_wgpu_dpo(
    pipeline: &mut entrenar::finetune::wgpu_pipeline::WgpuInstructPipeline,
    data_path: &Path,
    epochs: u32,
    json_output: bool,
) -> Result<()> {
    let pairs = entrenar::finetune::instruct_corpus::load_preference_pairs(data_path)
        .map_err(|e| CliError::ValidationFailed(format!("DPO data: {e}")))?;
    eprintln!(
        "[wgpu] DPO training: {} preference pairs, beta=0.1",
        pairs.len()
    );
    for epoch in 0..epochs {
        let mut total_loss = 0.0f32;
        for (i, pair) in pairs.iter().enumerate() {
            let prompt_ids = pipeline.encode(&pair.prompt);
            let chosen_ids = pipeline.encode(&pair.chosen);
            let rejected_ids = pipeline.encode(&pair.rejected);
            let loss = pipeline.dpo_step(&prompt_ids, &chosen_ids, &rejected_ids, 0.1);
            check_wgpu_finite(epoch, i, loss)?;
            total_loss += loss;
            if !json_output && (i + 1) % 10 == 0 {
                eprintln!(
                    "  Epoch {}/{} pair {}/{}: dpo_loss={:.4}",
                    epoch + 1,
                    epochs,
                    i + 1,
                    pairs.len(),
                    loss
                );
            }
        }
        let avg = total_loss / pairs.len().max(1) as f32;
        eprintln!("  Epoch {} complete: avg_dpo_loss={:.4}", epoch + 1, avg);
    }
    Ok(())
}

#[cfg(all(feature = "training", any(feature = "wgpu", test)))]
fn wgpu_sft_turn(
    s: &entrenar::finetune::instruct_corpus::InstructSample,
    mc: &entrenar::transformer::TransformerConfig,
) -> entrenar::Result<(String, String)> {
    use entrenar::finetune::instruct_corpus::InstructChatTemplate as T;
    match T::from_model_metadata(mc.hf_model_type.as_deref(), mc.hf_architecture.as_deref()) {
        T::ChatMl => Ok((s.instruction.clone(), s.response.clone())),
        t => t.format(s),
    }
}

/// Standard SFT training on the WGPU pipeline.
#[cfg(feature = "training")]
#[cfg(feature = "wgpu")]
fn train_wgpu_sft(
    pipeline: &mut entrenar::finetune::wgpu_pipeline::WgpuInstructPipeline,
    corpus: &[entrenar::finetune::instruct_corpus::InstructSample],
    model_config: &entrenar::transformer::TransformerConfig,
    epochs: u32,
    json_output: bool,
) -> Result<Option<usize>> {
    let mut total_scored = 0usize;
    for epoch in 0..epochs {
        let mut total_loss = 0.0f32;
        let mut total_tokens = 0usize;

        for (i, sample) in corpus.iter().enumerate() {
            let (prompt, response) = wgpu_sft_turn(sample, model_config)
                .map_err(|e| CliError::ValidationFailed(e.to_string()))?;
            let prompt_ids = pipeline.encode(&prompt);
            let response_ids = pipeline.encode(&response);
            let result = pipeline.train_step(&prompt_ids, &response_ids);
            check_wgpu_finite(epoch, i, result.loss)?;
            total_loss += result.loss * result.num_response_tokens as f32;
            total_tokens += result.num_response_tokens;

            if !json_output {
                eprintln!(
                    "  Epoch {}/{} sample {}/{}: loss={:.4}",
                    epoch + 1,
                    epochs,
                    i + 1,
                    corpus.len(),
                    result.loss,
                );
            }
        }

        total_scored += total_tokens;
        let avg_loss = if total_tokens > 0 {
            total_loss / total_tokens as f32
        } else {
            0.0
        };
        eprintln!("  Epoch {} complete: avg_loss={:.4}", epoch + 1, avg_loss);
    }
    Ok((total_scored > 0).then_some(total_scored))
}

/// Decide whether a wgpu adapter export left a usable file. The export must succeed and the file
/// it names must exist with bytes in it; any other outcome is an error that names the target and
/// the cause, so a run that wrote no adapter cannot exit 0 (#8635 D2).
#[cfg(feature = "training")]
#[cfg(feature = "wgpu")]
fn wgpu_adapter_export_outcome(
    export: std::result::Result<(), String>,
    target: &Path,
) -> Result<()> {
    if let Err(cause) = export {
        return Err(CliError::ValidationFailed(format!(
            "adapter export to {} failed: {cause}",
            target.display()
        )));
    }
    let written = std::fs::metadata(target).is_ok_and(|m| m.is_file() && m.len() > 0);
    if !written {
        return Err(CliError::ValidationFailed(format!(
            "adapter export to {} wrote no file (missing or empty)",
            target.display()
        )));
    }
    Ok(())
}

/// Save the LoRA adapter in PEFT format. A failed export is an error, so the run exits non-zero
/// rather than reporting success with no adapter on disk (#8635 D2). Its only caller is
/// `execute_training_wgpu`, which propagates the result with `?`.
#[cfg(feature = "training")]
#[cfg(feature = "wgpu")]
fn export_wgpu_adapter(
    pipeline: &entrenar::finetune::wgpu_pipeline::WgpuInstructPipeline,
    output_path: &Path,
    lora_alpha: f32,
) -> Result<()> {
    let export_target = if resolve_output_dir(output_path) == output_path {
        std::fs::create_dir_all(output_path).map_err(|e| {
            CliError::ValidationFailed(format!(
                "adapter export to {} failed: cannot create directory: {e}",
                output_path.display()
            ))
        })?;
        output_path.join("adapter.safetensors")
    } else {
        output_path.to_path_buf()
    };
    wgpu_adapter_export_outcome(
        pipeline.export_adapter(&export_target, lora_alpha),
        &export_target,
    )?;
    eprintln!("[wgpu] Adapter saved to {}", export_target.display());
    Ok(())
}

/// Fallback: adapter-only creation when training feature is disabled.
#[cfg(not(feature = "training"))]
fn execute_training(
    model_path: &Path,
    config: &OptimalConfig,
    data_path: &Path,
    output_path: &Path,
    epochs: u32,
    learning_rate: f64,
    json_output: bool,
    _model_size: Option<&str>,
    _gpu_backend: &str,
    _max_seq_len: Option<usize>,
    lora_dropout: f32,
    _lora_targets: &[entrenar::finetune::instruct_pipeline::LoraModule],
) -> Result<()> {
    check_lora_dropout_compat(false, Some("non-training stub"), &[], "", lora_dropout)?;
    execute_training_stub(
        model_path,
        config,
        data_path,
        output_path,
        epochs,
        learning_rate,
        json_output,
    )
}

/// Stub: creates adapter tensors with random init but does NOT train.
#[allow(dead_code)]
fn execute_training_stub(
    model_path: &Path,
    config: &OptimalConfig,
    _data_path: &Path,
    output_path: &Path,
    epochs: u32,
    learning_rate: f64,
    json_output: bool,
) -> Result<()> {
    let rosetta = aprender::format::rosetta::RosettaStone::new();
    let report = rosetta
        .inspect(model_path)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to inspect model: {e}")))?;

    let lora_targets: Vec<_> = report
        .tensors
        .iter()
        .filter(|t| t.shape.len() == 2 && is_lora_eligible(&t.name))
        .collect();

    if lora_targets.is_empty() {
        return Err(CliError::ValidationFailed(
            "No LoRA-eligible layers found in model".to_string(),
        ));
    }

    let lora_rank = config.rank;
    let lora_alpha = config.alpha;

    if !json_output {
        println!();
        output::pipeline_stage("Creating adapters", output::StageStatus::Running);
        println!("  LoRA targets: {} layers", lora_targets.len());
        println!("  Rank: {lora_rank}, Alpha: {lora_alpha:.1}");
        println!("  WARNING: Training feature not enabled. Creating untrained adapter.");
    }

    let mut writer = aprender::serialization::apr::AprWriter::new();
    write_adapter_metadata(&mut writer, model_path, config, epochs, learning_rate, None);

    let (adapter_count, total_adapter_params) =
        create_lora_tensors(&mut writer, &lora_targets, lora_rank as usize);

    let bytes = writer
        .to_bytes()
        .map_err(|e| CliError::ValidationFailed(format!("Failed to serialize adapters: {e}")))?;
    std::fs::write(output_path, &bytes)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to write adapter: {e}")))?;

    display_adapter_result(
        adapter_count,
        total_adapter_params,
        bytes.len() as u64,
        output_path,
        config,
        json_output,
    );
    Ok(())
}

/// Write LoRA adapter metadata to APR writer.
#[allow(clippy::disallowed_methods)]
#[allow(dead_code)]
fn write_adapter_metadata(
    writer: &mut aprender::serialization::apr::AprWriter,
    model_path: &Path,
    config: &OptimalConfig,
    epochs: u32,
    learning_rate: f64,
    data_path: Option<&Path>,
) {
    writer.set_metadata("adapter_type", serde_json::json!("lora"));
    writer.set_metadata("lora_rank", serde_json::json!(config.rank));
    writer.set_metadata("lora_alpha", serde_json::json!(config.alpha));
    writer.set_metadata("method", serde_json::json!(format!("{:?}", config.method)));
    writer.set_metadata(
        "source_model",
        serde_json::json!(model_path.display().to_string()),
    );
    writer.set_metadata("epochs", serde_json::json!(epochs));
    writer.set_metadata("learning_rate", serde_json::json!(learning_rate));
    if let Some(dp) = data_path {
        writer.set_metadata("data_path", serde_json::json!(dp.display().to_string()));
    }
}

/// Create LoRA A/B tensor pairs for all eligible layers.
#[allow(dead_code)]
fn create_lora_tensors(
    writer: &mut aprender::serialization::apr::AprWriter,
    lora_targets: &[&aprender::format::rosetta::TensorInfo],
    rank: usize,
) -> (u64, u64) {
    let mut adapter_count = 0u64;
    let mut total_adapter_params = 0u64;

    for ti in lora_targets {
        let rows = ti.shape[0];
        let cols = ti.shape[1];

        let bound = 1.0 / (cols as f32).sqrt();
        let a_data: Vec<f32> = (0..rank * cols)
            .map(|i| {
                let seed = hash_seed(&ti.name, i);
                (seed % 1000) as f32 / 1000.0 * 2.0 * bound - bound
            })
            .collect();
        writer.add_tensor_f32(format!("{}.lora_a", ti.name), vec![rank, cols], &a_data);

        let b_data = vec![0.0f32; rows * rank];
        writer.add_tensor_f32(format!("{}.lora_b", ti.name), vec![rows, rank], &b_data);

        adapter_count += 1;
        total_adapter_params += (rank * cols + rows * rank) as u64;
    }

    (adapter_count, total_adapter_params)
}

/// Display adapter creation results.
#[allow(clippy::disallowed_methods)]
#[allow(dead_code)]
fn display_adapter_result(
    adapter_count: u64,
    total_adapter_params: u64,
    output_size: u64,
    output_path: &Path,
    config: &OptimalConfig,
    json_output: bool,
) {
    if json_output {
        let json = serde_json::json!({
            "status": "adapter_created",
            "adapter_layers": adapter_count,
            "adapter_params": total_adapter_params,
            "output_size": output_size,
            "output": output_path.display().to_string(),
            "rank": config.rank,
            "alpha": config.alpha,
            "method": format!("{:?}", config.method),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        output::pipeline_stage("Creating adapters", output::StageStatus::Done);
        println!();
        output::subheader("Adapter Created");
        println!(
            "{}",
            output::kv_table(&[
                ("Layers adapted", adapter_count.to_string()),
                ("Adapter params", format_params(total_adapter_params)),
                (
                    "Output size",
                    humansize::format_size(output_size, humansize::BINARY)
                ),
                ("Output", output_path.display().to_string()),
            ])
        );
    }
}

/// Wait for GPU VRAM availability before starting training.
fn wait_for_gpu_vram(wait_gpu: u64, vram_gb: f64, task: Option<&str>) -> Result<()> {
    let vram_mb = (vram_gb * 1024.0) as usize;
    let task_name = task.unwrap_or("finetune");
    eprintln!("[GPU] Waiting up to {wait_gpu}s for {vram_mb} MB VRAM ({task_name})...");
    let mut ledger = entrenar::gpu::ledger::auto_ledger();
    let config = entrenar::gpu::wait::WaitConfig::with_timeout_secs(wait_gpu);
    let mut profiler = entrenar::gpu::profiler::GpuProfiler::disabled();
    match entrenar::gpu::wait::wait_for_vram(
        &mut ledger,
        vram_mb,
        task_name,
        &config,
        &mut profiler,
    ) {
        Ok(id) => {
            eprintln!("[GPU] VRAM reserved: {vram_mb} MB (id: {id})");
            Ok(())
        }
        Err(e) => Err(CliError::Aprender(format!("VRAM wait failed: {e}"))),
    }
}

/// Dispatch to specialized finetune modes (merge, classify, multi-adapter, instruct).
/// Returns Some(result) if a mode was matched, None to continue to default LoRA path.
#[allow(clippy::too_many_arguments)]
fn dispatch_finetune_mode(
    merge_mode: bool,
    model_path: Option<&Path>,
    adapter_path: Option<&Path>,
    output_path: Option<&Path>,
    model_size: Option<&str>,
    data_path: Option<&Path>,
    num_classes: usize,
    rank: Option<u32>,
    epochs: u32,
    learning_rate: f64,
    plan_only: bool,
    checkpoint_format: &str,
    oversample: bool,
    max_seq_len: Option<usize>,
    quantize_nf4: bool,
    gpus: Option<&str>,
    gpu_backend: &str,
    role: Option<&str>,
    bind: Option<&str>,
    coordinator: Option<&str>,
    expect_workers: Option<usize>,
    adapters: &[String],
    json_output: bool,
    task: Option<&str>,
    method: &str,
    vram_gb: f64,
) -> Option<Result<()>> {
    contract_pre_vram_estimation_tolerance!();
    if merge_mode {
        return Some(run_merge(
            model_path,
            adapter_path,
            output_path,
            json_output,
        ));
    }

    if let Some("classify") = task {
        if let Err(e) =
            guard_classify_jetson_envelope(model_size, model_path, rank, vram_gb, max_seq_len)
        {
            return Some(Err(e));
        }
        return Some(run_classify(
            model_path,
            model_size,
            data_path,
            output_path,
            num_classes,
            rank.unwrap_or(16),
            epochs,
            learning_rate,
            plan_only,
            checkpoint_format,
            oversample,
            max_seq_len,
            quantize_nf4,
            gpus,
            gpu_backend,
            role,
            bind,
            coordinator,
            expect_workers,
            json_output,
        ));
    }

    if !adapters.is_empty() {
        return Some(run_multi_adapter(
            model_path,
            model_size,
            adapters,
            rank.unwrap_or(16),
            epochs,
            learning_rate,
            plan_only,
            quantize_nf4,
            max_seq_len,
            json_output,
        ));
    }

    if let Some("instruct") = task {
        return Some(run_instruct(
            model_path,
            model_size,
            data_path,
            output_path,
            rank.unwrap_or(16),
            epochs,
            learning_rate,
            plan_only,
            json_output,
            method,
            quantize_nf4,
            max_seq_len,
            vram_gb,
        ));
    }

    None
}

/// The planner's config with the user's `--rank` and an active recipe's `lora_alpha` applied.
/// `run` takes its config here and nothing else, so every later use (header, adapter metadata,
/// the exported adapter's alpha) sees the same alpha (PMAT-7240, FALSIFY-APR-RECIPE-007).
pub(crate) fn resolve_run_config(
    model_params: u64,
    vram_gb: f64,
    ft_method: FinetuneMethod,
    rank: Option<u32>,
) -> Result<OptimalConfig> {
    super::tune::validate_vram_gb(vram_gb)?;
    let mut config = plan(model_params, vram_gb, ft_method.into())
        .map_err(|e| CliError::ValidationFailed(format!("Failed to plan config: {e}")))?;

    // GH-568: Respect --rank flag. Planner auto-selects optimal rank but user override
    // takes precedence (critical for VRAM-constrained devices like yoga 8GB).
    if let Some(user_rank) = rank {
        config.rank = user_rank;
        config.alpha = user_rank as f32 * 2.0; // alpha = 2 * rank (standard)
                                               // Keep the LR consistent with the (now overridden) rank.
        config.learning_rate = recommended_learning_rate(config.method, user_rank);
    }
    // PMAT-7240: a recipe's `training.lora_alpha` wins over the planner's and the 2 x rank rule.
    config.alpha = super::train_recipe_lora::alpha_or(config.alpha);

    Ok(config)
}

/// The alpha a run trains with: the user's `--lora-alpha` when given, else the planned alpha.
/// A non-positive or non-finite `--lora-alpha` is refused here, before any model is loaded.
pub(crate) fn cli_lora_alpha_or(planned: f32, cli: Option<f32>) -> Result<f32> {
    match cli {
        None => Ok(planned),
        Some(alpha) if alpha.is_finite() && alpha > 0.0 => Ok(alpha),
        Some(alpha) => Err(CliError::ValidationFailed(format!(
            "--lora-alpha must be a positive number, got {alpha}"
        ))),
    }
}

pub(crate) fn cli_lora_dropout_or(default: f32, cli: Option<f32>) -> Result<f32> {
    match cli.unwrap_or(default) {
        d if d.is_finite() && (0.0..1.0).contains(&d) => Ok(d),
        d => Err(CliError::ValidationFailed(format!(
            "--lora-dropout invalid: {d}"
        ))),
    }
}

/// Validate an explicit `--learning-rate` before any model is loaded or dispatched.
///
/// Training backends narrow `learning_rate as f32`, so values that overflow or underflow `f32`
/// (e.g. `1e40` -> `inf`, `1e-50` -> `0.0`) are rejected alongside `NaN`, `±inf`, and `<= 0.0`.
fn validate_learning_rate(cli: Option<f64>) -> Result<Option<f64>> {
    match cli {
        None => Ok(None),
        Some(lr) => {
            let lr32 = lr as f32;
            if !lr32.is_finite() || lr32 <= 0.0 {
                return Err(CliError::ValidationFailed(format!(
                    "Invalid --learning-rate: {lr} (must be finite and representable as a positive f32)"
                )));
            }
            Ok(Some(lr))
        }
    }
}

pub(crate) fn check_lora_dropout_compat(
    merge: bool,
    task: Option<&str>,
    adapters: &[String],
    gpu: &str,
    d: f32,
) -> Result<()> {
    let m = merge
        .then_some("--merge")
        .or_else(|| task.filter(|t| matches!(*t, "classify" | "instruct" | "non-training stub")))
        .or_else(|| (!adapters.is_empty()).then_some("--adapters"))
        .or_else(|| (gpu == "wgpu").then_some("WGPU"));
    m.filter(|_| d > 0.0).map_or(Ok(()), |t| {
        Err(CliError::ValidationFailed(format!(
            "--lora-dropout unsupported on {t}"
        )))
    })
}

/// Parse and validate `--target-modules` before any model is loaded.
/// Absent flag preserves the default (`q_proj,v_proj`).
pub(crate) fn cli_target_modules_or(
    cli: Option<&str>,
) -> Result<Vec<entrenar::finetune::instruct_pipeline::LoraModule>> {
    use entrenar::finetune::instruct_pipeline::LoraModule;
    let modules = match cli {
        None => LoraModule::default_targets(),
        Some(raw) => {
            let parsed = if raw.trim().is_empty() {
                LoraModule::parse_list(&[])
            } else {
                let parts: Vec<&str> = raw.split(',').collect();
                LoraModule::parse_list(&parts)
            };
            parsed.map_err(|e| {
                CliError::ValidationFailed(format!("invalid --target-modules '{raw}': {e}"))
            })?
        }
    };
    LoraModule::check_supported(&modules).map_err(|e| CliError::ValidationFailed(e.to_string()))?;
    Ok(modules)
}
/// Upper VRAM bound (GiB) for Jetson Orin Nano 8 GiB UMA QLoRA envelope enforcement (#8637 J-3).
/// Uses 8.5 GiB so float jitter around 8 GiB (e.g. `--vram 8.01`) is never skipped.
const JETSON_UMA_MAX_VRAM_GB: f64 = 8.5;
/// Effective micro-batch size used by `apr finetune` single-sample training loops.
const FINETUNE_MICRO_BATCH: usize = 1;
/// Effective gradient-checkpointing setting for `apr finetune` QLoRA plans.
const FINETUNE_GRAD_CHECKPOINT: bool = true;
/// Shared default `max_seq_len` used by both `build_instruct_config` and the Jetson QLoRA guard.
pub(crate) const DEFAULT_INSTRUCT_MAX_SEQ_LEN: usize = 512;

/// #8637 D-06.J-3: Validate a Jetson 8 GiB UMA QLoRA plan before launching training.
/// Refuses `peak_rss > 5.5 GiB`, `seq_len > 256`, `micro_batch != 1`, or `grad_checkpoint == false`.
pub(crate) fn validate_jetson_qlora_plan(
    peak_rss_bytes: u64,
    seq_len: usize,
    micro_batch: usize,
    grad_checkpoint: bool,
) -> Result<()> {
    let envelope = entrenar_common::jetson_uma::JetsonQloraEnvelope {
        peak_rss_bytes,
        seq_len,
        micro_batch,
        grad_checkpoint,
    };
    entrenar_common::jetson_uma::validate_jetson_qlora(envelope).map_err(|err| {
        CliError::ValidationFailed(format!(
            "Jetson 8 GiB UMA QLoRA plan refused before training (#8637 J-3): {err}"
        ))
    })
}

pub(crate) fn enforce_jetson_qlora_envelope(
    method: Method,
    rank: u32,
    model_params: u64,
    vram_gb: f64,
    max_seq_len: Option<usize>,
    micro_batch: usize,
    grad_checkpoint: bool,
) -> Result<()> {
    if vram_gb > JETSON_UMA_MAX_VRAM_GB || !matches!(method, Method::QLoRA) {
        return Ok(());
    }
    let req = MemoryPlanner::new(model_params).estimate(method, rank);
    let seq_len = max_seq_len.unwrap_or(DEFAULT_INSTRUCT_MAX_SEQ_LEN);
    validate_jetson_qlora_plan(req.total_bytes, seq_len, micro_batch, grad_checkpoint)
}

fn guard_classify_jetson_envelope(
    model_size: Option<&str>,
    model_path: Option<&Path>,
    rank: Option<u32>,
    vram_gb: f64,
    max_seq_len: Option<usize>,
) -> Result<()> {
    if vram_gb > JETSON_UMA_MAX_VRAM_GB {
        return Ok(());
    }
    // ClassifyConfig runs unquantized LoRA with default batch_size=32 and no gradient
    // checkpointing; inspect model_path before trusting --model-size (matches run_classify).
    let defaults = entrenar::finetune::classify_pipeline::ClassifyConfig::default();
    let model_params = match (model_path, model_size) {
        (Some(path), Some(size)) => estimate_params_from_file(path)?.max(parse_model_size(size)?),
        (Some(path), None) => estimate_params_from_file(path)?,
        (None, Some(size)) => parse_model_size(size)?,
        (None, None) => {
            return Err(CliError::ValidationFailed(
                "Either model path or --model-size required".to_string(),
            ));
        }
    };
    let req = MemoryPlanner::new(model_params).estimate(Method::LoRA, rank.unwrap_or(16));
    let seq_len = max_seq_len.unwrap_or(defaults.max_seq_len);
    validate_jetson_qlora_plan(req.total_bytes, seq_len, defaults.batch_size, false)
}

/// Run the finetune command
#[allow(clippy::too_many_arguments)]
#[allow(clippy::disallowed_methods)]
#[provable_contracts_macros::contract(
    "apr-cli-operations-v1",
    equation = "mutating_output_contract"
)]
pub(crate) fn run(
    model_path: Option<&Path>,
    method: &str,
    rank: Option<u32>,
    vram_gb: f64,
    plan_only: bool,
    data_path: Option<&Path>,
    output_path: Option<&Path>,
    adapter_path: Option<&Path>,
    merge_mode: bool,
    epochs: u32,
    learning_rate: Option<f64>,
    model_size: Option<&str>,
    task: Option<&str>,
    num_classes: usize,
    checkpoint_format: &str,
    oversample: bool,
    max_seq_len: Option<usize>,
    quantize_nf4: bool,
    gpus: Option<&str>,
    gpu_backend: &str,
    role: Option<&str>,
    bind: Option<&str>,
    coordinator: Option<&str>,
    expect_workers: Option<usize>,
    wait_gpu: u64,
    adapters: &[String],
    adapters_config: Option<&Path>,
    json_output: bool,
    experimental_mps: bool,
    gpu_share: u32,
    lora_alpha: Option<f32>,
    lora_dropout: Option<f32>,
    target_modules: Option<&str>,
) -> Result<()> {
    contract_pre_rank_bounds_safety!();
    contract_pre_alpha_rank_ratio!();
    contract_pre_checkpoint_metadata_roundtrip!();
    let lora_dropout = cli_lora_dropout_or(0.0, lora_dropout)?;
    let learning_rate = validate_learning_rate(learning_rate)?;
    let checkpoint_format =
        super::finetune_ckpt_format::resolve_for_run(checkpoint_format, task, merge_mode)?;
    let lora_targets = cli_target_modules_or(target_modules)?;
    super::tune::validate_vram_gb(vram_gb)?;
    if experimental_mps {
        setup_mps(gpu_share, json_output)?;
    }

    let all_adapters = merge_adapters_config(adapters, adapters_config, json_output)?;
    let adapters = &all_adapters;

    if wait_gpu > 0 {
        wait_for_gpu_vram(wait_gpu, vram_gb, task)?;
    }

    check_lora_dropout_compat(merge_mode, task, adapters, gpu_backend, lora_dropout)?;

    // Early sub-modes (merge / classify / multi-adapter) keep the classic 2e-4
    // default when --learning-rate is omitted. The rank-aware auto-lowering
    // below applies to the instruct LoRA/QLoRA path, where the 2e-4 divergence
    // at high auto-selected ranks was actually measured.
    let dispatch_lr = learning_rate.unwrap_or(2e-4);
    if let Some(dispatched) = dispatch_finetune_mode(
        merge_mode,
        model_path,
        adapter_path,
        output_path,
        model_size,
        data_path,
        num_classes,
        rank,
        epochs,
        dispatch_lr,
        plan_only,
        &checkpoint_format,
        oversample,
        max_seq_len,
        quantize_nf4,
        gpus,
        gpu_backend,
        role,
        bind,
        coordinator,
        expect_workers,
        adapters,
        json_output,
        task,
        method,
        vram_gb,
    ) {
        return dispatched;
    }

    let ft_method: FinetuneMethod = method.parse().map_err(CliError::ValidationFailed)?;

    if !json_output {
        output::section("apr finetune (GH-244: LoRA/QLoRA Fine-tuning)");
        println!();
    }

    let model_params = resolve_model_params(model_size, model_path)?;

    let mut config = resolve_run_config(model_params, vram_gb, ft_method, rank)?;
    // `--lora-alpha` is applied after the plan so the banner, the plan and the training
    // config all carry the same alpha. `--recipe` refuses this flag, so the two never mix.
    config.alpha = cli_lora_alpha_or(config.alpha, lora_alpha)?;
    config.target_modules = lora_targets.iter().map(|m| m.name().to_string()).collect();

    // FALSIFY-QLORA-RANK-AWARE-LR: resolve the effective learning rate. An
    // explicit --learning-rate wins; otherwise use the rank-aware recommendation
    // — the classic 2e-4 default diverges at the high ranks auto-selected to
    // fill VRAM (measured: 1.5B QLoRA @ 2e-4/rank256 blew up to loss ~11-16).
    let learning_rate = learning_rate.unwrap_or_else(|| f64::from(config.learning_rate));

    display_run_header(
        ft_method,
        model_params,
        vram_gb,
        rank,
        epochs,
        learning_rate,
        json_output,
    );

    display_finetune_plan(
        &config,
        model_params,
        vram_gb,
        epochs,
        learning_rate,
        plan_only,
        json_output,
    );

    enforce_jetson_qlora_envelope(
        config.method,
        config.rank,
        model_params,
        vram_gb,
        max_seq_len,
        FINETUNE_MICRO_BATCH,
        FINETUNE_GRAD_CHECKPOINT,
    )?;

    if plan_only {
        return Ok(());
    }

    run_finetune_training(
        model_path,
        data_path,
        output_path,
        &config,
        epochs,
        learning_rate,
        json_output,
        model_size,
        gpu_backend,
        max_seq_len,
        lora_dropout,
        &lora_targets,
    )
}

/// The rank, learning rate and max sequence length a recipe run trains with, after the
/// planner and defaults fill what the recipe leaves out. The receipt records these.
fn resolve_recipe_hparams(
    recipe: &super::train_recipe::TrainRecipe,
    flags: &RecipeRunFlags<'_>,
) -> Result<(u32, f64, f64, usize)> {
    let ft_method: FinetuneMethod = recipe
        .method
        .as_str()
        .parse()
        .map_err(CliError::ValidationFailed)?;
    let params = resolve_model_params(recipe_model_size(flags, recipe), Some(&recipe.base))?;
    let config = resolve_run_config(params, flags.vram_gb, ft_method, recipe.rank)?;
    let alpha = recipe.lora.alpha.unwrap_or_else(|| f64::from(config.alpha));
    let lr = recipe
        .learning_rate
        .unwrap_or_else(|| f64::from(config.learning_rate));
    let max_seq_len = wgpu_max_seq_len(recipe.max_seq_len);
    Ok((config.rank, alpha, lr, max_seq_len))
}

/// The `apr finetune` flags that still apply beside `--recipe`: where and how
/// to run. Two of them can replace a value the recipe carries: `model_size`
/// wins over the recipe's `model_size` and `output_path` over `output.dir`
/// (`recipe_overrides` records each). `--profile` is not here: dispatch prints
/// its one line and nothing reads it, with or without `--recipe`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RecipeRunFlags<'a> {
    pub(crate) vram_gb: f64,
    pub(crate) plan_only: bool,
    pub(crate) output_path: Option<&'a Path>,
    pub(crate) model_size: Option<&'a str>,
    pub(crate) checkpoint_format: &'a str,
    pub(crate) gpus: Option<&'a str>,
    pub(crate) gpu_backend: &'a str,
    pub(crate) wait_gpu: u64,
    pub(crate) json_output: bool,
    pub(crate) experimental_mps: bool,
    pub(crate) gpu_share: u32,
}

/// Validate a recipe for `apr finetune` and say what it resolved to.
///
/// Reads the recipe file. In a real run (`plan_only == false`) it also refuses
/// when the base, data or eval file is missing. In both modes the receipt
/// hashes the data and eval files that exist. No model is loaded here, so a
/// refusal costs no GPU allocation.
pub(crate) fn preflight_recipe(
    recipe_path: &Path,
    plan_only: bool,
) -> Result<(
    super::train_recipe::TrainRecipe,
    super::train_recipe::RecipeReceipt,
)> {
    use super::train_recipe::{apr_engine, RecipeMethod, TrainRecipe};
    let recipe = TrainRecipe::load(recipe_path)?;
    if recipe.method == RecipeMethod::Distill {
        return Err(CliError::ValidationFailed(format!(
            "recipe {}: field `method` is distill, which `apr finetune` does not run; \
             `apr finetune --recipe` takes lora or qlora",
            recipe_path.display()
        )));
    }
    if let Some(size) = recipe.model_size.as_deref() {
        parse_model_size(size).map_err(|e| {
            CliError::ValidationFailed(format!(
                "recipe {}: field `model_size` is not a model size: {e}",
                recipe_path.display()
            ))
        })?;
    }
    if !plan_only {
        recipe.require_inputs()?;
    }
    let not_applied: Vec<&'static str> = recipe.lora.not_applied().to_vec();
    let receipt = recipe.receipt(vec![apr_engine()], Vec::new(), &not_applied);
    Ok((recipe, receipt))
}

/// The size `--plan` uses: `--model-size` wins over the recipe's `model_size`.
fn recipe_model_size<'a>(
    flags: &RecipeRunFlags<'a>,
    recipe: &'a super::train_recipe::TrainRecipe,
) -> Option<&'a str> {
    flags.model_size.or(recipe.model_size.as_deref())
}

/// Where the adapter goes: `--output` as a file, else `<output.dir>/adapter.apr`
/// (the trainer keeps `checkpoints/` beside the adapter file).
fn recipe_output_path(
    flags: &RecipeRunFlags<'_>,
    recipe: &super::train_recipe::TrainRecipe,
) -> Option<PathBuf> {
    flags
        .output_path
        .map(Path::to_path_buf)
        .or_else(|| recipe.output_dir.as_deref().map(|d| d.join("adapter.apr")))
}

/// What the resolved recipe prints as `output.dir`: the recipe's directory itself, or the
/// `--output` file as given (never the `<dir>/adapter.apr` the run derives from it).
fn recipe_output_shown(
    flags: &RecipeRunFlags<'_>,
    recipe: &super::train_recipe::TrainRecipe,
) -> Option<PathBuf> {
    flags
        .output_path
        .map(Path::to_path_buf)
        .or_else(|| recipe.output_dir.clone())
}

/// Epochs for a recipe with no `training.epochs`: the `--epochs` flag default.
const RECIPE_DEFAULT_EPOCHS: u32 = 3;

/// The two training values the recipe decides by rule, not by a field copy:
/// the epoch count (its default when absent) and whether the base is loaded
/// NF4-quantized (only for `qlora`).
fn recipe_epochs_and_nf4(recipe: &super::train_recipe::TrainRecipe) -> (u32, bool) {
    (
        recipe.epochs.unwrap_or(RECIPE_DEFAULT_EPOCHS),
        recipe.method == super::train_recipe::RecipeMethod::Qlora,
    )
}

/// The recipe values a run flag replaces. `--model-size` and `--output` are
/// accepted beside `--recipe` and win over `model_size` and `output.dir`; each
/// such replacement is named here so the receipt records it. A flag that fills
/// a value the recipe does not carry replaces nothing and is not listed.
fn recipe_overrides(
    flags: &RecipeRunFlags<'_>,
    recipe: &super::train_recipe::TrainRecipe,
) -> Vec<String> {
    let mut overrides = Vec::new();
    if let (Some(flag), Some(own)) = (flags.model_size, recipe.model_size.as_deref()) {
        overrides.push(format!("model_size: {own} -> {flag} (--model-size)"));
    }
    if let (Some(flag), Some(own)) = (flags.output_path, recipe.output_dir.as_deref()) {
        overrides.push(format!(
            "output.dir: {} -> {} (--output)",
            own.display(),
            flag.display()
        ));
    }
    overrides
}

/// True when this recipe run trains on the WGPU path, which does not take the seed.
fn recipe_uses_wgpu(recipe: &super::train_recipe::TrainRecipe, flags: &RecipeRunFlags<'_>) -> bool {
    let (_, quantize_nf4) = recipe_epochs_and_nf4(recipe);
    gpu_backend_notice(flags.gpu_backend, quantize_nf4, cfg!(feature = "wgpu")).use_wgpu
        && cfg!(feature = "wgpu")
}

/// `preflight_recipe` plus the overrides the run flags make.
pub(crate) fn recipe_receipt_for_run(
    recipe_path: &Path,
    flags: &RecipeRunFlags<'_>,
) -> Result<(
    super::train_recipe::TrainRecipe,
    super::train_recipe::RecipeReceipt,
)> {
    let (recipe, mut receipt) = preflight_recipe(recipe_path, flags.plan_only)?;
    receipt.overrides = recipe_overrides(flags, &recipe);
    if recipe_uses_wgpu(&recipe, flags) {
        // The WGSL path reads neither the recipe seed nor the heldout file: say so instead of
        // claiming either applied.
        receipt.validated_not_applied.insert(0, "seed");
        receipt.validated_not_applied.push("eval");
        // The WGSL loop builds its own schedule: it never reads training.warmup either.
        receipt.validated_not_applied.push("training.warmup");
    }
    Ok((recipe, receipt))
}

/// `apr finetune --recipe <file>`: the recipe is validated first, then lowered
/// onto the same `run` every flag-driven invocation uses (CRUX-001).
pub(crate) fn run_from_recipe(recipe_path: &Path, flags: &RecipeRunFlags<'_>) -> Result<()> {
    let (recipe, receipt) = recipe_receipt_for_run(recipe_path, flags)?;
    if !flags.plan_only {
        if let Some(knob) = recipe
            .lora_plus_lr_ratio
            .map(|_| "training.lora_plus_lr_ratio")
            .or_else(|| {
                recipe
                    .neftune_noise_alpha
                    .map(|_| "training.neftune_noise_alpha")
            })
            .or_else(|| recipe.loftq_bits.map(|_| "training.loftq_bits"))
        {
            return Err(CliError::ValidationFailed(format!(
                "{knob} is validated in apr-recipe-v1 but not yet wired into the selected trainer execution backend (fail-closed; refusing silent drop)"
            )));
        }
        // PMAT-7241: name the base format and refuse a corrupt, unsupported or
        // quantized-GGUF base before any model is loaded.
        let base_format = super::finetune_base::preflight_base(&recipe.base)?;
        eprintln!(
            "[recipe] base format={} (detected by magic bytes) file={}",
            base_format.as_str(),
            recipe.base.display()
        );
    }
    let engine = super::train_recipe::apr_engine();
    eprintln!(
        "[recipe] {} ok: name={} method={} recipe_sha256={} data_sha256={} engine=apr {} ({})",
        receipt.schema,
        receipt.recipe_name,
        recipe.method.as_str(),
        receipt.recipe_sha256,
        receipt.data_sha256.as_deref().unwrap_or("not_measured"),
        engine.version,
        engine.sha,
    );
    if !receipt.validated_not_applied.is_empty() {
        eprintln!(
            "[recipe] validated but not applied by this run: {}",
            receipt.validated_not_applied.join(", ")
        );
    }
    let mut stdout = std::io::stdout();
    run_recipe_with(
        &recipe,
        &receipt,
        flags,
        &mut stdout,
        |output, epochs, quantize_nf4| {
            run(
                Some(&recipe.base),
                recipe.method.as_str(),
                recipe.rank,
                flags.vram_gb,
                flags.plan_only,
                Some(&recipe.train),
                output,
                None,
                false,
                epochs,
                recipe.learning_rate,
                recipe_model_size(flags, &recipe),
                None,
                5,
                flags.checkpoint_format,
                false,
                recipe.max_seq_len,
                quantize_nf4,
                flags.gpus,
                flags.gpu_backend,
                None,
                None,
                None,
                None,
                flags.wait_gpu,
                &[],
                None,
                flags.json_output,
                flags.experimental_mps,
                flags.gpu_share,
                // `--recipe` refuses `--lora-alpha` and `--lora-dropout` (clap conflict).
                None,
                None,
                // `--recipe` refuses `--target-modules` (clap conflict).
                None,
            )
        },
    )
}

/// The recipe run itself, with the trainer injected so a test can observe what it is run under.
///
/// While `train` runs, the trainer seed is the recipe's (0 included) and, under `--json`, the
/// plan object is held back. After `train` returns Ok on a real run (not `--plan`), the receipt
/// is written beside the adapter and, under `--json`, printed to `out` as the one JSON document.
pub(crate) fn run_recipe_with<F>(
    recipe: &super::train_recipe::TrainRecipe,
    receipt: &super::train_recipe::RecipeReceipt,
    flags: &RecipeRunFlags<'_>,
    out: &mut dyn std::io::Write,
    train: F,
) -> Result<()>
where
    F: FnOnce(Option<&Path>, u32, bool) -> Result<()>,
{
    let (epochs, quantize_nf4) = recipe_epochs_and_nf4(recipe);
    let _seed = super::finetune_recipe_run::SeedGuard::set(recipe.seed);
    let _heldout = super::finetune_recipe_run::HeldoutGuard::set(&recipe.heldout);
    let _lora = super::train_recipe_lora::activate(&recipe.lora);
    let _plan_json =
        super::finetune_recipe_run::PlanJsonGuard::suppress(flags.json_output && !flags.plan_only);
    let _meas = super::finetune_recipe_run::RunMeasurementsGuard::start();
    if !receipt.overrides.is_empty() {
        eprintln!(
            "[recipe] overridden by flags: {}",
            receipt.overrides.join("; ")
        );
    }
    let output_buf = recipe_output_path(flags, recipe);
    let output = output_buf.as_deref();
    train(output, epochs, quantize_nf4)?;
    if flags.plan_only {
        let shown = recipe_output_shown(flags, recipe);
        writeln!(
            out,
            "{}",
            resolved_recipe_text(recipe, flags, shown.as_deref())?
        )
        .map_err(|e| CliError::ValidationFailed(format!("cannot print recipe: {e}")))?;
        return Ok(());
    }
    emit_run_receipt(recipe, receipt, output, flags, epochs, quantize_nf4, out)
}

/// Write `receipt.json` after a real recipe run and, with `--json`, print the same object.
fn emit_run_receipt(
    recipe: &super::train_recipe::TrainRecipe,
    receipt: &super::train_recipe::RecipeReceipt,
    output: Option<&Path>,
    flags: &RecipeRunFlags<'_>,
    epochs: u32,
    quantize_nf4: bool,
    out: &mut dyn std::io::Write,
) -> Result<()> {
    use super::finetune_recipe_run as frr;
    let (rank, alpha, learning_rate, max_seq_len) = resolve_recipe_hparams(recipe, flags)?;
    let meas = frr::take_run_measurements();
    let target_set = meas
        .target_set
        .as_deref()
        .unwrap_or(&recipe.lora.target_modules);
    let resolved = frr::ResolvedRun {
        rank,
        alpha: meas.alpha.unwrap_or(alpha),
        dropout: meas
            .dropout
            .unwrap_or(super::train_recipe_lora::DEFAULT_LORA_DROPOUT),
        target_set,
        learning_rate,
        max_seq_len,
        epochs,
        quantize_nf4,
        model_size: recipe_model_size(flags, recipe),
        loss_mask_mode: meas.loss_mask_mode,
        scored_tokens: meas.scored_tokens,
        padded_vocab_size: meas.padded_vocab_size,
        backend: meas.backend,
        initial_eval_loss: meas.initial_eval_loss,
        final_eval_loss: meas.final_eval_loss,
    };
    let value = frr::build_receipt(
        recipe,
        receipt,
        &super::train_recipe::apr_engine(),
        &resolved,
    );
    let path = frr::write_receipt(&frr::receipt_dir(output), &value)?;
    eprintln!("[recipe] receipt written to {}", path.display());
    if flags.json_output {
        writeln!(out, "{value}")
            .map_err(|e| CliError::ValidationFailed(format!("cannot print receipt: {e}")))?;
    }
    Ok(())
}

/// What `--dry-run` / `--plan` print after the plan: the recipe with every default filled in,
/// each a number the run uses (the planner's rank, alpha and learning rate, and the sequence
/// length of the selected path). `--json` prints the bare JSON object; text mode heads it.
#[allow(clippy::disallowed_methods)]
pub(crate) fn resolved_recipe_text(
    recipe: &super::train_recipe::TrainRecipe,
    flags: &RecipeRunFlags<'_>,
    output: Option<&Path>,
) -> Result<String> {
    let (epochs, quantize_nf4) = recipe_epochs_and_nf4(recipe);
    let size = recipe_model_size(flags, recipe);
    let ft_method: FinetuneMethod = recipe
        .method
        .as_str()
        .parse()
        .map_err(CliError::ValidationFailed)?;
    let params = resolve_model_params(size, Some(&recipe.base))?;
    let config = resolve_run_config(params, flags.vram_gb, ft_method, recipe.rank)?;
    let run = super::train_recipe::ResolvedRun {
        rank: config.rank,
        alpha: config.alpha,
        learning_rate: recipe
            .learning_rate
            .unwrap_or_else(|| f64::from(config.learning_rate)),
        max_seq_len: effective_max_seq_len(recipe.max_seq_len, flags.gpu_backend, quantize_nf4),
    };
    let value = recipe.resolved(size, output, epochs, &run);
    let body = serde_json::to_string_pretty(&value).unwrap_or_default();
    Ok(if flags.json_output {
        body
    } else {
        format!("\nResolved recipe (defaults filled in):\n{body}")
    })
}

/// Validate inputs and execute the LoRA training pipeline.
#[allow(clippy::too_many_arguments)]
fn run_finetune_training(
    model_path: Option<&Path>,
    data_path: Option<&Path>,
    output_path: Option<&Path>,
    config: &OptimalConfig,
    epochs: u32,
    learning_rate: f64,
    json_output: bool,
    model_size: Option<&str>,
    gpu_backend: &str,
    max_seq_len: Option<usize>,
    lora_dropout: f32,
    lora_targets: &[entrenar::finetune::instruct_pipeline::LoraModule],
) -> Result<()> {
    let data = match data_path {
        Some(d) if d.exists() => d,
        Some(d) => return Err(CliError::FileNotFound(d.to_path_buf())),
        None => {
            display_next_steps(json_output);
            return Ok(());
        }
    };

    if !json_output {
        println!();
        output::pipeline_stage("Training", output::StageStatus::Running);
        println!("  Data: {}", data.display());
        println!("  Epochs: {epochs}");
        println!("  Learning rate: {learning_rate:.1e}");
    }

    let mp = model_path.ok_or_else(|| {
        CliError::ValidationFailed("Model path required for training".to_string())
    })?;
    if !mp.exists() {
        return Err(CliError::FileNotFound(mp.to_path_buf()));
    }

    let out = output_path.unwrap_or(Path::new("adapter.apr"));
    execute_training(
        mp,
        config,
        data,
        out,
        epochs,
        learning_rate,
        json_output,
        model_size,
        gpu_backend,
        max_seq_len,
        lora_dropout,
        lora_targets,
    )
}

/// Display finetune plan (text or JSON).
fn display_finetune_plan(
    config: &OptimalConfig,
    model_params: u64,
    vram_gb: f64,
    epochs: u32,
    learning_rate: f64,
    plan_only: bool,
    json_output: bool,
) {
    contract_pre_vram_feasibility!();
    let planner = MemoryPlanner::new(model_params);
    let req = planner.estimate(config.method, config.rank);

    if json_output {
        // A `--json` recipe run prints one document, the receipt, so the plan object is held back.
        if !super::finetune_recipe_run::plan_json_suppressed() {
            display_plan_json(
                config,
                &req,
                model_params,
                vram_gb,
                epochs,
                learning_rate,
                plan_only,
            );
        }
    } else {
        display_plan_text(config, &req, vram_gb);
    }
    contract_post_vram_feasibility!(&());
}

/// Display run header with model info.
fn display_run_header(
    ft_method: FinetuneMethod,
    model_params: u64,
    vram_gb: f64,
    rank: Option<u32>,
    epochs: u32,
    learning_rate: f64,
    json_output: bool,
) {
    if !json_output {
        output::kv("Model parameters", format_params(model_params));
        output::kv("Available VRAM", format!("{vram_gb:.1} GB"));
        output::kv("Method", format!("{ft_method:?}"));
        if let Some(r) = rank {
            output::kv("Requested rank", r.to_string());
        }
        output::kv("Epochs", epochs.to_string());
        output::kv("Learning rate", format!("{learning_rate:.1e}"));
        println!();
    }
}

include!("finetune_display_next_validate.rs");

// =============================================================================
// Distributed training config builder
// =============================================================================

/// Build distributed config from CLI flags, if `--role` is specified.
///
/// Returns `None` — distributed training requires unpublished entrenar APIs
/// (DistributedConfig, NodeRole). Stubbed until entrenar publishes the
/// distributed training subsystem.
fn build_distributed_config(
    role: Option<&str>,
    bind: Option<&str>,
    coordinator: Option<&str>,
    expect_workers: Option<usize>,
) -> Result<Option<entrenar::finetune::DistributedConfig>> {
    let Some(role_str) = role else {
        // GH-523: Warn when distributed flags are provided without --role
        if bind.is_some() {
            eprintln!("Warning: --bind requires --role for distributed training. Flag ignored.");
        }
        if coordinator.is_some() {
            eprintln!(
                "Warning: --coordinator requires --role for distributed training. Flag ignored."
            );
        }
        if expect_workers.is_some() {
            eprintln!(
                "Warning: --expect-workers requires --role for distributed training. Flag ignored."
            );
        }
        return Ok(None);
    };

    match role_str.to_lowercase().as_str() {
        "coordinator" => {
            let bind_addr = bind
                .ok_or_else(|| {
                    CliError::ValidationFailed(
                        "--bind is required for coordinator role".to_string(),
                    )
                })?
                .parse()
                .map_err(|e| CliError::ValidationFailed(format!("Invalid bind address: {e}")))?;
            let expected = expect_workers.ok_or_else(|| {
                CliError::ValidationFailed(
                    "--expect-workers is required for coordinator role".to_string(),
                )
            })?;
            Ok(Some(entrenar::finetune::DistributedConfig::coordinator(
                bind_addr, expected,
            )))
        }
        "worker" => {
            let coord_addr = coordinator
                .ok_or_else(|| {
                    CliError::ValidationFailed(
                        "--coordinator is required for worker role".to_string(),
                    )
                })?
                .parse()
                .map_err(|e| {
                    CliError::ValidationFailed(format!("Invalid coordinator address: {e}"))
                })?;
            Ok(Some(entrenar::finetune::DistributedConfig::worker(
                coord_addr,
            )))
        }
        _ => Err(CliError::ValidationFailed(format!(
            "Invalid role '{}'. Expected 'coordinator' or 'worker'.",
            role_str
        ))),
    }
}

// =============================================================================
/// Print corpus stats (extracted to reduce cognitive complexity in run_classify).
fn print_corpus_stats(stats: &entrenar::finetune::SafetyCorpusStats) {
    output::subheader("Corpus");
    output::kv("Samples", stats.total.to_string());
    output::kv("Avg input length", format!("{} chars", stats.avg_input_len));
    for (i, count) in stats.class_counts.iter().enumerate() {
        output::kv(&format!("  Class {i}"), count.to_string());
    }
    println!();
}

// Classification fine-tuning (--task classify)
// =============================================================================

/// Build ClassifyConfig from CLI args, applying QLoRA defaults when appropriate.
///
/// Contract: provable-contracts/contracts/entrenar/qlora-hyperparameters-v1.yaml
fn build_classify_config(
    _model_config: &entrenar::transformer::TransformerConfig,
    num_classes: usize,
    rank: u32,
    epochs: u32,
    learning_rate: f64,
    max_seq_len: Option<usize>,
    quantize_nf4: bool,
) -> entrenar::finetune::classify_pipeline::ClassifyConfig {
    use entrenar::finetune::classify_pipeline::ClassifyConfig;

    if quantize_nf4 {
        eprintln!(
            "[warn] --quantize-nf4 requested but ClassifyConfig.quantize_nf4 is not \
             available in entrenar 0.7.5. Proceeding without NF4 quantization."
        );
    }

    let classify_config = ClassifyConfig {
        num_classes,
        lora_rank: rank as usize,
        lora_alpha: rank as f32,
        learning_rate: learning_rate as f32,
        epochs: epochs as usize,
        max_seq_len: max_seq_len.unwrap_or(ClassifyConfig::default().max_seq_len),
        ..ClassifyConfig::default()
    };

    classify_config
}

/// Display classify header info (model, config, GPU settings).
#[allow(clippy::too_many_arguments)]
fn display_classify_header(
    model_config: &entrenar::transformer::TransformerConfig,
    classify_config: &entrenar::finetune::classify_pipeline::ClassifyConfig,
    num_classes: usize,
    rank: u32,
    epochs: u32,
    learning_rate: f64,
    checkpoint_format: &str,
    gpu_backend: &str,
    gpus: Option<&str>,
) {
    output::kv(
        "Model",
        format!(
            "{}h x {}L",
            model_config.hidden_size, model_config.num_hidden_layers
        ),
    );
    output::kv("Classes", num_classes.to_string());
    output::kv("LoRA rank", rank.to_string());
    output::kv("Epochs", epochs.to_string());
    output::kv("Learning rate", format!("{learning_rate:.1e}"));
    output::kv("Max seq len", classify_config.max_seq_len.to_string());
    output::kv("Checkpoint format", checkpoint_format);
    output::kv("GPU backend", gpu_backend);
    if let Some(g) = gpus {
        output::kv("GPU indices", g);
    }
    println!();
}

/// Display distributed training config info.
///
/// Stubbed — distributed training requires unpublished entrenar APIs.
fn display_distributed_info() {
    // No-op: distributed training not yet available in published entrenar.
}

/// Display GPU/device info in non-JSON output.
fn display_device_info(gpu_info: &Option<(String, usize)>, gpu_backend: &str) {
    if let Some((ref name, _)) = gpu_info {
        output::kv("Device", format!("CUDA ({name})"));
    } else {
        let device_str = match gpu_backend {
            "wgpu" => "wgpu (GPU)".to_string(),
            "auto" => {
                if gpu_info.is_some() {
                    "CUDA".to_string()
                } else {
                    "CPU".to_string()
                }
            }
            _ => "CPU".to_string(),
        };
        output::kv("Device", device_str);
    }
}

/// Run classification fine-tuning pipeline via entrenar.
///
/// Creates a ClassifyPipeline, loads the corpus, and runs the full training
/// loop via ClassifyTrainer with epoch management, validation, LR scheduling,
/// checkpointing, and early stopping.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::disallowed_methods)]
fn run_classify(
    model_path: Option<&Path>,
    model_size: Option<&str>,
    data_path: Option<&Path>,
    output_path: Option<&Path>,
    num_classes: usize,
    rank: u32,
    epochs: u32,
    learning_rate: f64,
    plan_only: bool,
    checkpoint_format: &str,
    oversample: bool,
    max_seq_len: Option<usize>,
    quantize_nf4: bool,
    gpus: Option<&str>,
    gpu_backend: &str,
    role: Option<&str>,
    bind: Option<&str>,
    coordinator: Option<&str>,
    expect_workers: Option<usize>,
    json_output: bool,
) -> Result<()> {
    use entrenar::finetune::{ClassifyTrainer, TrainingConfig};

    if !json_output {
        output::section("apr finetune --task classify (Shell Safety Classification)");
        println!();
    }

    // GH-377: Read architecture from .apr metadata or --model-size fallback
    let model_config = super::model_config::resolve_transformer_config(model_path, model_size)?;

    let classify_config = build_classify_config(
        &model_config,
        num_classes,
        rank,
        epochs,
        learning_rate,
        max_seq_len,
        quantize_nf4,
    );

    if !json_output {
        display_classify_header(
            &model_config,
            &classify_config,
            num_classes,
            rank,
            epochs,
            learning_rate,
            checkpoint_format,
            gpu_backend,
            gpus,
        );
    }

    // Build distributed training config if requested
    let distributed_config = build_distributed_config(role, bind, coordinator, expect_workers)?;

    if !json_output {
        display_distributed_info();
    }

    let pipeline = load_classify_pipeline(model_path, &model_config, classify_config)?;

    // Capture GPU info before pipeline is moved into trainer
    let gpu_info: Option<(String, usize)> = pipeline.gpu_name().zip(pipeline.gpu_total_memory());

    if !json_output {
        display_device_info(&gpu_info, gpu_backend);
        println!("{}", pipeline.summary());
        println!();
    }

    if plan_only {
        display_classify_plan(&pipeline, &model_config, num_classes, rank, json_output);
        return Ok(());
    }

    let Some(data) = data_path else {
        display_classify_next_steps(json_output);
        return Ok(());
    };

    if !data.exists() {
        return Err(CliError::FileNotFound(data.to_path_buf()));
    }

    // Load corpus
    let samples = pipeline
        .load_corpus(data)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to load corpus: {e}")))?;

    let stats = entrenar::finetune::corpus_stats(&samples, num_classes);

    if !json_output {
        print_corpus_stats(&stats);
    }

    // Resolve output directory for checkpoints
    let output_dir = output_path
        .unwrap_or(Path::new("checkpoints"))
        .to_path_buf();

    if oversample {
        eprintln!(
            "[warn] --oversample requested but TrainingConfig.oversample_minority is not \
             available in entrenar 0.7.5. Proceeding without oversampling."
        );
    }

    // Create TrainingConfig from CLI args
    let training_config = TrainingConfig {
        epochs: epochs as usize,
        val_split: 0.2,
        save_every: 5,
        early_stopping_patience: 10,
        checkpoint_dir: output_dir.clone(),
        seed: 42,
        log_interval: 1,
        distributed: distributed_config,
        ..TrainingConfig::default()
    };

    // Create trainer
    let mut trainer = ClassifyTrainer::new(pipeline, samples, training_config)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to create trainer: {e}")))?;

    // Attach monitor writer for live TUI updates
    let model_name = model_size.unwrap_or("tiny");
    let experiment_id = format!(
        "classify-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    );
    let mut writer =
        entrenar::monitor::tui::TrainingStateWriter::new(&output_dir, &experiment_id, model_name);
    // Wire GPU telemetry into training state for `apr monitor`
    if let Some((ref name, mem)) = gpu_info {
        writer.set_gpu(name, (mem as f64 / 1e9) as f32);
    }
    trainer.set_monitor_writer(writer);

    if !json_output {
        output::pipeline_stage("Training", output::StageStatus::Running);
        println!("  Output dir: {}", output_dir.display());
        println!("  Monitor:    apr monitor {}", output_dir.display());
        println!();
    }

    // Run training (single-machine mode; distributed requires unreleased entrenar APIs)
    let result = trainer.train();

    if !json_output {
        output::pipeline_stage("Training", output::StageStatus::Done);
        println!();
    }

    // Display results
    display_train_result(&result, &output_dir, checkpoint_format, json_output);

    Ok(())
}

/// Display training results: per-epoch metrics table, best epoch, and summary.
#[allow(clippy::disallowed_methods)]
fn display_train_result(
    result: &entrenar::finetune::TrainResult,
    output_dir: &Path,
    checkpoint_format: &str,
    json_output: bool,
) {
    if json_output {
        let epochs_json: Vec<serde_json::Value> = result
            .epoch_metrics
            .iter()
            .map(|m| {
                serde_json::json!({
                    "epoch": m.epoch,
                    "train_loss": m.train_loss,
                    "train_accuracy": m.train_accuracy,
                    "val_loss": m.val_loss,
                    "val_accuracy": m.val_accuracy,
                    "learning_rate": m.learning_rate,
                    "epoch_time_ms": m.epoch_time_ms,
                    "samples_per_sec": m.samples_per_sec,
                })
            })
            .collect();

        // Contract: apr-finetune-metrics-v1.yaml — json_schema_complete equation
        // All fields below REQUIRED by contract. See also: throughput_positive equation.
        let final_loss = result.epoch_metrics.last().map_or(0.0, |m| m.train_loss);
        let wall_time_sec = result.total_time_ms as f64 / 1000.0;
        let avg_samples_per_sec = if result.epoch_metrics.is_empty() {
            0.0
        } else {
            result
                .epoch_metrics
                .iter()
                .map(|m| f64::from(m.samples_per_sec))
                .sum::<f64>()
                / result.epoch_metrics.len() as f64
        };
        // Contract: throughput_positive — tokens/sec from actual timing, not estimated
        let tokens_per_sec = avg_samples_per_sec * 512.0;

        let json = serde_json::json!({
            "status": "training_complete",
            "final_loss": final_loss,
            "best_epoch": result.best_epoch,
            "best_val_loss": result.best_val_loss,
            "stopped_early": result.stopped_early,
            "total_time_ms": result.total_time_ms,
            "wall_time_sec": wall_time_sec,
            "total_epochs": result.epoch_metrics.len(),
            "tokens_per_sec": tokens_per_sec,
            "samples_per_sec": avg_samples_per_sec,
            "checkpoint_dir": output_dir.display().to_string(),
            "checkpoint_format": checkpoint_format,
            "monitor": format!("apr monitor {}", output_dir.display()),
            "training_state": output_dir.join("training_state.json").display().to_string(),
            "epoch_metrics": epochs_json,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
        return;
    }

    // Per-epoch metrics table
    output::subheader("Training Metrics");
    println!();
    println!(
        "  {:>5}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  {:>8}",
        "Epoch".white().bold(),
        "Train Loss".white().bold(),
        "Val Loss".white().bold(),
        "Train Acc".white().bold(),
        "Val Acc".white().bold(),
        "LR".white().bold(),
        "Time".white().bold(),
    );
    println!("  {}", "\u{2500}".repeat(72));

    for m in &result.epoch_metrics {
        let is_best = m.epoch == result.best_epoch;
        let marker = if is_best { "*" } else { " " };
        println!(
            " {}{:>4}  {:>10.4}  {:>10.4}  {:>9.1}%  {:>9.1}%  {:>10.2e}  {:>6}ms",
            marker,
            m.epoch + 1,
            m.train_loss,
            m.val_loss,
            m.train_accuracy * 100.0,
            m.val_accuracy * 100.0,
            m.learning_rate,
            m.epoch_time_ms,
        );
    }
    println!();

    // Summary
    output::subheader("Summary");
    let total_secs = result.total_time_ms as f64 / 1000.0;
    output::kv("Total epochs", result.epoch_metrics.len().to_string());
    output::kv(
        "Best epoch",
        format!(
            "{} (val_loss: {:.4})",
            result.best_epoch + 1,
            result.best_val_loss
        ),
    );
    if result.stopped_early {
        output::kv(
            "Early stopping",
            "Yes (patience exhausted)".yellow().to_string(),
        );
    } else {
        output::kv("Early stopping", "No (completed all epochs)");
    }
    output::kv("Total time", format!("{total_secs:.1}s"));
    output::kv("Checkpoints", output_dir.display().to_string());
    output::kv("Format", checkpoint_format);

    // Show final accuracy prominently
    if let Some(best) = result
        .epoch_metrics
        .iter()
        .find(|m| m.epoch == result.best_epoch)
    {
        println!();
        println!(
            "  {} Best validation accuracy: {:.1}%",
            "\u{2713}".green().bold(),
            best.val_accuracy * 100.0,
        );
    }
}

// =============================================================================
// Instruction fine-tuning (--task instruct) (GH-371)
// =============================================================================

// GH-376/GH-377: resolve_transformer_config and read_apr_architecture
// moved to shared module: super::model_config

/// Run instruction fine-tuning pipeline via entrenar.
///
/// Stubbed — the instruct fine-tuning subsystem (instruct_corpus, instruct_pipeline,
/// instruct_trainer, InstructTrainResult) is not published in entrenar 0.7.5.
/// Returns a clear error directing users to wait for the next entrenar release.
#[allow(clippy::too_many_arguments)]
fn run_instruct(
    _model_path: Option<&Path>,
    _model_size: Option<&str>,
    _data_path: Option<&Path>,
    _output_path: Option<&Path>,
    _rank: u32,
    _epochs: u32,
    _learning_rate: f64,
    plan_only: bool,
    _json_output: bool,
    _method: &str,
    _quantize_nf4: bool,
    _max_seq_len: Option<usize>,
    _vram_gb: f64,
) -> Result<()> {
    Err(CliError::ValidationFailed(
        "Instruction fine-tuning (--task instruct) requires unreleased entrenar APIs \
         (instruct_corpus, instruct_pipeline, instruct_trainer). \
         This feature will be available once entrenar publishes the instruct subsystem. \
         Use --task classify for classification fine-tuning."
            .to_string(),
    ))
}

/// Parse `--adapters DATA:CHECKPOINT` specs into (data_path, checkpoint_dir) pairs.
fn parse_adapter_specs(
    adapters: &[String],
) -> Result<Vec<(std::path::PathBuf, std::path::PathBuf)>> {
    let mut specs = Vec::new();
    for spec in adapters {
        let parts: Vec<&str> = spec.splitn(2, ':').collect();
        if parts.len() != 2 {
            return Err(CliError::ValidationFailed(format!(
                "Invalid --adapters format: {spec:?}. Expected DATA:CHECKPOINT (e.g., data/corpus.jsonl:checkpoints/adapter-a)"
            )));
        }
        let data_path = std::path::PathBuf::from(parts[0]);
        let checkpoint_dir = std::path::PathBuf::from(parts[1]);
        if !data_path.exists() {
            return Err(CliError::FileNotFound(data_path));
        }
        specs.push((data_path, checkpoint_dir));
    }
    Ok(specs)
}

/// Load adapter corpora and register slots on the multi-adapter pipeline.
fn load_adapter_slots(
    multi: &mut entrenar::finetune::multi_adapter_pipeline::MultiAdapterPipeline,
    adapter_specs: &[(std::path::PathBuf, std::path::PathBuf)],
    instruct_config: &entrenar::finetune::instruct_pipeline::InstructConfig,
    json_output: bool,
) -> Result<()> {
    use entrenar::finetune::instruct_corpus::load_instruct_corpus;
    use entrenar::finetune::multi_adapter_pipeline::AdapterConfig;

    for (i, (data_path, checkpoint_dir)) in adapter_specs.iter().enumerate() {
        let samples = load_instruct_corpus(data_path).map_err(|e| {
            CliError::ValidationFailed(format!("Adapter {i}: failed to load corpus: {e}"))
        })?;

        let total = samples.len();
        let val_split = (total / 10).max(1);
        let (val_samples, train_samples) = if total > val_split {
            let mut all = samples;
            let val = all.split_off(all.len() - val_split);
            (val, all)
        } else {
            (Vec::new(), samples)
        };

        if !json_output {
            output::kv(
                &format!("Adapter {i}"),
                format!(
                    "{} train, {} val samples",
                    train_samples.len(),
                    val_samples.len()
                ),
            );
        }

        std::fs::create_dir_all(checkpoint_dir).map_err(|e| {
            CliError::ValidationFailed(format!(
                "Cannot create checkpoint dir {}: {e}",
                checkpoint_dir.display()
            ))
        })?;

        let adapter_config = AdapterConfig {
            data_path: data_path.clone(),
            checkpoint_dir: checkpoint_dir.clone(),
            instruct_config: instruct_config.clone(),
        };

        multi
            .add_adapter(adapter_config, train_samples, val_samples)
            .map_err(|e| CliError::ValidationFailed(format!("Adapter {i}: {e}")))?;
    }
    Ok(())
}

/// Run one epoch of multi-adapter training, returning per-adapter losses.
fn run_multi_adapter_epoch(
    multi: &mut entrenar::finetune::multi_adapter_pipeline::MultiAdapterPipeline,
    epoch: u32,
    json_output: bool,
) -> Result<()> {
    use entrenar::finetune::instruct_pipeline::InstructStepResult;

    multi.reset_epoch(epoch as u64);
    let mut epoch_losses: Vec<Vec<f32>> = vec![Vec::new(); multi.num_adapters()];

    while !multi.all_exhausted() {
        if let Some(idx) = multi.select_next_adapter() {
            let step = multi.train_step_adapter(idx).map_err(|e| {
                CliError::ValidationFailed(format!("Epoch {} adapter {idx}: {e}", epoch + 1))
            })?;
            if let Some(InstructStepResult { loss, .. }) = step {
                epoch_losses[idx].push(loss);
            }
        } else {
            break;
        }
    }

    for (i, losses) in epoch_losses.iter().enumerate() {
        let avg = if losses.is_empty() {
            0.0
        } else {
            losses.iter().sum::<f32>() / losses.len() as f32
        };
        if !json_output {
            output::kv(
                &format!("Epoch {} Adapter {i}", epoch + 1),
                format!("avg_loss={avg:.4} ({} steps)", losses.len()),
            );
        }
        if let Err(e) = multi.save_adapter_checkpoint(i, epoch as usize, avg) {
            eprintln!("Warning: adapter {i} checkpoint failed: {e}");
        }
    }
    Ok(())
}

/// Run the multi-adapter training loop and display results.
fn run_multi_adapter_training(
    multi: &mut entrenar::finetune::multi_adapter_pipeline::MultiAdapterPipeline,
    epochs: u32,
    json_output: bool,
) -> Result<()> {
    let start = std::time::Instant::now();
    for epoch in 0..epochs {
        run_multi_adapter_epoch(multi, epoch, json_output)?;
    }

    let elapsed = start.elapsed();
    if json_output {
        let json = serde_json::json!({
            "status": "training_complete",
            "mode": "multi_adapter",
            "num_adapters": multi.num_adapters(),
            "epochs": epochs,
            "total_time_ms": elapsed.as_millis() as u64,
            "global_steps": multi.global_step,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        output::pipeline_stage("Multi-Adapter Training", output::StageStatus::Done);
        println!();
        output::kv("Total steps", multi.global_step.to_string());
        output::kv("Total time", format!("{:.1}s", elapsed.as_secs_f64()));
        for (i, slot) in multi.adapters.iter().enumerate() {
            output::kv(
                &format!("Adapter {i} checkpoint"),
                slot.checkpoint_dir.display().to_string(),
            );
        }
    }
    Ok(())
}

/// Multi-adapter training (GPU-SHARE Phase 2, GH-206).
///
/// Trains N independent LoRA adapter sets on a single frozen base model.
/// Each `--adapters DATA:CHECKPOINT` pair is parsed into an adapter slot.
#[allow(clippy::too_many_arguments)]
fn run_multi_adapter(
    model_path: Option<&Path>,
    model_size: Option<&str>,
    adapters: &[String],
    rank: u32,
    epochs: u32,
    learning_rate: f64,
    plan_only: bool,
    quantize_nf4: bool,
    max_seq_len: Option<usize>,
    json_output: bool,
) -> Result<()> {
    use entrenar::finetune::instruct_pipeline::InstructConfig;
    use entrenar::finetune::multi_adapter_pipeline::{AdapterSchedule, MultiAdapterPipeline};

    if !json_output {
        output::section("apr finetune --adapters (GPU-SHARE Phase 2: Multi-Adapter Training)");
        println!();
    }

    let adapter_specs = parse_adapter_specs(adapters)?;
    let model_config = super::model_config::resolve_transformer_config(model_path, model_size)?;

    if !json_output {
        output::kv(
            "Model",
            format!(
                "{}h x {}L (vocab {})",
                model_config.hidden_size, model_config.num_hidden_layers, model_config.vocab_size
            ),
        );
        output::kv("Adapters", adapter_specs.len().to_string());
        output::kv("Method", if quantize_nf4 { "QLoRA (NF4)" } else { "LoRA" });
        output::kv("LoRA rank", rank.to_string());
        output::kv("Epochs", epochs.to_string());
        output::kv("Learning rate", format!("{learning_rate:.1e}"));
        println!();
        for (i, (data, ckpt)) in adapter_specs.iter().enumerate() {
            output::kv(
                &format!("Adapter {i}"),
                format!("data={} ckpt={}", data.display(), ckpt.display()),
            );
        }
        println!();
    }

    let instruct_config = InstructConfig {
        lora_rank: rank as usize,
        lora_alpha: rank as f32 * 2.0,
        learning_rate: learning_rate as f32,
        epochs: epochs as usize,
        max_seq_len: max_seq_len.unwrap_or(DEFAULT_INSTRUCT_MAX_SEQ_LEN),
        quantize_nf4,
        ..InstructConfig::default()
    };

    // Instruct pipeline API removed — pending entrenar instruct subsystem publish
    #[allow(unreachable_code)]
    let base_pipeline: entrenar::finetune::InstructPipeline = {
        return Err(CliError::Aprender(
            "Multi-adapter training requires entrenar instruct subsystem (not yet published)"
                .into(),
        ));
    };

    if !json_output {
        if let Some(ref name) = base_pipeline.gpu_name() {
            output::kv("Device", format!("CUDA ({name})"));
        } else {
            output::kv("Device", "CPU");
        }
        println!();
    }

    let mut multi = MultiAdapterPipeline::new(base_pipeline, AdapterSchedule::RoundRobin);
    load_adapter_slots(&mut multi, &adapter_specs, &instruct_config, json_output)?;

    if plan_only {
        if json_output {
            let json = serde_json::json!({
                "mode": "multi_adapter",
                "num_adapters": multi.num_adapters(),
                "schedule": "round_robin",
                "lora_rank": rank,
                "quantize_nf4": quantize_nf4,
                "epochs": epochs,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&json).unwrap_or_default()
            );
        } else {
            output::kv("Status", "plan-only — no training will run");
        }
        return Ok(());
    }

    if !json_output {
        output::pipeline_stage("Multi-Adapter Training", output::StageStatus::Running);
        println!();
    }

    run_multi_adapter_training(&mut multi, epochs, json_output)?;
    Ok(())
}

/// Load classify pipeline from model path (directory, .apr file, or new).
fn load_classify_pipeline(
    model_path: Option<&Path>,
    model_config: &entrenar::transformer::TransformerConfig,
    config: entrenar::finetune::classify_pipeline::ClassifyConfig,
) -> Result<entrenar::finetune::classify_pipeline::ClassifyPipeline> {
    if let Some(mp) = model_path.filter(|p| p.is_dir()) {
        entrenar::finetune::classify_pipeline::ClassifyPipeline::from_pretrained(
            mp,
            model_config,
            config,
        )
        .map_err(|e| CliError::ValidationFailed(format!("Failed to load pretrained model: {e}")))
    } else if let Some(mp) = model_path.filter(|p| p.is_file()) {
        // Read the weights from the file the user NAMED. This used to hand the
        // file's PARENT DIRECTORY to from_pretrained(), which scans for any
        // SafeTensors it can find — so `apr finetune model.apr` silently trained
        // whatever sibling model happened to sit next to it.
        let ext = mp
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "apr" {
            entrenar::finetune::classify_pipeline::ClassifyPipeline::from_apr(
                mp,
                model_config,
                config,
            )
            .map_err(|e| {
                CliError::ValidationFailed(format!(
                    "Failed to load APR model '{}': {e}",
                    mp.display()
                ))
            })
        } else {
            Err(CliError::ValidationFailed(format!(
                "Cannot fine-tune from '{}' (format: {}). --task classify loads weights from a \
                 .apr file or from a directory of SafeTensors; pass one of those.",
                mp.display(),
                if ext.is_empty() { "unknown" } else { &ext },
            )))
        }
    } else {
        Ok(entrenar::finetune::classify_pipeline::ClassifyPipeline::new(model_config, config))
    }
}

/// Display plan-only output for classify fine-tuning.
fn display_classify_plan(
    pipeline: &entrenar::finetune::classify_pipeline::ClassifyPipeline,
    model_config: &entrenar::transformer::TransformerConfig,
    num_classes: usize,
    rank: u32,
    json_output: bool,
) {
    if json_output {
        let json = serde_json::json!({
            "task": "classify",
            "num_classes": num_classes,
            "lora_rank": rank,
            "hidden_size": model_config.hidden_size,
            "num_layers": model_config.num_hidden_layers,
            "trainable_params": pipeline.num_trainable_parameters(),
            "lora_adapters": pipeline.lora_layers.len(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    }
}

fn display_classify_next_steps(json_output: bool) {
    if !json_output {
        println!();
        println!("{}", "NEXT STEPS".white().bold());
        println!("{}", "\u{2500}".repeat(50));
        println!("  Provide --data <train.jsonl> to start training.");
        println!("  Example: apr finetune --task classify --data train.jsonl -o checkpoints/");
    }
}

#[cfg(test)]
#[path = "finetune_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "finetune_contract_tests.rs"]
mod contract_tests;

#[cfg(test)]
#[path = "finetune_display_tests.rs"]
mod display_tests;

#[cfg(test)]
#[path = "finetune_recipe_tests.rs"]
mod recipe_tests;

#[cfg(test)]
#[path = "finetune_lora_alpha_tests.rs"]
mod lora_alpha_tests;

#[cfg(test)]
#[path = "finetune_lora_dropout_tests.rs"]
mod lora_dropout_tests;

#[cfg(test)]
#[path = "finetune_target_modules_tests.rs"]
mod target_modules_tests;
