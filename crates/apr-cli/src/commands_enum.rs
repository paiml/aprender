
// R-0b (#3002): the backend-resolution module. Declared here (an included
// file whose own analysis is clean) rather than in lib.rs, whose include! tree
// pulls pre-existing over-threshold functions the complexity hook would charge.
#[path = "registry.rs"]
pub mod registry;

/// Compute backends `--backend` accepts on `apr run` / `apr chat`.
///
/// The flag used to be a free-form `String`: `--backend banana` printed
/// `Backend override: banana` and then quietly ran the default backend. That is
/// the exact failure the `--backend cuda` guard in `dispatch.rs` exists to
/// prevent — a run whose throughput number was taken through a backend the
/// caller did not ask for — so a typo must be rejected by the parser, not
/// echoed back.
pub const BACKEND_VALUES: [&str; 3] = ["cuda", "cpu", "wgpu"];

/// The ONE `--backend` declaration, flattened into every command that offers the
/// inference backend override (`apr run`, `apr chat`, `apr serve run`).
///
/// #2583: the `value_parser` above was applied by hand at each site, so
/// `apr serve run` — added later — declared a bare
/// `#[arg(long, value_name = "BACKEND")]` and accepted ANY string:
/// `apr serve run --backend nonsense` parsed, `ServerConfig.backend` carried
/// `"nonsense"`, and the server came up on whatever backend it would have picked
/// anyway. Copying the `value_parser` to that third site would have left the same
/// hand-copy hazard for the fourth (cf. #2585, where two `apr` bin targets were
/// duplicated by hand and had already diverged), so the declaration itself is
/// shared: a new consumer writes `#[command(flatten)] backend: BackendArg` and
/// cannot express the unvalidated form.
#[derive(clap::Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct BackendArg {
    /// Compute backend override (cuda, cpu, wgpu)
    #[arg(long, value_name = "BACKEND", value_parser = BACKEND_VALUES)]
    pub backend: Option<String>,
}

/// Tasks `apr eval --task` accepts (ONT-4g G1.4, #4476). Omitting `--task`
/// runs perplexity on `--dataset`.
///
/// The flag was a free-form `String` whose help named only `classify`, while the
/// dispatcher matched ten task names and sent ANY other string — a typo, or
/// `classify` in a build without `training` — to perplexity under a `_` arm: the
/// user asked for one evaluation and silently got another (the #2583 class). The
/// list is the `Some("…")` arms of the `ExtendedCommands::Eval` dispatch in
/// `dispatch_analysis.rs`, pinned both ways by
/// `test_eval_task_values_match_dispatch_arms_4476`.
pub const EVAL_TASK_VALUES: [&str; 10] = [
    "classify",
    "code",
    "humaneval",
    "mbpp",
    "contamination",
    "compare",
    "verify",
    "correlation",
    "human",
    "plan",
];

/// Thinking modes `--thinking` accepts (#3723).
pub const THINKING_VALUES: [&str; 2] = ["on", "off"];

/// The ONE `--thinking` declaration, flattened into `apr run` and `apr chat` (#3723), and
/// shared by name and values with `apr code` (#3978). One declaration for the same reason
/// as [`BackendArg`]: a hand-copied flag drifts.
///
/// ABSENT renders what production always has (a Qwen3/Qwen3.5 model answers with thinking
/// OFF). `on` removes the empty `<think>` prefill so the model reasons, and is REFUSED by name
/// on a model whose template has no thinking mode, never silently run as OFF.
#[derive(clap::Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct ThinkingArg {
    /// Thinking mode for a thinking-capable model: on or off. Absent: off, also where the model's
    /// own template would turn it on. `on` on a model with no thinking template is refused (#3723)
    #[arg(long, value_name = "MODE", value_parser = THINKING_VALUES)]
    pub thinking: Option<String>,
}

impl ThinkingArg {
    /// `Some(true)` for on, `Some(false)` for off, `None` when the flag is absent.
    #[must_use]
    pub fn mode(&self) -> Option<bool> {
        self.thinking.as_deref().map(|m| m == "on")
    }
}

/// Backends `apr finetune --gpu-backend` accepts.
///
/// #2583 follow-up: this site is the SAME silent-wrong-backend defect as
/// `apr serve run --backend`, one command over. It was declared
/// `#[arg(long, default_value = "auto")] gpu_backend: String` with no
/// `value_parser`, and `gpu_backend_notice()` (commands/finetune.rs:265)
/// dispatches on it with a catch-all `_ =>` arm that means "auto". So
/// `--gpu-backend cudaa` parsed, printed `auto → …`, and trained on whatever
/// backend auto-selection picked — the typo was indistinguishable from not
/// passing the flag at all.
///
/// It is deliberately NOT `BackendArg`: the domains genuinely differ. `auto` is
/// a valid selection here and is absent from `BACKEND_VALUES`; `cpu` is not a
/// selectable training backend and is present there. Sharing the *declaration*
/// across two different value sets would have to widen both, re-admitting
/// `--backend auto` on `apr run` (unvalidated again, by a different route) and
/// `--gpu-backend cpu` on `apr finetune` (silently the `_ =>` auto arm again).
/// What is shared instead is the *invariant*, enforced by
/// `test_every_backend_arg_advertises_its_values_2583` over the built clap tree.
pub const FINETUNE_GPU_BACKEND_VALUES: [&str; 3] = ["auto", "cuda", "wgpu"];

/// Provider backends `apr distill --backend` accepts.
///
/// Unlike the two above this one was NOT silently accepted: `distill::run()`
/// (commands/distill.rs:464-503) matches on it before any I/O and returns
/// `ValidationFailed` naming both valid values, covered by
/// `distill_run_unknown_backend_errors`. Wiring the same list into clap is
/// defence in depth and makes `--help` advertise the set, but it closes a
/// help-text gap, not a silent-wrong-backend defect. The runtime check stays.
pub const DISTILL_BACKEND_VALUES: [&str; 2] = ["fixture", "cuda"];

/// Trace detail levels `--trace-level` accepts.
///
/// Each value is dispatched on by string equality in `run_entry.rs`; an
/// unrecognised value silently selected "no extra trace output at all" while
/// printing `Trace level: <typo>` as though it had taken effect.
pub const TRACE_LEVEL_VALUES: [&str; 5] = ["none", "basic", "layer", "payload", "chrome"];

/// Output formats `apr run -f/--format` accepts.
pub const RUN_FORMAT_VALUES: [&str; 4] = ["text", "json", "srt", "vtt"];

/// Output format for `apr code` non-interactive mode (PMAT-CODE-OUTPUT-FORMAT-001).
/// Mirrors Claude Code's `claude -p --output-format <fmt>` parity row.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum, Default)]
pub enum CodeOutputFormat {
    /// Plain assistant text on stdout (default; existing behavior).
    #[default]
    Text,
    /// Structured JSON envelope: `{type:"result", subtype:"success"|"error", is_error, status,
    /// duration_ms, result, session_id, num_turns, tokens_in, tokens_out, total_cost_usd,
    /// backend:{requested, ran, fell_back}|null}`, plus `error:{kind, message, exit_code}`
    /// when `subtype` is `"error"`.
    Json,
}

/// Input format for `apr code` non-interactive mode (PMAT-CODE-INPUT-FORMAT-001).
/// `--input-format json` reads `{"role":"user","content":"..."}` from stdin instead
/// of treating stdin as raw prompt text.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum, Default)]
pub enum CodeInputFormat {
    /// Raw prompt text from positional args or stdin (default; existing behavior).
    #[default]
    Text,
    /// JSON message envelope on stdin: `{"role":"user","content":"..."}`.
    Json,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Run model directly (auto-download, cache, execute)
    // #3745 S1 v1.1: the sampling controls below join this group, which is how
    // `apr surface` reads them as role `sampling`.
    #[command(groups(batuta_common::cli_roles::SamplingArg::groups()))]
    Run {
        /// Model source: local path, hf://org/repo, or URL
        #[arg(value_name = "SOURCE")]
        source: ModelRef,
        /// Text prompt (positional): `apr run model.gguf "What is 2+2?"`
        #[arg(value_name = "PROMPT")]
        positional_prompt: Option<PromptText>,
        /// Input file (audio, text, etc.)
        #[arg(short, long)]
        input: Option<InputFile>,
        /// Text prompt for generation (for LLM models)
        #[arg(short, long)]
        prompt: Option<PromptText>,
        /// Maximum tokens to generate (default: generate to end of turn, bounded by the context window)
        #[arg(short = 'n', long, default_value_t = crate::commands::run::DEFAULT_MAX_TOKENS)]
        max_tokens: usize,
        /// Enable streaming output
        #[arg(long)]
        stream: bool,
        /// Language code (for ASR models)
        #[arg(short, long)]
        language: Option<FreeText>,
        /// Task (transcribe, translate)
        #[arg(short, long)]
        task: Option<FreeText>,
        /// Output format (text, json, srt, vtt)
        #[arg(short = 'f', long, default_value = "text", value_parser = RUN_FORMAT_VALUES)]
        format: String,
        /// Disable GPU acceleration (force CPU-only inference)
        #[arg(long, alias = "cpu", conflicts_with = "gpu")]
        no_gpu: bool,
        /// Force GPU acceleration
        #[arg(long, conflicts_with = "no_gpu")]
        gpu: bool,
        /// Re-run the GPU/CPU parity guard even if a receipt for this (model,
        /// apr version, device) exists, and rewrite the receipt (#3604)
        #[arg(long)]
        revalidate: bool,
        /// Offline mode: block all network access (Sovereign AI compliance)
        #[arg(long)]
        offline: bool,
        /// Benchmark mode: output performance metrics (tok/s, latency)
        #[arg(long)]
        benchmark: bool,
        /// Enable inference tracing (APR-TRACE-001)
        #[arg(long)]
        trace: bool,
        /// Trace specific steps only (comma-separated)
        #[arg(long, value_delimiter = ',')]
        trace_steps: Option<Vec<FreeText>>,
        /// Verbose tracing (show tensor values)
        #[arg(long)]
        trace_verbose: bool,
        /// Save trace output to JSON file
        #[arg(long, value_name = "FILE")]
        trace_output: Option<OutputPath>,
        /// Trace detail level (none, basic, layer, payload, chrome)
        /// "chrome" outputs chrome://tracing JSON integrating layer trace + brick profile.
        /// F-CLIPARITY-01 / PMAT-386 / paiml/aprender#574
        #[arg(long, value_name = "LEVEL", default_value = "basic", value_parser = TRACE_LEVEL_VALUES)]
        trace_level: String,
        /// Shorthand for --trace --trace-level payload (tensor value inspection)
        #[arg(long)]
        trace_payload: bool,
        /// Enable inline Roofline profiling (PMAT-SHOWCASE-METHODOLOGY-001)
        #[arg(long)]
        profile: bool,
        /// Apply chat template for Instruct models (GAP-UX-001)
        ///
        /// Wraps prompt in ChatML format for Qwen2, LLaMA, Mistral Instruct models.
        /// Format: <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
        #[arg(long)]
        chat: bool,
        /// Sampling temperature (0.0 = greedy, default: 0.0)
        #[arg(long, default_value = "0.0", group = batuta_common::cli_roles::SamplingKind::Temperature.id())]
        temperature: f32,
        /// Top-k sampling, used when --temperature > 0. `--temperature 0` (the default)
        /// or `--top-k 1` decodes greedily; `--top-k 0` disables the filter.
        #[arg(long, default_value_t = crate::commands::run::DEFAULT_TOP_K, group = batuta_common::cli_roles::SamplingKind::TopK.id())]
        top_k: usize,
        /// Top-p nucleus sampling (0.0 = disabled). When set with --top-k, applies top-k first then top-p.
        /// F-CLIPARITY-01 / PMAT-381 / paiml/aprender#569
        #[arg(long, group = batuta_common::cli_roles::SamplingKind::TopP.id())]
        top_p: Option<f32>,
        /// RNG seed for deterministic sampling (default: 299792458, matching Candle)
        /// F-CLIPARITY-01 / PMAT-382 / paiml/aprender#570
        #[arg(long, default_value = "299792458", group = batuta_common::cli_roles::SamplingKind::Seed.id())]
        seed: u64,
        /// Repetition penalty (1.0 = no penalty, >1.0 penalizes repeats)
        /// F-CLIPARITY-01 / PMAT-383 / paiml/aprender#571
        #[arg(long, default_value = "1.0", group = batuta_common::cli_roles::SamplingKind::RepeatPenalty.id())]
        repeat_penalty: f32,
        /// Context window for repetition penalty (number of recent tokens to check)
        /// F-CLIPARITY-01 / PMAT-384 / paiml/aprender#571
        #[arg(long, default_value = "64", group = batuta_common::cli_roles::SamplingKind::RepeatLastN.id())]
        repeat_last_n: usize,
        /// Record the K most likely next tokens (token id, logit, logprob) at every
        /// generated step, plus the prompt ids actually encoded, in `--json` output
        /// (#4026). 0 (the default) records nothing; at most 20, as on the HTTP
        /// `top_logprobs`. Refused by name on a path that cannot record them
        /// (`--trace`, APR/SafeTensors, wgpu, qwen3_moe) and on an output that does
        /// not print them (text, `--benchmark`, `--batch-jsonl`). With K > 0 a greedy
        /// step picks its token on the host from the recorded logits, not by the
        /// device argmax, so an exact tie may break differently than without it.
        #[arg(
            long,
            value_name = "K",
            default_value_t = 0,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(0..=20)
        )]
        logprobs: usize,
        /// Process prompt tokens one-by-one instead of batched prefill.
        /// Useful for debugging prefill correctness (comparing per-token attention).
        /// F-CLIPARITY-01 / PMAT-385 / paiml/aprender#572
        #[arg(long)]
        split_prompt: bool,
        /// Batch mode: read prompts from JSONL, output results as JSONL.
        /// Model loads once, processes all prompts sequentially.
        /// Each input line: {"prompt": "...", "task_id": "..."}
        /// Chat template is applied automatically.
        #[arg(long, value_name = "FILE")]
        batch_jsonl: Option<InputFile>,
        /// Constrain the output to a JSON Schema: the schema inline, or `@path` to a file (#3568).
        ///
        /// Checked before the model loads; the finished output is checked again by a validator
        /// independent of the engine. A generation path that cannot apply it, or a thinking
        /// chat template, is refused by name: it never runs unconstrained. Exit 15 on refusal.
        #[arg(long, value_name = "SCHEMA|@PATH", conflicts_with = "grammar")]
        json_schema: Option<FreeText>,
        /// Constrain the output to a Lark grammar: inline, or `@path` to a file (#3568)
        #[arg(long, value_name = "GRAMMAR|@PATH")]
        grammar: Option<FreeText>,
        /// Show verbose output (model loading, backend info)
        #[arg(short, long)]
        verbose: bool,
        // PMAT-488 / #2583: shared `--backend` declaration (see `BackendArg`).
        #[command(flatten)]
        backend: BackendArg,
        // #3723: shared `--thinking` declaration (see `ThinkingArg`).
        #[command(flatten)]
        thinking: ThinkingArg,
    },
    /// Inference server (plan/run)
    Serve {
        #[command(subcommand)]
        command: ServeCommands,
    },
    /// Inspect model metadata, vocab, and structure
    Inspect {
        /// Path to .apr model file
        #[arg(value_name = "FILE")]
        file: ModelPath,
        /// Show vocabulary details
        #[arg(long)]
        vocab: bool,
        /// Show filter/security details
        #[arg(long)]
        filters: bool,
        /// Show weight statistics
        #[arg(long)]
        weights: bool,
        /// Output as JSON
        #[arg(long)]
        json: bool,
        /// Emit a 0-100 model quality score block.
        ///
        /// Per SPEC-SHIP-TWO-001 §84 P3-A (AC-SHIP2-007 quality
        /// threshold ≥ 90). The score aggregates: physics checks
        /// (no NaN/Inf, no all-zero tensors), structural
        /// completeness (architecture / hidden_size / num_layers
        /// metadata present), provenance (license + data_source +
        /// data_license non-empty), HF identity (hf_architecture
        /// stamped per PMAT-690 P0-K), and tokenizer presence
        /// (has_vocab + embedded merges). A ship-blocking model
        /// MUST score ≥ 90 by this rubric.
        #[arg(long)]
        quality: bool,
        /// Name every tensor family from `config.json` + `model.safetensors.index.json`
        /// in the given directory, reading no weights (#7330). It reads no weights, so the
        /// weight-reading flags are refused with it, never silently ignored.
        #[arg(long, conflicts_with_all = ["vocab", "filters", "weights", "quality"])]
        no_weights: bool,
    },
    /// Simple debugging output ("drama" mode available), or a debug subcommand
    ///
    /// `apr debug model.apr` dumps the file. `apr debug embed-viz --model M`
    /// projects the model's token-embedding table to 2-D — the producer
    /// `apr embed-viz-lint` reads (aprender#2377 finding 3).
    Debug {
        /// Path to .apr model file (omit only when using a subcommand)
        #[arg(value_name = "FILE")]
        file: Option<ModelPath>,
        /// Debug subcommand, e.g. `embed-viz`
        #[command(subcommand)]
        action: Option<DebugCommands>,
        /// Theatrical "drama" mode output
        #[arg(long)]
        drama: bool,
        /// Show hex dump
        #[arg(long)]
        hex: bool,
        /// Extract ASCII strings
        #[arg(long)]
        strings: bool,
        /// Limit output lines
        #[arg(long, default_value = "256")]
        limit: usize,
    },
    /// Validate model integrity and quality
    Validate {
        /// Path to .apr model file
        #[arg(value_name = "FILE")]
        file: ModelPath,
        /// Score the structural checks that ran
        #[arg(long)]
        quality: bool,
        /// Strict validation (fail on warnings)
        #[arg(long)]
        strict: bool,
        /// Minimum score to pass (0-100)
        #[arg(long)]
        min_score: Option<u8>,
        /// Compute Rayon-parallel XXH64 tensor checksums (GGUF)
        #[arg(long)]
        checksum: bool,
    },
    /// Validate a publish manifest (FALSIFY-PM-001..006).
    ///
    /// Contract: `contracts/publish-manifest-v1.yaml`
    /// Spec:     SPEC-SHIP-TWO-001 §12.3 AC-EX-004
    ValidateManifest {
        /// Path to manifest YAML
        #[arg(value_name = "MANIFEST")]
        file: ConfigPath,
        /// Optional local .apr artifact to discharge FALSIFY-PM-002 (sha256 match)
        #[arg(long, value_name = "APR_FILE")]
        artifact: Option<InputFile>,
        /// Discharge FALSIFY-PM-003 via network: HTTP HEAD + streaming sha256.
        /// Default is DEFERRED (offline-safe). Ignored when --offline is set.
        /// Closes F-PUBLISH-EXTRA-001::dogfood_ex05 (no Python in ex-05).
        #[arg(long)]
        live: bool,
    },
    /// Compare two models
    Diff {
        /// First model file
        #[arg(value_name = "FILE1")]
        file1: ModelPath,
        /// Second model file
        #[arg(value_name = "FILE2")]
        file2: ModelPath,
        /// Show weight-level differences
        #[arg(long)]
        weights: bool,
        /// Compare actual tensor values with statistical analysis
        #[arg(long)]
        values: bool,
        /// Filter tensors by name pattern (for --values)
        #[arg(long)]
        filter: Option<FreeText>,
        /// Maximum number of tensors to compare (for --values)
        #[arg(long, default_value = "10")]
        limit: usize,
        /// Account for transpose when comparing (GGUF col-major vs APR row-major)
        #[arg(long)]
        transpose_aware: bool,
        /// Output as JSON
        #[arg(long)]
        json: bool,
        /// CRUX-B-20: per-tensor quant roundtrip error report (RMSE / cosine / max_abs).
        /// FILE1 is the reference (fp16/fp32/bf16); FILE2 is the quantized variant.
        #[arg(long)]
        quant_roundtrip: bool,
        /// CRUX-B-20: cosine threshold for the quant-roundtrip exit-code gate.
        /// Any tensor with cosine < threshold makes the command exit non-zero.
        #[arg(long, default_value = "0.95",
              value_parser = crate::commands::threshold_arg::parse_cosine_f32)]
        threshold: f32,
        /// CRUX-B-20: suppress the threshold exit-code gate (still emits the report).
        #[arg(long)]
        no_threshold: bool,
    },
    /// List tensor names and shapes
    Tensors {
        /// Path to .apr model file
        #[arg(value_name = "FILE")]
        file: ModelPath,
        /// Show tensor statistics (mean, std, min, max)
        #[arg(long)]
        stats: bool,
        /// Filter tensors by name pattern
        #[arg(long)]
        filter: Option<FreeText>,
        /// Limit number of tensors shown (0 = unlimited)
        #[arg(long, default_value = "0")]
        limit: usize,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Layer-by-layer trace analysis
    #[command(args_conflicts_with_subcommands = true)]
    Trace {
        /// Optional trace subcommand (`model`, `exec`, `syscall`, `attach`)
        #[command(subcommand)]
        subcommand: Option<Box<TraceSubcommand>>,
        /// Path to .apr model file
        #[arg(value_name = "FILE")]
        file: Option<ModelPath>,
        /// Filter layers by name pattern
        #[arg(long)]
        layer: Option<FreeText>,
        /// Compare with reference model
        #[arg(long)]
        reference: Option<ModelPath>,
        /// Output as JSON
        #[arg(long)]
        json: bool,
        /// Verbose output with per-layer stats
        #[arg(short, long)]
        verbose: bool,
        /// Trace payload through model
        #[arg(long)]
        payload: bool,
        /// Diff mode
        #[arg(long)]
        diff: bool,
        /// Interactive mode
        #[arg(long)]
        interactive: bool,
        /// Save per-stage F32 tensors during trace for SHIP-007 layer-0
        /// element-wise diff. Comma-separated stage names from
        /// `apr-cli-trace-save-tensor-v1.yaml` (e.g.
        /// `embedding,qkv_matmul,attention`). Pass `all` to save every
        /// stage. Output goes to `--save-tensor-dir` if provided,
        /// else `<file_dir>/trace-tensors/<run_id>/`.
        #[arg(long, value_name = "STAGES")]
        save_tensor: Option<FreeText>,
        /// Output directory for `--save-tensor` (default: sibling
        /// `trace-tensors/<run_id>/`).
        #[arg(long, value_name = "DIR")]
        save_tensor_dir: Option<OutputPath>,
        /// Layer-id range for `--save-tensor` (default: 0..1, i.e.
        /// layer 0 only). Format: `START..END` (Rust range syntax,
        /// END exclusive).
        #[arg(long, value_name = "RANGE", default_value = "0..1")]
        save_tensor_layers: FreeText,
    },
    /// Check for best practices and conventions
    Lint {
        /// Path to .apr model file
        #[arg(value_name = "FILE")]
        file: ModelPath,
        /// Fail on warnings as well as errors.
        ///
        /// By default only ERROR-level findings fail the run. Every real model
        /// carries advisory metadata warnings (missing license, model_card,
        /// provenance), so gating on warnings meant `apr lint` could not exit 0
        /// on anything and its exit code told you nothing.
        #[arg(long)]
        strict: bool,
    },
    /// Evaluate a BeatBenchmark contract against a measured value (PMAT-741)
    #[command(name = "beat-run")]
    BeatRun {
        /// Path to a beat-benchmark contract YAML (e.g. contracts/beat-sklearn-iris-v1.yaml)
        #[arg(value_name = "CONTRACT")]
        contract: ConfigPath,
        /// Measured metric value; when given, emit a WON/REGRESSED verdict and
        /// exit non-zero on regression. Omit to just report the pinned baseline.
        #[arg(long, value_name = "VALUE")]
        measured: Option<f64>,
    },
    /// Emit a SHA-256 manifest of input files (CRUX-G-05)
    Manifest {
        /// Files to include in the manifest (one entry per file)
        #[arg(value_name = "FILES", num_args = 1..)]
        files: Vec<InputFile>,
        /// Output JSON manifest path
        #[arg(short, long, value_name = "MAN_JSON")]
        output: OutputPath,
    },
    /// Explain errors, architecture, tensors, and kernel dispatch
    Explain {
        /// Error code, model file path, or family name (auto-detected)
        #[arg(value_name = "CODE_OR_FILE")]
        code_or_file: Option<FreeText>,
        /// Path to .apr model file (optional context for --tensor)
        #[arg(short, long)]
        file: Option<ModelPath>,
        /// Explain a specific tensor
        #[arg(long)]
        tensor: Option<FreeText>,
        /// Explain kernel dispatch pipeline for architecture
        #[arg(long)]
        kernel: bool,
        /// Output as JSON
        #[arg(long)]
        json: bool,
        /// Show kernel contract details and proof obligations
        #[arg(short, long)]
        verbose: bool,
        /// Show per-kernel proof status from contract tests
        #[arg(long)]
        proof_status: bool,
    },
    /// Manage canary tests for regression
    Canary {
        #[command(subcommand)]
        command: CanaryCommands,
    },
    /// Export model to other formats
    Export {
        /// Path to .apr model file
        #[arg(value_name = "FILE", required_unless_present = "list_formats")]
        file: Option<ModelPath>,
        /// Output format (safetensors, gguf, mlx, onnx, openvino, coreml)
        #[arg(long, default_value = "safetensors")]
        format: FreeText,
        /// Output file/directory path
        #[arg(short, long)]
        output: Option<OutputPath>,
        /// Apply quantization during export (int8, int4, fp16)
        #[arg(long)]
        quantize: Option<FreeText>,
        /// List all supported export formats
        #[arg(long)]
        list_formats: bool,
        /// Batch export to multiple formats (comma-separated: gguf,mlx,safetensors)
        #[arg(long)]
        batch: Option<FreeText>,
        /// Output in JSON format
        #[arg(long)]
        json: bool,
        /// Plan mode (validate inputs, show export plan, no execution)
        #[arg(long)]
        plan: bool,
        /// #2392: Overwrite an existing output file (refused without it)
        #[arg(short, long)]
        force: bool,
    },
    /// Import from external formats (hf://org/repo, local files, URLs)
    Import {
        /// Source: hf://org/repo, local file, or URL
        #[arg(value_name = "SOURCE")]
        source: ModelRef,
        /// Output .apr file path (default: derived from source name)
        #[arg(short, long)]
        output: Option<OutputPath>,
        /// Model architecture (whisper, llama, bert, qwen2, qwen3, gpt2, starcoder, gpt-neox, opt, phi, gemma, falcon, mamba, t5, auto)
        #[arg(long, default_value = "auto")]
        arch: FreeText,
        /// Quantization (int8, int4, fp16)
        #[arg(long)]
        quantize: Option<FreeText>,
        /// Strict mode: reject unverified architectures and fail on validation errors
        #[arg(long)]
        strict: bool,
        /// Preserve Q4K quantization for fused kernel inference (GGUF only)
        /// Uses realizar's Q4K converter instead of dequantizing to F32
        #[arg(long)]
        preserve_q4k: bool,
        /// PMAT-232: External tokenizer.json for weights-only GGUF files.
        /// Required if the GGUF has no embedded tokenizer vocabulary.
        #[arg(long)]
        tokenizer: Option<InputFile>,
        /// F-GT-001: Enforce provenance chain. Rejects pre-baked GGUF imports
        /// (only SafeTensors sources allowed). Ensures single-provenance testing.
        #[arg(long)]
        enforce_provenance: bool,
        /// GH-223: Allow import without config.json (default: error).
        /// Without config.json, hyperparameters like rope_theta are inferred from
        /// tensor shapes and may be wrong, producing garbage output.
        #[arg(long)]
        allow_no_config: bool,
    },
    /// Download and cache model OR HuggingFace dataset (Ollama-like UX)
    Pull {
        /// Model reference (alias, hf:// URI, or org/repo) OR "dataset"
        /// asset-type discriminator. When this value is the literal
        /// string "dataset", the next positional `repo` is the
        /// HuggingFace dataset repo and dataset-pull semantics apply.
        #[arg(value_name = "MODEL_OR_ASSET_TYPE")]
        model_ref: ModelRef,
        /// Dataset repository (used only when model_ref == "dataset").
        /// Per `apr-cli-pull-dataset-v1.yaml`.
        #[arg(value_name = "REPO")]
        repo: Option<FreeText>,
        /// Force re-download even if cached
        #[arg(long)]
        force: bool,
        /// Verify an already-cached model by re-hashing every file against the
        /// BLAKE3 checksums recorded in `.apr-manifest.json` at download time.
        ///
        /// `apr pull` has always RECORDED those hashes and never checked them:
        /// the only integrity check in the tree compares file SIZE. Size cannot
        /// see a same-length corruption (a 7.1 GB SafeTensors blob was found
        /// with 27 of 339 tensors zeroed, byte-length exactly correct). This
        /// costs O(bytes) by design, which is why it is opt-in. Performs no
        /// network I/O.
        #[arg(long)]
        verify: bool,
        /// CRUX-A-01: resolve short name to canonical URL and exit without
        /// performing any network I/O.
        #[arg(long)]
        dry_run: bool,
        /// CRUX-A-03: pin to a specific branch, tag, or git SHA on the remote
        /// (HuggingFace Hub). Defaults to "main" when omitted.
        #[arg(long, value_name = "REV")]
        revision: Option<FreeText>,
        /// CRUX-A-20: offline mode — forbid any outbound network I/O.
        /// Equivalent to APR_OFFLINE=1 or HF_HUB_OFFLINE=1 in the environment.
        #[arg(long)]
        offline: bool,
        /// (dataset mode) Glob pattern for shard selection. May be passed
        /// multiple times; matches are unioned. fnmatch-compatible
        /// (`*`, `?`, `[a-z]`). No-match is fail-fast.
        #[arg(long, value_name = "GLOB")]
        include: Vec<FreeText>,
        /// (dataset mode) Output directory. Default:
        /// `~/.cache/aprender/datasets/<repo>/`.
        #[arg(short = 'o', long)]
        output: Option<OutputPath>,
    },
    /// Registry operations (CRUX-A-01): inspect alias map, etc.
    Registry {
        #[command(subcommand)]
        command: crate::commands::registry::RegistryCommands,
    },
    /// List cached models
    #[command(name = "list", alias = "ls")]
    List,
    /// Remove model from cache
    #[command(name = "rm", alias = "remove")]
    Rm {
        /// Model reference to remove
        #[arg(value_name = "MODEL")]
        model_ref: ModelRef,
    },
    /// Convert/optimize model
    Convert {
        /// Path to .apr model file
        #[arg(value_name = "FILE")]
        file: ModelPath,
        /// Quantize to format (int8, int4, fp16, q4k)
        #[arg(long)]
        quantize: Option<FreeText>,
        /// Compress output (none, zstd, zstd-max, lz4)
        #[arg(long)]
        compress: Option<FreeText>,
        /// Output file path
        #[arg(short, long)]
        output: OutputPath,
        /// Force overwrite existing files
        #[arg(short, long)]
        force: bool,
    },
    /// Stamp provenance fields (license, data_source, data_license) onto an existing .apr file
    ///
    /// SHIP-009 full-discharge enabler — patches the three provenance fields on
    /// a pre-built APR v2 artifact (e.g., the shipped MODEL-1 teacher whose
    /// fields are all (missing) because it was built before GATE-APR-PROV-001..003
    /// shipped). Tensor bytes and header flags are preserved verbatim.
    Stamp {
        /// Path to input .apr model file
        #[arg(value_name = "FILE")]
        file: ModelPath,
        /// SPDX license identifier (e.g., Apache-2.0)
        #[arg(long)]
        license: Option<FreeText>,
        /// Training-data source (e.g., huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
        #[arg(long = "data-source")]
        data_source: Option<FreeText>,
        /// SPDX license for data_source (e.g., Apache-2.0)
        #[arg(long = "data-license")]
        data_license: Option<FreeText>,
        /// HuggingFace class name (e.g., Qwen2ForCausalLM, LlamaForCausalLM).
        ///
        /// PMAT-690 P0-K extension (SPEC §86): patch the upstream
        /// `architectures[0]` stamp on a pre-P0-K APR so downstream
        /// consumers (apr inspect --quality, apr pretrain --init,
        /// apr export → llama-cli) see the correct HF identity.
        #[arg(long = "hf-architecture")]
        hf_architecture: Option<FreeText>,
        /// HuggingFace model_type slug (e.g., qwen2, llama).
        ///
        /// PMAT-690 P0-K extension (SPEC §86).
        #[arg(long = "hf-model-type")]
        hf_model_type: Option<FreeText>,
        /// Lowercase architecture family slug (e.g., qwen2, llama).
        ///
        /// PMAT-690 P0-K extension (SPEC §86). This is the field
        /// `apr pretrain --init` reads for arch dispatch — without
        /// patching it, pre-P0-K checkpoints with the P0-H "LlamaForCausalLM"
        /// fallback in this field cannot be loaded as Qwen2 inits.
        #[arg(long)]
        architecture: Option<FreeText>,
        /// Directory containing tokenizer files (vocab.json + merges.txt
        /// OR tokenizer.json). When provided, embeds the vocabulary +
        /// BPE merges into the APR's `custom.tokenizer.vocabulary` /
        /// `custom.tokenizer.merges` JSON metadata AND sets the
        /// HAS_VOCAB header flag.
        ///
        /// PMAT-690 P3-C-prep defect 1 fix (2026-05-17): pre-P0-K APRs
        /// trained from inits without embedded tokenizers fail `apr run`
        /// with PMAT-172. This flag lets the §86 salvage recipe embed
        /// the tokenizer post-hoc so the artifact is self-contained
        /// for inference (the apr binary's headline use case).
        #[arg(long = "tokenizer", value_name = "DIR")]
        tokenizer_dir: Option<InputFile>,
        /// Output file path
        #[arg(short, long)]
        output: OutputPath,
        /// Force overwrite existing files
        #[arg(short, long)]
        force: bool,
    },
    /// Compile model into standalone executable (APR-SPEC §4.16)
    Compile {
        /// Input .apr model file
        #[arg(value_name = "FILE", required_unless_present = "list_targets")]
        file: Option<ModelPath>,
        /// Output binary path (default: derived from model name)
        #[arg(short, long)]
        output: Option<OutputPath>,
        /// Target triple (e.g., x86_64-unknown-linux-musl)
        #[arg(long)]
        target: Option<FreeText>,
        /// Quantize weights before embedding (int8, int4, fp16)
        #[arg(long)]
        quantize: Option<FreeText>,
        /// Release mode (optimized)
        #[arg(long)]
        release: bool,
        /// Strip debug symbols
        #[arg(long)]
        strip: bool,
        /// Enable LTO (Link-Time Optimization)
        #[arg(long)]
        lto: bool,
        /// List available compilation targets
        #[arg(long)]
        list_targets: bool,
    },
    /// Merge multiple models
    Merge {
        /// Model files to merge
        #[arg(value_name = "FILES", num_args = 2..)]
        files: Vec<ModelPath>,
        /// Merge strategy (average, weighted, slerp, ties, dare)
        #[arg(long, default_value = "average")]
        strategy: FreeText,
        /// Output file path (optional in --plan mode)
        #[arg(short, long, required_unless_present = "plan")]
        output: Option<OutputPath>,
        /// Weights for weighted merge (comma-separated, e.g., "0.7,0.3")
        #[arg(long, value_delimiter = ',')]
        weights: Option<Vec<f32>>,
        /// Base model for TIES/DARE (task vectors computed as delta from base)
        #[arg(long)]
        base_model: Option<ModelPath>,
        /// DARE drop probability (default: 0.9)
        #[arg(long, default_value = "0.9")]
        drop_rate: f32,
        /// TIES trim density threshold (default: 0.2)
        #[arg(long, default_value = "0.2")]
        density: f32,
        /// RNG seed for DARE (default: 42)
        #[arg(long, default_value = "42")]
        seed: u64,
        /// Plan mode (validate inputs, show merge plan, no execution)
        #[arg(long)]
        plan: bool,
        /// #2392: Overwrite an existing output file (refused without it)
        #[arg(short, long)]
        force: bool,
    },
    /// Quantize model weights (GH-243)
    Quantize {
        /// Input model file
        #[arg(value_name = "FILE")]
        file: ModelPath,
        /// Quantization scheme: int8, int4, fp16, q4k
        #[arg(long, short = 's', default_value = "int4")]
        scheme: FreeText,
        /// Output file path (required unless --plan)
        #[arg(short, long)]
        output: Option<OutputPath>,
        /// Output format override (apr, gguf, safetensors)
        #[arg(long)]
        format: Option<FreeText>,
        /// Batch quantization (comma-separated schemes)
        #[arg(long)]
        batch: Option<FreeText>,
        /// Plan mode (estimate only, no execution)
        #[arg(long)]
        plan: bool,
        /// Force overwrite existing files
        #[arg(short, long)]
        force: bool,
    },
    /// Model optimization commands (fine-tune, prune, distill)
    #[command(flatten)]
    ModelOps(ModelOpsCommands),
    /// Start the MCP (Model Context Protocol) server over stdio
    ///
    /// Exposes `apr` as MCP tools for Claude Code, Cursor, Cline, and other
    /// MCP clients. Configure via `.mcp.json` with `{"command":"apr","args":["mcp"]}`.
    // #3745 S1 v1.1: prompts arrive over stdio JSON-RPC (the apr.run / apr.serve tools), not through a PromptText arg,
    // so the generator is declared by marker (`apr surface` → `generates: true`).
    #[command(group(batuta_common::cli_roles::ServesGeneration::group()))]
    Mcp {},
    /// Interactive terminal UI
    Tui {
        /// Path to .apr model file
        #[arg(value_name = "FILE")]
        file: Option<ModelPath>,
    },
    /// Model self-test: 10-stage pipeline integrity check (APR-TRACE-001)
    Check {
        /// Path to model file
        #[arg(value_name = "FILE")]
        file: ModelPath,
        /// Disable GPU acceleration
        #[arg(long)]
        no_gpu: bool,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// GPU status and VRAM reservation management (GPU-SHARE-001)
    #[cfg(feature = "training")]
    Gpu {
        /// Show reservations as JSON
        #[arg(long)]
        json: bool,
    },
    /// Sovereign AI coding assistant — all inference local via realizar (PMAT-182)
    
    Code {
        /// Path to local GGUF/APR model file (prefers .apr format)
        #[arg(long)]
        model: Option<ModelPath>,

        /// Project directory (loads APR.md/CLAUDE.md from this path)
        #[arg(long, default_value = ".")]
        project: DirPath,

        /// Resume previous session (optionally by ID)
        #[arg(long)]
        resume: Option<Option<FreeText>>,

        /// Agent manifest (advanced — overrides defaults)
        #[arg(long)]
        manifest: Option<ConfigPath>,

        /// Initial prompt (non-interactive: print response and exit)
        #[arg(short, long)]
        print: bool,

        /// Prompt text (positional, for -p mode).
        ///
        /// NOT `trailing_var_arg`: that made clap absorb everything after the
        /// first prompt word into the prompt, so `apr code -p "hi" --model X`
        /// silently discarded `--model` and ran whatever auto-discovery found
        /// — a wrong-model execution with no diagnostic — and typo'd flags
        /// produced no parse error at all. Options are now parsed in any
        /// position; a prompt that genuinely starts with `-` needs `--`.
        prompt: Vec<PromptText>,

        /// Max turns before stopping
        #[arg(long, default_value = "50")]
        max_turns: u32,

        /// Emit a `ccpa-trace.jsonl` describing the run to this path.
        /// Format mirrors the schema at
        /// <https://github.com/paiml/claude-code-parity-apr/blob/main/contracts/claude-code-parity-apr-v1.yaml>
        /// (`§ trace_schema`). Used by `ccpa measure` to score apr-code
        /// against canonical Claude Code reference fixtures.
        #[arg(long)]
        emit_trace: Option<OutputPath>,

        /// Output format for non-interactive (`-p`) mode (PMAT-CODE-OUTPUT-FORMAT-001).
        /// `text` (default): plain assistant text.
        /// `json`: structured `{type:"result", subtype:"success"|"error", is_error, status,
        /// duration_ms, result, session_id, num_turns, tokens_in, tokens_out, total_cost_usd,
        /// backend:{requested, ran, fell_back}|null}` envelope, plus
        /// `error:{kind, message, exit_code}` when `subtype` is `"error"`. The shape matches
        /// Claude Code's `claude -p --output-format json`; `backend` names the device that ran.
        #[arg(long, value_enum, default_value_t = CodeOutputFormat::Text)]
        output_format: CodeOutputFormat,

        /// Input format for non-interactive stdin (PMAT-CODE-INPUT-FORMAT-001).
        /// `text` (default): treat stdin as raw prompt text.
        /// `json`: parse `{"role":"user","content":"..."}` from stdin and use `content`
        /// as the prompt. Matches Claude Code's `claude -p --input-format json` shape.
        #[arg(long, value_enum, default_value_t = CodeInputFormat::Text)]
        input_format: CodeInputFormat,

        /// Run the `apr serve` child on the CPU (`apr serve run --no-gpu`) (#3978).
        /// The default is `--gpu`.
        #[arg(long, alias = "cpu", conflicts_with = "gpu")]
        no_gpu: bool,

        /// Run the `apr serve` child on the GPU (`apr serve run --gpu`), the default.
        #[arg(long, conflicts_with = "no_gpu")]
        gpu: bool,

        /// Generate exactly this many tokens per model call (#3978). Overrides the
        /// manifest value and the APR_AGENT_MAX_TOKENS_CAP cap.
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
        max_tokens: Option<u32>,

        /// Thinking mode: `off` (apr serve's default) or `on`, passed to apr serve per request and
        /// rendered by the model's own chat template; refused by name for a model whose
        /// template has no thinking mode (#3723, #3978).
        /// Same flag name and values as `apr run/chat --thinking` (#3723).
        #[arg(long, value_parser = ["off", "on"])]
        thinking: Option<String>,
    },
    /// Extended analysis, profiling, QA, and visualization commands
    #[command(flatten)]
    Extended(ExtendedCommands),

    /// Monorepo management (publish, shims, audit, archive) [dev-only]
    #[cfg(feature = "dev")]
    #[command(subcommand)]
    Mono(crate::commands::mono::MonoCommands),

    /// RAG pipeline: index, query, transcribe (was the `trueno-rag` binary)
    #[command(subcommand)]
    Rag(aprender_rag_cli::Commands),

    /// zram device management (was the `trueno-zram` binary)
    #[command(subcommand)]
    Zram(aprender_zram_cli::Commands),

    /// Discrete-event simulation: run, render, validate, verify, emc-check
    /// (was the `simular` binary)
    // disable_help_subcommand: simular's `Commands` carries an explicit `Help`
    // variant. Standalone that is fine -- its own `Cli` sets
    // disable_help_subcommand = true, so clap does not also generate one. That
    // attribute lives on `Cli`, which apr never constructs: it embeds the
    // `Commands` enum directly, so clap's auto-`help` came back and collided:
    //     Command sim: command name `help` is duplicated
    // clap's duplicate check is #[cfg(debug_assertions)], so a release build
    // would have SHIPPED the ambiguity instead of panicking.
    #[command(subcommand, disable_help_subcommand = true)]
    Sim(simular::cli::Commands),

    /// Compute-graph profiling: profile, bench, roofline, doctor
    /// (was the `aprender-cgp` binary)
    #[command(subcommand)]
    Cgp(cgp::cli::Commands),

    /// Print apr's own command surface as JSON (`apr-cli-surface/v1`, #3745).
    ///
    /// Hidden: it is a gate input, not a user command. Every subcommand path and
    /// every argument, with each argument's role read from the type that built
    /// it. Release cells are derived from this output rather than from a list
    /// someone typed.
    #[command(hide = true)]
    Surface,

    /// PTX falsification analysis and FKR test generation: analyze, gen-fkr
    /// (was the `aprender-ptx-debug` binary; pure Rust, so unlike `apr ptx`
    /// it needs no build feature)
    #[command(subcommand, name = "ptx-debug")]
    PtxDebug(trueno_ptx_debug::cli::Command),

    /// Provable-contracts: validate, lint, score, kani, proof-status
    /// (the `pv` binary keeps shipping under its own name; this is the
    /// in-apr route to the same commands, also reachable as `apr contract`)
    #[command(subcommand, visible_alias = "contract")]
    Pv(aprender_contracts_cli::cli::Commands),

    /// Draw a plot from CSV data (terminal or SVG),
    /// limited to the grammar the ggplot2 conformance rows prove.
    /// Proven-only: refuses by name whatever no ggplot2 row proves.
    #[cfg(feature = "visualization")]
    Plot(trueno_viz::plot_cli::cli::PlotFlags),

    /// README.md rendered from docs/readme/: render, comply, score
    #[command(subcommand)]
    Readme(aprender_contracts_cli::readme_apr::Action),
    /// Map artefacts (APR-MAP-001 MAP-4): `bundle` writes a parquet bundle from shapes and a CSV.
    #[cfg(feature = "visualization")]
    #[command(subcommand)]
    Map(MapCommand),
    /// Bioinformatics file operations (BIO-CLI-001): inspect, validate, convert, index, featurize.
    /// Pure Rust; the logic is `aprender_bio::cli_ops`.
    #[command(subcommand)]
    Bio(BioCommands),
    /// Project base-layer tools: digest, materialize, and dematerialize FCPXML projects.
    #[command(subcommand)]
    Project(ProjectCommands),
    /// Neurosymbolic PR critic tooling (QWEN4-CRITIC-001): emit-nt, mutate, verify, review, orchestrate.
    #[command(subcommand)]
    Critic(CriticCommands),
}

/// Subcommands for `apr critic` (QWEN4-CRITIC-001).
#[derive(clap::Subcommand, Debug, Clone)]
pub enum CriticCommands {
    /// Parse a `<think>/JSON` review report or graduation receipt and emit sorted W3C N-Triples.
    EmitNt {
        /// Path to a raw `<think>/JSON` or JSON review report file.
        #[arg(long, value_name = "FILE")]
        report: Option<InputFile>,
        /// Path to a graduation receipt JSON file.
        #[arg(long, value_name = "FILE")]
        receipt: Option<InputFile>,
        /// Optional unified diff file for post-image line intersection validation.
        #[arg(long, value_name = "PATCH")]
        diff: Option<InputFile>,
        /// Output `.nt` file path.
        #[arg(long, value_name = "OUT")]
        out: OutputPath,
        /// Commit SHA embedded in emitted report URIs.
        #[arg(
            long,
            default_value = "0000000000000000000000000000000000000000",
            value_name = "SHA"
        )]
        commit_sha: FreeText,
        /// Model digest embedded in emitted report URIs.
        #[arg(
            long,
            default_value = "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            value_name = "DIGEST"
        )]
        model_digest: FreeText,
        /// Allow empty `<think>` traces (low reasoning effort).
        #[arg(long)]
        low_effort: bool,
    },
    /// Generate seeded surgical Rust AST or Turtle SHACL mutant corpus rows.
    Mutate {
        /// Input `.rs` or `.ttl` file.
        #[arg(long, value_name = "FILE")]
        input: InputFile,
        /// Output JSONL path.
        #[arg(long, value_name = "OUT")]
        out: OutputPath,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 20_261_231)]
        seed: u64,
    },
    /// Score rollout JSONL via bounded Bubblewrap dual-worktree verification and optional ReST-SFT export.
    Verify {
        /// Input rollout JSONL file.
        #[arg(long, value_name = "FILE")]
        rollouts: InputFile,
        /// Output scored JSONL file.
        #[arg(long, value_name = "OUT")]
        out: OutputPath,
        /// Maximum concurrent sandbox workers (default: 1).
        #[arg(long, default_value_t = 1)]
        max_workers: usize,
        /// Read-only offline Cargo vendor directory mounted inside bwrap.
        #[arg(long, default_value = "/srv/cargo-vendor", value_name = "DIR")]
        vendor_dir: DirPath,
        /// Per-command sandbox wall-clock timeout in seconds.
        #[arg(long, default_value_t = 45)]
        timeout_secs: u64,
        /// Optional path to export verified Stage-A ReST-SFT JSONL rows.
        #[arg(long, value_name = "FILE")]
        export_sft: Option<OutputPath>,
        /// Minimum rollout reward required for ReST-SFT export.
        #[arg(long, default_value_t = 0.99)]
        min_reward: f64,
    },
    /// Run 3-pass (`contracts`, `concurrency`, `security`) shadow review against an `apr serve` endpoint.
    Review {
        /// Diff slice file to review.
        #[arg(long, value_name = "PATCH")]
        diff: InputFile,
        /// OpenAI-compatible chat completions endpoint.
        #[arg(
            long,
            default_value = "http://127.0.0.1:8080/v1/chat/completions",
            value_name = "URL"
        )]
        endpoint: FreeText,
        /// Served model identifier.
        #[arg(long, default_value = "qwen3.5-9b", value_name = "MODEL")]
        model: ModelRef,
        /// Optional JSONL shadow ledger path to append structured audit rows.
        #[arg(long, value_name = "FILE")]
        ledger: Option<OutputPath>,
        /// Exit non-zero on a validated BLOCK verdict (default: zero-weight shadow exit 0).
        #[arg(long)]
        enforce: bool,
    },
    /// Run or dry-run the Stage-A ReST-SFT overnight loop with co-tenant GPU lock verification.
    Orchestrate {
        /// Path to `OrchestrateConfig` JSON file.
        #[arg(long, value_name = "FILE")]
        config: ConfigPath,
        /// Print planned stages without executing host commands.
        #[arg(long)]
        dry_run: bool,
    },
}

/// Subcommands for `apr project`.
#[derive(clap::Subcommand, Debug, Clone)]
pub enum ProjectCommands {
    /// Print the OPBD1 base digest of an `org.paiml.project` FCPXML file.
    Digest {
        /// Path to the FCPXML project file.
        #[arg(value_name = "PATH")]
        path: InputFile,
    },
    /// Materialize stored `file:///__ROOT__/` URLs to local `file://` URLs after verifying SHA-256 (F-17).
    Materialize(ProjectTransformArgs),
    /// Dematerialize local `file://` URLs back to `file:///__ROOT__/` and verify no absolute paths remain (F-16).
    Dematerialize(ProjectTransformArgs),
}

/// Shared flags for `apr project materialize` and `apr project dematerialize`.
#[derive(clap::Args, Debug, Clone)]
pub struct ProjectTransformArgs {
    /// Path to the FCPXML project file.
    #[arg(value_name = "PATH")]
    pub path: InputFile,
    /// Path to a TOML roots file (`id = "/abs/dir"` or `[roots]`).
    #[arg(long, value_name = "FILE", required_unless_present = "root")]
    pub roots: Option<InputFile>,
    /// Inline root mapping (`ID=DIR`, repeatable).
    #[arg(long = "root", value_name = "ID=DIR")]
    pub root: Vec<FreeText>,
    /// Write the resulting FCPXML to PATH instead of stdout.
    #[arg(short, long, value_name = "PATH")]
    pub output: Option<OutputPath>,
}

/// Subcommands for `apr bio` (BIO-CLI-001). Each one parses its flags here and
/// hands the work to `aprender_bio::cli_ops` through `commands::bio`.
#[derive(clap::Subcommand, Debug, Clone)]
pub enum BioCommands {
    /// Print a sequence or annotation file's format, record count and one detail line.
    ///
    /// Text is three lines (`format:`, `records:`, `detail:`); `--json` prints one
    /// object with the keys format, records and detail; `--quiet` alone prints nothing.
    /// A BGZF file counts its data blocks, a GFF3 file its features. Exit 3 when the
    /// file is missing, 4 when it does not parse as its format, 12 when the format is
    /// unknown or cannot be told (no extension and no `--format`).
    Inspect {
        /// The file to read.
        #[arg(value_name = "FILE")]
        file: InputFile,
        /// The format: fa or fasta, fq or fastq, bed, sam, vcf, gff or gff3, bgzf.
        /// Default: the file extension, read as one of those names (`bgz` as bgzf, `fna` as fasta).
        #[arg(long, value_name = "FORMAT")]
        format: Option<FreeText>,
    },
    /// Strictly validate a file: it must parse, and the format's writer must accept it back.
    /// A BGZF file must be indexable instead: no empty block before its first data block.
    ///
    /// Text is one `ok:` line; `--json` prints one object with the keys valid, format and records;
    /// `--quiet` alone prints nothing. Exit 3 when the file is missing, 4 when it is not valid,
    /// 12 when the format is unknown or cannot be told (no extension and no `--format`).
    Validate {
        /// The file to check.
        #[arg(value_name = "FILE")]
        file: InputFile,
        /// The format: fa or fasta, fq or fastq, bed, sam, vcf, gff or gff3, bgzf.
        /// Default: the file extension, read as one of those names (`bgz` as bgzf, `fna` as fasta).
        #[arg(long, value_name = "FORMAT")]
        format: Option<FreeText>,
    },
    /// Convert between two formats.
    ///
    /// Without `-o` the converted bytes go to stdout, even under `--quiet` or `--json`.
    /// With `-o` the report is one `wrote` line, or one JSON object under `--json`.
    /// An existing output is refused (exit 5) unless `--force`; an output that is the
    /// input file is refused (exit 12) even with `--force`.
    Convert {
        /// The input file.
        #[arg(value_name = "FILE")]
        file: InputFile,
        /// Source format name. Default: from the extension.
        #[arg(long, value_name = "FORMAT")]
        from: Option<FreeText>,
        /// Target format name.
        #[arg(long, value_name = "FORMAT")]
        to: FreeText,
        /// Output file. Without it the converted bytes go to stdout.
        #[arg(short, long, value_name = "PATH")]
        output: Option<OutputPath>,
        /// Permit a lossy conversion (e.g. FASTQ to FASTA drops the qualities).
        #[arg(long)]
        allow_lossy: bool,
        /// Overwrite the output file when it exists.
        #[arg(long)]
        force: bool,
    },
    /// Write an index beside a FASTA (`.fai`) or BGZF (`.gzi`) file.
    ///
    /// An existing index is refused (exit 5) unless `--force`; an index path that is
    /// the input file is refused (exit 12) even with `--force`.
    Index {
        /// The FASTA or BGZF file to index.
        #[arg(value_name = "FILE")]
        file: InputFile,
        /// Index format: fasta or bgzf. Default: from the extension.
        #[arg(long, value_name = "FORMAT")]
        format: Option<FreeText>,
        /// Output index file. Default: the input path with `.fai` or `.gzi` appended.
        #[arg(short, long, value_name = "PATH")]
        output: Option<OutputPath>,
        /// Overwrite the index when it exists.
        #[arg(long)]
        force: bool,
    },
    /// Count k-mers in a FASTA or FASTQ file and print a `kmer,count` CSV.
    ///
    /// `--json` prints one JSON array of `{kmer, count}` objects instead. The counts
    /// are the command's output, so `--quiet` does not suppress them.
    Featurize {
        /// The FASTA or FASTQ file.
        #[arg(value_name = "FILE")]
        file: InputFile,
        /// The format name (fasta or fastq). Default: from the extension.
        #[arg(long, value_name = "FORMAT")]
        format: Option<FreeText>,
        /// k-mer length, 1 to 31.
        #[arg(long, value_name = "K")]
        k: usize,
    },
}

/// Subcommands for `apr map` (APR-MAP-001 MAP-4).
#[cfg(feature = "visualization")]
#[derive(clap::Subcommand, Debug, Clone)]
pub enum MapCommand {
    /// Build a map bundle: shapes and a CSV in, `manifest.json` and parquet parts out.
    Bundle(MapBundleFlags),
}

/// The flags of `apr map bundle`. The logic is `trueno_viz::bundle::cli`; this only parses.
#[cfg(feature = "visualization")]
#[derive(clap::Args, Debug, Clone)]
pub struct MapBundleFlags {
    /// Shapes file: GeoJSON, or TopoJSON with `--topojson`.
    #[arg(long, value_name = "PATH")]
    pub shapes: InputFile,
    /// Read `--shapes` as TopoJSON.
    #[arg(long)]
    pub topojson: bool,
    /// The shape property that joins a shape to a CSV key.
    #[arg(long, value_name = "PROPERTY")]
    pub join: FreeText,
    /// The CSV file that holds the values.
    #[arg(long, value_name = "PATH")]
    pub csv: InputFile,
    /// The CSV column that holds the join key.
    #[arg(long, value_name = "COLUMN")]
    pub key: FreeText,
    /// The CSV columns to carry as values, comma-separated.
    #[arg(long, value_name = "COLUMNS", value_delimiter = ',', required = true)]
    pub values: Vec<FreeText>,
    /// Hex circumradius, in projected units.
    #[arg(long, value_name = "RADIUS")]
    pub hex_radius: f64,
    /// Output directory; created when missing.
    #[arg(long, value_name = "DIR")]
    pub out: DirPath,
    /// Overwrite a `manifest.json` already in the output directory.
    #[arg(long)]
    pub force: bool,
}

/// Subcommands for `apr debug` (aprender#2377 finding 3).
///
/// `embed-viz` is the PRODUCER for `apr embed-viz-lint`: CRUX-F-18 shipped the
/// lint with help pointing at `apr debug embed-viz`, which did not exist, so
/// its schema / row-count / determinism gates had never run on real data.
#[derive(Subcommand, Debug)]
pub enum DebugCommands {
    /// Project a model's token-embedding table to 2-D and write the
    /// `token_id,token_str,x,y` CSV `apr embed-viz-lint` reads.
    ///
    /// Reads the real embedding tensor (GGUF / APR / SafeTensors, dequantising
    /// as needed). `--projection umap` is REFUSED with a non-zero exit rather
    /// than labelling a different algorithm's output "umap".
    EmbedViz {
        /// Model file holding the embedding table
        #[arg(long, value_name = "FILE")]
        model: ModelPath,
        /// Embedding tensor name (default: auto-detect the known names)
        #[arg(long, value_name = "NAME")]
        tensor: Option<FreeText>,
        /// Projection method: exact `pca`, seeded `random`, or `umap` (refused)
        #[arg(long, value_enum, default_value_t = EmbedProjection::Pca)]
        projection: EmbedProjection,
        /// Seed pinning the random projection, so a rerun is byte-identical
        #[arg(long, value_name = "N", default_value_t = 0)]
        seed: u64,
        /// Project only the first N vocabulary rows (default: all)
        #[arg(long, value_name = "N")]
        limit: Option<usize>,
        /// Token text, one per line, for the `token_str` column. Without it apr
        /// reads the GGUF vocabulary, or writes `<unresolved>`
        #[arg(long, value_name = "FILE")]
        tokens: Option<InputFile>,
        /// Write the CSV here instead of stdout
        #[arg(short, long, value_name = "FILE")]
        output: Option<OutputPath>,
        /// Overwrite an existing --output file (refused without it)
        #[arg(short, long)]
        force: bool,
    },
}

/// Subcommands for `apr trace`: model layer tracing and Linux syscall/exec tracing.
#[derive(Subcommand, Debug)]
pub enum TraceSubcommand {
    /// Layer-by-layer trace analysis of an .apr / GGUF model
    Model {
        #[arg(value_name = "FILE")]
        file: ModelPath,
        #[arg(long)]
        layer: Option<FreeText>,
        #[arg(long)]
        reference: Option<ModelPath>,
        #[arg(long)]
        json: bool,
        #[arg(short, long)]
        verbose: bool,
        #[arg(long)]
        payload: bool,
        #[arg(long)]
        diff: bool,
        #[arg(long)]
        interactive: bool,
        #[arg(long, value_name = "STAGES")]
        save_tensor: Option<FreeText>,
        #[arg(long, value_name = "DIR")]
        save_tensor_dir: Option<OutputPath>,
        #[arg(long, value_name = "RANGE", default_value = "0..1")]
        save_tensor_layers: FreeText,
    },
    /// Trace command execution via renacer (Linux + `visualization` feature)
    Exec {
        #[arg(last = true, required = true, value_name = "CMD")]
        cmd: Vec<FreeText>,
    },
    /// Trace system calls of a command via renacer (Linux + `visualization` feature)
    Syscall {
        #[arg(last = true, required = true, value_name = "CMD")]
        cmd: Vec<FreeText>,
    },
    /// Attach renacer syscall tracer to a running PID (Linux + `visualization` feature)
    Attach {
        #[arg(value_name = "PID")]
        pid: u32,
    },
}

#[cfg(all(test, feature = "training"))]
#[path = "code_output_format_help_tests.rs"]
mod code_output_format_help_tests;

#[cfg(test)]
#[path = "ptx_help_marker_tests.rs"]
mod ptx_help_marker_tests;
