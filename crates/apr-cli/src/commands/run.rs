//! Run command implementation
//!
//! Implements APR-SPEC §4.15: Run Command
//!
//! Run models directly with zero configuration. Supports:
//! - Local files: `apr run model.apr --input audio.wav`
//! - HuggingFace: `apr run hf://openai/whisper-tiny --input audio.wav`
//! - URLs: `apr run https://example.com/model.apr --input audio.wav`
//!
//! Features automatic:
//! - Model caching (~/.apr/cache/)
//! - mmap loading for models >50MB
//! - Backend selection (AVX2/GPU/WASM via trueno)
//!
//! # Architecture (APR-CLI-DELEGATE-001)
//!
//! All inference now delegates to `realizar::run_inference()` via `execute_with_realizar()`.
//!
//! The pre-realizar `execute_{apr,safetensors,gguf}_inference` paths were
//! deleted (#4266); `run` has exactly one generation path.

#![allow(unused_imports)]
#![allow(unused_variables)]
#![allow(clippy::needless_return)]
#![allow(clippy::format_push_string)]
#![allow(clippy::map_unwrap_or)]
#![allow(clippy::disallowed_methods)]

use crate::error::{CliError, Result};
use colored::Colorize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// `apr run --top-k`'s default: realizar's `DEFAULT_TOP_K`, the top-k `apr chat` and
/// `apr serve` also sample with (#3754). It used to be 1, which every decode loop reads as
/// greedy, so `--temperature 0.8` alone decoded greedily and said nothing. Greedy is
/// unchanged: it comes from `--temperature 0` (the default), or an explicit `--top-k 1`.
#[cfg(feature = "inference")]
pub(crate) const DEFAULT_TOP_K: usize = realizar::infer::DEFAULT_TOP_K;
/// `apr run --max-tokens`'s default (FIRST-RUN U-04, #7482): the context window of the
/// models this build ships against, so a reply runs to end of turn instead of being cut
/// at 32 tokens. Generation stops at the EOS token long before this bound. Only the dense
/// CPU loop and qwen35 shrink it to the model's `context_length` (realizar's `decode_budget`);
/// the CUDA, wgpu and MoE loops run the full bound, so their KV sizing is not clamped here.
pub(crate) const DEFAULT_MAX_TOKENS: usize = 32768;

/// The JSON `stop_reason` for `apr run`: realizar's EOS stop (`stop`) is reported as
/// `end-of-turn`, a budget cut stays `length`, and an absent reason stays absent.
/// `finish_reason` keeps the raw value because `gbnf_lint` gates on `{stop, length}`.
pub(crate) fn stop_reason_label(finish: Option<&str>) -> Option<&str> {
    match finish {
        Some("stop") => Some("end-of-turn"),
        other => other,
    }
}
/// Without `inference` there is no sampler: `--top-k` parses and nothing reads it.
#[cfg(not(feature = "inference"))]
pub(crate) const DEFAULT_TOP_K: usize = 1;

/// Model source types
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ModelSource {
    /// Local file path
    Local(PathBuf),
    /// HuggingFace Hub (hf://org/repo or hf://org/repo/filename.gguf)
    HuggingFace {
        org: String,
        repo: String,
        /// Optional specific file within the repo (e.g., "model-q4_k_m.gguf")
        file: Option<String>,
    },
    /// Direct URL
    Url(String),
}

impl ModelSource {
    /// Parse a source string into a ModelSource
    pub(crate) fn parse(source: &str) -> Result<Self> {
        if source.starts_with("hf://") {
            let path = source.strip_prefix("hf://").unwrap_or(source);
            let parts: Vec<&str> = path.split('/').collect();
            if parts.len() >= 2 && !parts[0].is_empty() && !parts[1].is_empty() {
                // Check if there's a filename (3rd part with extension)
                let file = if parts.len() >= 3 && parts[2].contains('.') {
                    Some(parts[2..].join("/"))
                } else {
                    None
                };
                Ok(Self::HuggingFace {
                    org: parts[0].to_string(),
                    repo: parts[1].to_string(),
                    file,
                })
            } else {
                Err(CliError::InvalidFormat(format!(
                    "Invalid HuggingFace source: {source}. Expected hf://org/repo"
                )))
            }
        } else if source.starts_with("http://") || source.starts_with("https://") {
            Ok(Self::Url(source.to_string()))
        } else {
            Ok(Self::Local(PathBuf::from(source)))
        }
    }

    /// Get cache path for this source
    pub(crate) fn cache_path(&self) -> PathBuf {
        let cache_dir = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".apr")
            .join("cache");

        match self {
            Self::Local(path) => path.clone(),
            Self::HuggingFace { org, repo, .. } => cache_dir.join("hf").join(org).join(repo),
            Self::Url(url) => {
                // Hash URL for cache key
                let hash = format!("{:x}", md5_hash(url.as_bytes()));
                cache_dir.join("urls").join(&hash[..16])
            }
        }
    }
}

/// Simple MD5-like hash for cache keys (not cryptographic)
fn md5_hash(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in data {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Run options
#[derive(Debug, Clone)]
pub(crate) struct RunOptions {
    /// Input file (audio, text, etc.)
    pub input: Option<PathBuf>,
    /// Text prompt for LLM generation
    pub prompt: Option<String>,
    /// Maximum tokens to generate
    pub max_tokens: usize,
    /// Output format (text, json, srt, vtt)
    pub output_format: String,
    /// Force re-download (bypass cache)
    pub force: bool,
    /// Disable GPU acceleration
    pub no_gpu: bool,
    /// #3757: the user EXPLICITLY asked for an accelerator (`--gpu`, or
    /// `--backend cuda|wgpu|gpu`). Gates the wgpu ATTEMPT, not just the
    /// post-hoc `reconcile_accelerator` verdict.
    pub accel_forced: bool,
    /// Offline mode: refuse any network access
    pub offline: bool,
    /// Benchmark mode: output performance metrics
    pub benchmark: bool,
    /// Verbose mode: show loading/backend metadata (NOISY-GUARD F-UX-27)
    pub verbose: bool,
    /// Enable inference tracing (APR-TRACE-001)
    pub trace: bool,
    /// Trace specific steps only
    pub trace_steps: Option<Vec<String>>,
    /// Verbose tracing (show tensor values)
    pub trace_verbose: bool,
    /// Save trace output to JSON file
    pub trace_output: Option<PathBuf>,
    /// Trace detail level: none, basic, layer, payload (PMAT-480)
    pub trace_level: String,
    /// Enable inline Roofline profiling (PMAT-480)
    pub profile: bool,
    /// Sampling temperature (0.0 = greedy argmax, >0 = stochastic)
    /// PMAT-496 / F-CLIPARITY-01
    pub temperature: f32,
    /// Top-k sampling (0 = disabled)
    pub top_k: usize,
    /// Top-p nucleus sampling (None = disabled)
    pub top_p: Option<f32>,
    /// RNG seed for deterministic sampling
    pub seed: u64,
    /// Repetition penalty (1.0 = no penalty)
    pub repeat_penalty: f32,
    /// Context window for repetition penalty
    pub repeat_last_n: usize,
    /// Process prompt tokens one-by-one (debug prefill)
    pub split_prompt: bool,
    /// `--language` and `--task`: not wired up yet (GH-516). Carried so that a decoder can
    /// refuse them by name (#8079).
    pub language: Option<String>,
    pub task: Option<String>,
    /// `--revalidate`: run the GPU/CPU parity guard again (#3604).
    pub revalidate: bool,
    /// `--backend`, as typed.
    pub backend: Option<String>,
    /// #3672: apply the model's chat template (`--chat`, or an instruct/chat source name)
    /// even when its metadata and file name say base model. The prompt itself stays raw.
    pub chat_template: bool,
    /// #3723: `--thinking on|off`. `None` renders the production default; realizar applies it
    /// to the rendered prompt and refuses `on` for a template with no thinking mode.
    pub thinking: Option<bool>,
    /// #4026: `--logprobs K`. 0 records nothing.
    pub logprobs_top_k: usize,
    /// `--stream`: emit one NDJSON event per generated token.
    ///
    /// Known here (not only at the print site) because streaming is the one
    /// mode that needs per-token decoded text, and resolving the tokenizer for
    /// it costs a second open of the model file.
    pub stream: bool,
    /// #3793: `--json-schema` / `--grammar`, as given (inline or `@path`), read and checked
    /// before the model loads.
    pub constraint: ConstraintArgs,
}

/// `apr run --json-schema` / `--grammar` as the user gave them (#3793).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ConstraintArgs {
    /// A JSON Schema, inline or `@path`.
    pub json_schema: Option<String>,
    /// A Lark grammar, inline or `@path`.
    pub grammar: Option<String>,
}

impl ConstraintArgs {
    /// Whether either flag was given.
    pub(crate) fn is_set(&self) -> bool {
        self.json_schema.is_some() || self.grammar.is_some()
    }
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            input: None,
            prompt: None,
            max_tokens: DEFAULT_MAX_TOKENS,
            output_format: "text".to_string(),
            force: false,
            no_gpu: false,
            accel_forced: false,
            offline: false,
            benchmark: false,
            verbose: false,
            trace: false,
            trace_steps: None,
            trace_verbose: false,
            trace_output: None,
            trace_level: "basic".to_string(),
            profile: false,
            temperature: 0.0,
            top_k: DEFAULT_TOP_K,
            top_p: None,
            seed: 299_792_458,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            split_prompt: false,
            language: None,
            task: None,
            revalidate: false,
            backend: None,
            chat_template: false,
            thinking: None,
            logprobs_top_k: 0,
            stream: false,
            constraint: ConstraintArgs::default(),
        }
    }
}

/// What `apr run --json` reports about the prompt and how generation ended (#3718).
///
/// RAH (#3716) rebuilt Qwen3.5's tokenizer from the GGUF just to learn how many
/// prompt tokens the model saw, and could not tell a reply cut at `--max-tokens`
/// from one that finished. Every field is `None` when the inference path did not
/// report it, which is `null` in the JSON and never a zero that reads as measured.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RunUsage {
    /// Tokens actually fed to the model: after the chat template, including BOS.
    pub prompt_tokens: Option<usize>,
    /// Tokens the engine generated. Unlike `RunResult::tokens_generated`, never a
    /// word-count stand-in.
    pub completion_tokens: Option<usize>,
    /// `"stop"` (a stop token ended it) or `"length"` (the budget did).
    pub finish_reason: Option<&'static str>,
    /// The model's context window, from its metadata.
    pub context_length: Option<usize>,
    /// #3981: generation wall time (prefill + decode), in ms, when the backend marked
    /// where generation began. `None` means the path did not measure it, and then
    /// `tok_per_sec` still includes setup.
    pub generation_ms: Option<u64>,
    /// #3981: the part of the inference window that was NOT generation: weight upload,
    /// F2 validation. `None` when `generation_ms` is.
    pub setup_ms: Option<u64>,
}

/// Run result
#[derive(Debug, Clone)]
pub(crate) struct RunResult {
    /// Output text
    pub text: String,
    /// Processing time in seconds
    pub duration_secs: f64,
    /// Whether model was cached
    pub cached: bool,
    /// Number of tokens generated (for benchmark mode)
    pub tokens_generated: Option<usize>,
    /// Tokens per second from inference engine (GH-250)
    pub tok_per_sec: Option<f64>,
    /// Whether GPU was used (GH-250)
    pub used_gpu: Option<bool>,
    /// #3826: whether a GPU backend was ATTEMPTED, whatever the outcome.
    ///
    /// `used_gpu` records whether the GPU PRODUCED the tokens, so on its own it
    /// collapses "nothing was tried" and "something was tried and refused" into
    /// one `false`. `fell_back` needs the difference.
    pub gpu_attempted: Option<bool>,
    /// GH-250: Generated token IDs for parity checking
    pub generated_tokens: Option<Vec<u32>>,
    /// Per-token decoded text, positionally aligned with `generated_tokens`.
    ///
    /// `Some` only in `--stream` mode and only when a tokenizer for the model
    /// could be resolved. `--stream` used to emit `"text":""` for every token
    /// because nothing ever decoded the ids one at a time.
    pub token_texts: Option<Vec<String>>,
    /// Prompt and completion counts plus the finish reason (#3718).
    pub usage: RunUsage,
    /// #4026: `{top_k, prompt_token_ids, steps}` when `--logprobs K` > 0, else `None`.
    pub logprobs: Option<serde_json::Value>,
    /// #3793: a constrained run whose output was produced and then refused (`Truncated`, or
    /// `SchemaViolation` from the second reader). The output is still emitted in `--json`,
    /// beside the refusal; the run then exits non-zero.
    pub constraint_refusal: Option<crate::error::ConstraintRefusal>,
}

/// Resolve a user-supplied model argument into a [`ModelSource`].
///
/// This is the single source of truth for "is this a local file, an `hf://`
/// repo, or a URL?" — every command that accepts a model argument must use it
/// rather than re-deriving the rules. `apr chat` used to carry a copy that
/// omitted the local-path guards and rewrote every argument containing a slash
/// to `hf://<arg>`, so an absolute path became `hf:///home/...` and 404'd.
///
/// `offline` suppresses the HuggingFace API probe that picks the best file in a
/// repo; the caller's own offline handling in [`resolve_model`] then reports a
/// cache miss instead of reaching the network.
///
/// `reuse_store` (off under `--force`) keeps a bare `org/repo` that the model store
/// already holds unresolved, so [`find_cached_model`] answers it from the store
/// instead of picking, and downloading, another file of the repo (aprender#7481).
pub(crate) fn resolve_model_source(
    source: &str,
    offline: bool,
    reuse_store: bool,
) -> Result<ModelSource> {
    // Resolve alias if applicable
    let resolved_source =
        crate::commands::aliases::resolve_short_name(source).unwrap_or_else(|| source.to_string());

    // Convert to canonical HF if it looks like org/repo (but isn't a local path)
    let hf_uri = if !resolved_source.contains("://")
        && resolved_source.contains('/')
        && !std::path::Path::new(&resolved_source).exists()
        && !resolved_source.starts_with('/')
    {
        format!("hf://{resolved_source}")
    } else {
        resolved_source
    };

    // GH-213: Actually query HF to find the best GGUF file.
    // Only for something that is already an hf:// reference: `resolve_hf_model`
    // normalizes any slash-bearing, scheme-less argument back into `hf://<arg>`
    // (`normalize_hf_uri`), which would undo the local-path decision above and
    // turn an existing `models/tiny.gguf` into the repo `hf://models/tiny.gguf`.
    // Skipped offline as well — it is a network call.
    let stored = reuse_store && crate::commands::pull::store_path_for_name(&hf_uri).is_some();
    let fully_resolved_source = if offline || stored || !hf_uri.starts_with("hf://") {
        hf_uri
    } else {
        match crate::commands::pull::resolve_hf_model(&hf_uri) {
            Ok(crate::commands::pull::ResolvedModel::SingleFile(uri)) => uri,
            _ => hf_uri,
        }
    };

    ModelSource::parse(&fully_resolved_source)
}

/// Run the model on input
#[provable_contracts_macros::contract("apr-cli-operations-v1", equation = "long_running_graceful")]
pub(crate) fn run_model(source: &str, options: &RunOptions) -> Result<RunResult> {
    let start = Instant::now();

    let model_source = resolve_model_source(source, options.offline, !options.force)?;

    // Resolve model path (download if needed, respecting offline mode)
    let model_path = resolve_model(&model_source, options.force, options.offline)?;

    // Validate model exists
    if !model_path.exists() {
        return Err(CliError::FileNotFound(model_path));
    }

    // APR-EMBED-001 EG-5 (I-3): an embedding model is refused by kind, naming `apr embed`, before a
    // tokenizer or backend is built.
    crate::commands::model_kind_gate::refuse_non_generative_path(&model_path, "run")?;

    // Check if input is required
    let input_path = options.input.as_ref();

    // Load and run model
    // BUG-RUN-001 FIX: Now receives InferenceOutput with actual token count
    let output = execute_inference(&model_path, input_path, options)?;

    let duration = start.elapsed();

    // BUG-RUN-001 FIX: Use actual token count from inference engine if available,
    // otherwise fall back to word count approximation
    let tokens_generated = output
        .tokens_generated
        .or_else(|| Some(output.text.split_whitespace().count()));

    Ok(RunResult {
        text: output.text,
        duration_secs: duration.as_secs_f64(),
        cached: matches!(model_source, ModelSource::Local(_)) || model_source.cache_path().exists(),
        tokens_generated,
        tok_per_sec: output.tok_per_sec,
        used_gpu: output.used_gpu,
        gpu_attempted: output.gpu_attempted,
        generated_tokens: output.generated_tokens,
        token_texts: output.token_texts,
        usage: output.usage,
        logprobs: output.logprobs,
        constraint_refusal: output.constraint_refusal,
    })
}

/// Resolve model source to local path
///
/// When `offline` is true, this function enforces strict network isolation:
/// - Local files are allowed
/// - Cached models are allowed (no network required)
/// - Non-cached remote sources are rejected with a clear error
///
/// Per Section 9.2 (Sovereign AI): "apr run --offline is mandatory for production"
pub(crate) fn resolve_model(source: &ModelSource, force: bool, offline: bool) -> Result<PathBuf> {
    // CRUX-A-20: `chat` called this with a hardcoded `offline = false`, so
    // `apr --offline chat hf://org/repo` downloaded the model. Consult the
    // process-wide offline latch as well as the parameter, so a caller that
    // forgets to forward the flag cannot re-enable the network.
    let offline = offline || crate::commands::offline::network_forbidden();
    match source {
        ModelSource::Local(path) => run_dir_gguf::resolve_local_path(path),
        ModelSource::HuggingFace { org, repo, file } => {
            resolve_hf_source(org, repo, file.as_deref(), force, offline)
        }
        ModelSource::Url(url) => resolve_url_source(source, url, force, offline),
    }
}

/// The `hf://` arm of [`resolve_model`], split out unchanged: inline, the two
/// remote arms held its cognitive complexity at 29 against the pre-commit
/// ceiling of 25.
fn resolve_hf_source(
    org: &str,
    repo: &str,
    file: Option<&str>,
    force: bool,
    offline: bool,
) -> Result<PathBuf> {
    // Check multiple cache locations for the model
    // GH-528: Skip cache when --force is set to re-download
    if !force {
        if let Some(path) = find_cached_model(org, repo, file) {
            if cached_has_required_companions(&path, offline)? {
                return Ok(path);
            }
        }
    }

    if offline {
        // OFFLINE MODE: Reject any network access attempt.
        //
        // CRUX-A-20: a BARE `hf://org/repo` gets a different message,
        // because "not cached" would be a claim we cannot support. The
        // caller reached here having asked the Hub API which file the
        // repo means (`run_model` → `resolve_hf_model`) and been
        // refused, so `file` is None and the pacha cache — keyed on the
        // full `hf://org/repo/<file>` — cannot be probed at all. The
        // file may well be cached under a name we cannot name.
        if file.is_none() {
            return Err(CliError::ValidationFailed(format!(
                "OFFLINE MODE: cannot resolve hf://{org}/{repo} to a file. \
                 Which file a bare repo means is only knowable from the \
                 HuggingFace API, and network access is disabled. Name the \
                 file (e.g. hf://{org}/{repo}/model.safetensors), pass a \
                 local path, or cache it first with: apr import hf://{org}/{repo}"
            )));
        }
        return Err(CliError::ValidationFailed(format!(
            "OFFLINE MODE: Model hf://{org}/{repo} not cached. \
             Network access is disabled. Cache the model first with: \
             apr import hf://{org}/{repo}"
        )));
    }

    // Auto-download like ollama
    eprintln!("{}", format!("Downloading hf://{org}/{repo}...").yellow());
    download_hf_model(org, repo, file)
}

/// The URL arm of [`resolve_model`], split out unchanged (see [`resolve_hf_source`]).
fn resolve_url_source(
    source: &ModelSource,
    url: &str,
    force: bool,
    offline: bool,
) -> Result<PathBuf> {
    let cache_path = source.cache_path();
    // GH-528: Skip cache when --force is set
    if !force && cache_path.exists() {
        // Cached URLs are allowed even in offline mode
        find_model_in_dir(&cache_path)
    } else if offline {
        // OFFLINE MODE: Reject any network access attempt
        Err(CliError::ValidationFailed(format!(
            "OFFLINE MODE: URL {url} not cached. \
             Network access is disabled. Download and cache the model first."
        )))
    } else {
        // Auto-download from URL
        eprintln!("{}", format!("Downloading {url}...").yellow());
        download_url_model(url)
    }
}

/// Find model in various cache locations (HF cache, apr cache)
///
/// If `file` is specified, look for that exact file. Otherwise, search for common model files.
/// Search for a target file (or common model filenames) in a directory.
fn find_model_file_in_dir(dir: &Path, file: Option<&str>) -> Option<PathBuf> {
    if let Some(filename) = file {
        let path = dir.join(filename);
        if path.exists() {
            return Some(path);
        }
    } else {
        // Sharded model indices are preferred if present
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            return Some(index_path);
        }

        for name in &["model.safetensors", "pytorch_model.bin", "model.apr"] {
            let path = dir.join(name);
            if path.exists() {
                return Some(path);
            }
        }
    }
    None
}

/// Search HuggingFace hub cache snapshots for a model.
fn find_in_hf_cache(org: &str, repo: &str, file: Option<&str>) -> Option<PathBuf> {
    let hf_cache = dirs::home_dir()?
        .join(".cache")
        .join("huggingface")
        .join("hub");
    let snapshots_dir = hf_cache
        .join(format!("models--{org}--{repo}"))
        .join("snapshots");
    let entries = std::fs::read_dir(&snapshots_dir).ok()?;
    for entry in entries.flatten() {
        if let Some(found) = find_model_file_in_dir(&entry.path(), file) {
            return Some(found);
        }
    }
    None
}

/// Search APR cache for a model.
fn find_in_apr_cache(org: &str, repo: &str, file: Option<&str>) -> Option<PathBuf> {
    let apr_cache = dirs::home_dir()?
        .join(".apr")
        .join("cache")
        .join("hf")
        .join(org)
        .join(repo);
    if !apr_cache.exists() {
        return None;
    }
    if let Some(filename) = file {
        let path = apr_cache.join(filename);
        if path.exists() {
            return Some(path);
        }
    } else {
        // Sharded model indices are preferred if present
        let index_path = apr_cache.join("model.safetensors.index.json");
        if index_path.exists() {
            return Some(index_path);
        }

        for ext in &["apr", "safetensors", "gguf"] {
            let path = apr_cache.join(format!("model.{ext}"));
            if path.exists() {
                return Some(path);
            }
        }
    }
    None
}

fn find_cached_model(org: &str, repo: &str, file: Option<&str>) -> Option<PathBuf> {
    // 1. Check HF Cache
    if let Some(path) = find_in_hf_cache(org, repo, file) {
        return Some(path);
    }

    // 2. Check APR Cache
    if let Some(path) = find_in_apr_cache(org, repo, file) {
        return Some(path);
    }

    // 3. Check Pacha Cache (used by `apr pull` for HF single-file streaming)
    if let Some(filename) = file {
        if let Ok(pacha_dir) = crate::commands::pull::get_pacha_cache_dir() {
            // Reconstruct the original model_ref that `apr pull` would have hashed
            let model_ref = format!("hf://{org}/{repo}/{filename}");
            let (_, pacha_path) =
                crate::commands::pull::build_single_cache_path(&pacha_dir, &model_ref, filename);
            if pacha_path.exists() {
                return Some(pacha_path);
            }
        }
    }

    // 4. The one model store, by repo name (aprender#7481 U-02): a bare `hf://org/repo`
    //    was recorded under `org/repo` by an earlier `apr run` or `apr pull`.
    if file.is_none() {
        if let Some(path) = crate::commands::pull::store_path_for_name(&format!("{org}/{repo}")) {
            return Some(path);
        }
    }

    None
}

fn cached_has_required_companions(path: &Path, offline: bool) -> Result<bool> {
    if !is_safetensors_path(path) {
        return Ok(true);
    }
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let missing = ["config.json", "tokenizer.json"].into_iter().find(|n| {
        !path
            .parent()
            .is_some_and(|d| d.join(n).exists() || d.join(format!("{stem}.{n}")).exists())
    });
    match missing {
        None => Ok(true),
        Some(n) if offline => Err(CliError::MissingCompanionFile(format!(
            "{n} is required for inference with {} (offline mode)",
            path.display()
        ))),
        Some(_) => Ok(false),
    }
}

fn validate_hf_args(org: &str, repo: &str, file: Option<&str>) -> Result<()> {
    let bad = |s: &str, slash: bool| {
        s.is_empty()
            || s.contains("..")
            || (!slash && s.contains('/'))
            || s.starts_with('/')
            || s.split('/').any(|p| p.is_empty() || p == ".")
            || s.chars()
                .any(|c| matches!(c, '\\' | '?' | '#') || c.is_control() || c.is_whitespace())
    };
    if bad(org, false) || bad(repo, false) {
        return Err(CliError::ValidationFailed(format!(
            "Invalid HuggingFace repository path: {org}/{repo}"
        )));
    }
    if let Some(f) = file.filter(|f| bad(f, true)) {
        return Err(CliError::ValidationFailed(format!(
            "Invalid HuggingFace file path: {f}"
        )));
    }
    Ok(())
}

fn is_safetensors_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".safetensors.index.json"))
        || path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
}

/// Download model from HuggingFace and cache it
pub(crate) fn download_hf_model(org: &str, repo: &str, file: Option<&str>) -> Result<PathBuf> {
    validate_hf_args(org, repo, file)?;
    let dir = if file.is_some() {
        crate::commands::pull::get_pacha_cache_dir()?
    } else {
        hf_cache_dir(org, repo)?
    };
    let base_url = format!("https://huggingface.co/{org}/{repo}/resolve/main");
    download_hf_model_to(org, repo, file, &base_url, &dir)
}

fn download_hf_model_to(
    org: &str,
    repo: &str,
    file: Option<&str>,
    base_url: &str,
    dir: &Path,
) -> Result<PathBuf> {
    validate_hf_args(org, repo, file)?;
    let path = if let Some(filename) = file {
        std::fs::create_dir_all(dir)?;
        let model_ref = format!("hf://{org}/{repo}/{filename}");
        let (_, path) = crate::commands::pull::build_single_cache_path(dir, &model_ref, filename);
        let part = PathBuf::from(format!("{}.part", path.display()));
        if let Err(e) =
            crate::commands::pull::download_file(&format!("{base_url}/{filename}"), &part)
        {
            std::fs::remove_file(&part).ok();
            return Err(e);
        }
        std::fs::rename(&part, &path)?;
        if is_safetensors_path(&path) {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
            download_safetensors_companions(base_url, dir, &path, Some(stem))?;
        }
        crate::commands::pull::record_store_name(dir, &model_ref, &path)?;
        path
    } else {
        let model_path = download_main_safetensors(dir, base_url)?;
        download_safetensors_companions(base_url, dir, &model_path, None)?;
        model_path
    };
    eprintln!("{}", "  Download complete!".green());
    Ok(path)
}

fn download_safetensors_companions(
    base_url: &str,
    dir: &Path,
    model_path: &Path,
    stem: Option<&str>,
) -> Result<()> {
    let mut created = vec![model_path.to_path_buf()];
    for (src, required) in [
        ("config.json", true),
        ("tokenizer.json", true),
        ("tokenizer_config.json", false),
    ] {
        let dest = stem.map_or_else(|| src.to_string(), |s| format!("{s}.{src}"));
        if let Some(p) = download_companion(base_url, dir, src, &dest, required, &created)? {
            created.push(p);
        }
    }
    Ok(())
}

fn hf_cache_dir(org: &str, repo: &str) -> Result<PathBuf> {
    let dir = dirs::home_dir()
        .ok_or_else(|| CliError::ValidationFailed("Cannot find home directory".to_string()))?
        .join(".apr")
        .join("cache")
        .join("hf")
        .join(org)
        .join(repo);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Download SafeTensors weights. GH-127: prefer sharded (index.json) over single file.
fn download_main_safetensors(cache_dir: &Path, base_url: &str) -> Result<PathBuf> {
    let index_url = format!("{base_url}/model.safetensors.index.json");
    let index_path = cache_dir.join("model.safetensors.index.json");

    if crate::commands::pull::download_file(&index_url, &index_path).is_ok() {
        eprintln!("  Detected sharded model (multi-tensor)");
        return download_sharded_model(cache_dir, &index_path, base_url);
    }

    let model_url = format!("{base_url}/model.safetensors");
    let model_path = cache_dir.join("model.safetensors");
    eprintln!("  Downloading model.safetensors...");
    crate::commands::pull::download_file(&model_url, &model_path)?;
    Ok(model_path)
}

fn download_companion(
    base_url: &str,
    dir: &Path,
    src: &str,
    dest: &str,
    required: bool,
    cleanup: &[PathBuf],
) -> Result<Option<PathBuf>> {
    let url = format!("{base_url}/{src}");
    let path = dir.join(dest);
    let part = PathBuf::from(format!("{}.part", path.display()));
    eprintln!("  Downloading {src}...");
    if let Err(e) = crate::commands::pull::download_file(&url, &part) {
        let _ = std::fs::remove_file(&part);
        if !required {
            eprintln!("  Note: {src} not available (optional): {e}");
            return Ok(None);
        }
        for p in cleanup {
            let _ = std::fs::remove_file(p);
        }
        return Err(match e {
            CliError::HttpNotFound(_) => CliError::MissingCompanionFile(format!(
                "{src} is required for inference but was not found in repository ({url}). Ensure the HuggingFace repo contains {src}"
            )),
            other => CliError::NetworkError(format!("{src} is required for inference but download failed: {other}")),
        });
    }
    std::fs::rename(&part, &path)?;
    Ok(Some(path))
}

#[path = "run_dir_gguf.rs"]
mod run_dir_gguf;

include!("inference_output.rs");
include!("run_trace_print.rs");
include!("run_entry.rs");
include!("run_07.rs");
