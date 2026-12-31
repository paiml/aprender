//! Interactive Chat Command
//!
//! Provides a REPL interface for interactive chat with language models.
//!
//! Toyota Way: Genchi Genbutsu + Visual Control
//! - Go and see the actual model outputs
//! - Optionally visualize token probabilities for transparency
//!
//! # Y13/Y14 Compliance
//!
//! Per spec Section Y.3:
//! - Y13: Architecture-agnostic (auto-detect from model metadata)
//! - Y14: Format-agnostic (supports APR, GGUF, SafeTensors)
//!
//! # Example
//!
//! ```bash
//! apr chat model.apr              # APR format
//! apr chat model.gguf             # GGUF format
//! apr chat model.safetensors      # SafeTensors format
//! apr chat model.safetensors --inspect        # Show top-k probabilities
//! apr chat model.safetensors --temperature 0.7 --top-p 0.9
//! ```

use crate::error::CliError;
use crate::output;
#[cfg(feature = "inference")]
use aprender::text::llama_tokenizer::LlamaTokenizer;
// PMAT-109: Qwen tokenizer needed for APR/SafeTensors format
use aprender::text::bpe::Qwen2BpeTokenizer;
// PMAT-181: Read EOS token from APR metadata (fixes GH-170)
use aprender::serialization::apr::AprReader;
// Chat template support (Toyota Way: Standardized Work)
// #3801: ONE detector. `apr chat` used to import these from aprender-core, whose
// `TemplateFormat` has seven variants and **no `Qwen3NoThink`** — so on this path
// no-think was not merely unselected, it was unrepresentable, and every `qwen*`
// became ChatML. `apr serve`, `apr run --chat` and `apr qa`'s golden gate all take
// realizar's detector and give `qwen3`/`qwen35` the no-think template; chat alone
// left the model in thinking mode, measured emitting `<think>Okay, the user is
// asking…` on Qwen3-1.7B. Two functions with the same name, two enums, one of
// which could not express the right answer.
use colored::Colorize;
#[cfg(feature = "inference")]
use realizar::chat_template::{
    auto_detect_template, detect_format_from_name, ChatMessage, ChatTemplateEngine, TemplateFormat,
};
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

// No fallback imports — inference feature is required for chat

#[cfg(feature = "inference")]
mod chat_qwen4;

/// Chat configuration options
pub(crate) struct ChatConfig {
    /// Sampling temperature (0 = greedy)
    pub temperature: f32,
    /// Nucleus sampling threshold
    pub top_p: f32,
    /// Maximum tokens to generate per response
    pub max_tokens: usize,
    /// System prompt (optional)
    pub system: Option<String>,
    /// Show inspection info (top-k probs, tokens/sec)
    pub inspect: bool,
    /// Force CPU inference (skip CUDA even if available)
    /// Default: false - GPU is preferred when available (F-GPU-134b)
    pub force_cpu: bool,
    /// #3955: an accelerator was REQUESTED (`--gpu`, `--backend cuda|wgpu`),
    /// derived by the same `run_accelerator_forced` `apr run` uses, so the
    /// envelope's `requested` means the same thing on both surfaces.
    pub accel_forced: bool,
    /// #3794: emit a machine-readable session summary naming the backend that
    /// actually answered. `apr run --format json` has reported
    /// `backend: {requested, ran, fell_back}` for some time; `apr chat`
    /// reported nothing, so a harness could not hold chat to its lane.
    pub json: bool,
    /// Enable inference tracing (APR-TRACE-001)
    pub trace: bool,
    /// Trace output file path
    pub trace_output: Option<std::path::PathBuf>,
    /// #3723: `--thinking on|off`, applied to every rendered turn
    /// (`realizar::chat_template::apply_thinking_mode`). `None`: the production default.
    pub thinking: Option<bool>,
}

impl Default for ChatConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            max_tokens: 512,
            system: None,
            inspect: false,
            force_cpu: false, // F-GPU-134b: Default to GPU when available
            accel_forced: false,
            json: false,
            trace: false,
            trace_output: None,
            thinking: None,
        }
    }
}

/// Resolve the model argument of `apr chat` to a concrete file on disk.
///
/// Delegates to the same resolver `apr run` uses
/// ([`crate::commands::run::resolve_model_source`]) so that a local path is a
/// local path in both commands. `chat` previously carried its own copy that
/// rewrote *any* argument containing a slash to `hf://<arg>`, which turned
/// `/home/me/model.apr` into `hf:///home/me/model.apr` and then 404'd against
/// huggingface.co — and it hard-coded `offline = false`, so `--offline` could
/// not stop the request either.
fn resolve_chat_model(path_arg: &Path, offline: bool) -> Result<std::path::PathBuf, CliError> {
    // If path_arg looks like a filesystem path (absolute or starts with ./, ../)
    // and doesn't exist on disk, fail fast with the original path in the error
    // — don't run it through HF alias resolution, which would mangle the
    // FileNotFound payload (regression test: test_run_file_not_found,
    // test_run_nonexistent_path_without_trace).
    let source_str = path_arg.to_string_lossy();
    let looks_like_path =
        path_arg.is_absolute() || source_str.starts_with("./") || source_str.starts_with("../");
    if looks_like_path && !path_arg.exists() {
        return Err(CliError::FileNotFound(path_arg.to_path_buf()));
    }

    let model_source = crate::commands::run::resolve_model_source(&source_str, offline, true)?;
    let actual_path = crate::commands::run::resolve_model(&model_source, false, offline)?;

    // Validate file exists
    if !actual_path.exists() {
        return Err(CliError::FileNotFound(actual_path));
    }
    Ok(actual_path)
}

/// Run the chat command with optional inference tracing (APR-TRACE-001)
#[allow(clippy::too_many_arguments)]
#[provable_contracts_macros::contract("apr-cli-operations-v1", equation = "long_running_graceful")]
pub(crate) fn run(
    path_arg: &Path,
    temperature: f32,
    top_p: f32,
    max_tokens: usize,
    system: Option<&str>,
    inspect: bool,
    force_cpu: bool,
    accel_forced: bool,
    backend: Option<&str>,
    trace: bool,
    trace_steps: Option<&[String]>,
    trace_verbose: bool,
    trace_output: Option<std::path::PathBuf>,
    trace_level: &str,
    profile: bool,
    offline: bool,
    json: bool,
    // #3723: `--thinking on|off` (None: the production default).
    thinking: Option<bool>,
) -> Result<(), CliError> {
    contract_pre_temperature_bounds!();
    contract_pre_session_state_machine!();

    // Take this branch's resolver, which strictly supersedes main's inline
    // block: `resolve_chat_model` already carries main's FileNotFound fast-fail
    // for absolute/./../ paths verbatim, AND threads `offline` through
    // (#2416's concern), AND fixes the defect this branch exists for — main's
    // block still rewrites every path containing a slash to
    // `format!("hf://{resolved_source}")`, which is what turned
    // /home/noah/models/x.apr into hf:///home. Keeping main's version would
    // re-ship that P0.
    let actual_path = resolve_chat_model(path_arg, offline)?;
    let path = actual_path.as_path();

    // #3022: decide the format ONCE, here, and refuse rather than substitute. Everything
    // downstream — the banner, the session, the tokenizer, the generator — is handed this
    // one answer, so the banner can no longer name a format the loader did not use.
    let format = resolve_chat_format(path)?;

    // #8079: a Qwen4 GGUF has a session of its own. What that has not built is refused by
    // name, never warned about and dropped.
    #[cfg(feature = "inference")]
    if crate::commands::qwen4_run::is_qwen4_gguf_path(path) {
        // The options with no field in `ChatConfig`; `chat_qwen4` decides on every field.
        let wgpu = crate::commands::qwen4_run::wgpu_asked(accel_forced, backend);
        chat_qwen4::refuse_unbuilt_flags(&[
            (wgpu, "--backend wgpu"),
            (trace_steps.is_some(), "--trace-steps"),
            (trace_verbose, "--trace-verbose"),
            (!matches!(trace_level, "basic" | "none"), "--trace-level"),
            (profile, "--profile"),
        ])?;
        let config = ChatConfig {
            temperature,
            top_p,
            max_tokens,
            system: system.map(String::from),
            inspect,
            force_cpu,
            accel_forced,
            json,
            trace,
            trace_output,
            thinking,
        };
        return chat_qwen4::run(path, format, &config);
    }

    // GH-520: Warn on unimplemented trace/profile flags for chat mode
    if trace_steps.is_some() {
        eprintln!("Warning: --trace-steps is not yet implemented for chat. Flag ignored.");
    }
    if trace_verbose {
        eprintln!("Warning: --trace-verbose is not yet implemented for chat. Flag ignored.");
    }
    if profile {
        eprintln!("Warning: --profile is not yet implemented for chat. Flag ignored.");
    }

    // Setup trace config if tracing enabled (APR-TRACE-001)
    if trace {
        eprintln!(
            "{}",
            "Inference tracing enabled for chat (APR-TRACE-001)".cyan()
        );
        eprintln!("  Trace level: {}", trace_level);
        if let Some(steps) = trace_steps {
            eprintln!("  Trace steps: {}", steps.join(", "));
        }
        if trace_verbose {
            eprintln!("  Verbose mode enabled");
        }
        if let Some(ref path) = trace_output {
            eprintln!("  Output: {}", path.display());
        }
        if profile {
            eprintln!("  Roofline profiling enabled");
        }
    }

    // trace_steps, trace_verbose, trace_level reserved for future use
    let _ = (trace_steps, trace_verbose, trace_level, profile, backend);

    let config = ChatConfig {
        temperature,
        top_p,
        max_tokens,
        system: system.map(String::from),
        inspect,
        force_cpu,
        accel_forced,
        json,
        trace,
        trace_output,
        thinking,
    };

    print_welcome_banner_for(path, format, &config);

    // Run the REPL
    let result = run_repl(path, &config);
    contract_post_temperature_bounds!(&());
    contract_post_session_state_machine!(&());
    result
}

/// #3794: may this chat session PRE-LOAD the model onto an accelerator?
///
/// One rule for all three formats, because the defect was that the gate existed
/// nowhere and the fix has to hold in three places. `chat_session_02.rs` calls
/// `try_init_gguf_cuda` / `try_init_apr_cuda` / `try_init_safetensors_cuda`; a
/// regression that re-drops the check from any ONE of them is the same bug
/// again for that format, so the predicate is shared and the table covers all
/// three.
///
/// Generation already honoured `force_cpu`, so this was never a wrong-answer
/// bug — it was VRAM held for the session's lifetime by a run that asked for
/// none, outside `/tmp/apr-gpu.lock` and therefore invisible to `gpu-q`.
/// Measured on an RTX 4090 with qwen2.5-coder-1.5b-q4_k_m: peak 4070 MiB under
/// `--no-gpu` before this, 0 MiB after.
#[must_use]
fn cuda_preload_allowed(force_cpu: bool, format: ModelFormat) -> bool {
    let _ = format; // every format is gated by the same rule; named so it cannot silently diverge
    !force_cpu
}

/// Model format variants (Y14: format-agnostic)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelFormat {
    /// Native APR v2 format (preferred per Native Library Mandate)
    Apr,
    /// GGUF format (llama.cpp compatible)
    Gguf,
    /// HuggingFace SafeTensors format
    SafeTensors,
    /// HuggingFace SafeTensors split across shards, named by a
    /// `model.safetensors.index.json` manifest (#3022).
    ShardedSafeTensors,
    /// Demo mode with tiny random weights
    Demo,
}

/// Detect model format from the file NAME (Y14: format-agnostic).
///
/// #3022: the sharded arm is matched on the SUFFIX, before `extension()`, and that
/// ordering is the whole fix. `Path::extension()` returns the last dot-segment, so on
/// `model.safetensors.index.json` it is `Some("json")` — which matched no arm and fell
/// through to `Demo`, and `apr chat` then ran the toy demo model while printing the real
/// model's path. Any future format whose name carries more than one dot must be matched
/// here too, not in the `match` below.
fn detect_format(path: &Path) -> ModelFormat {
    if path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".safetensors.index.json"))
    {
        return ModelFormat::ShardedSafeTensors;
    }
    match path.extension().and_then(|e| e.to_str()) {
        Some("apr") => ModelFormat::Apr,
        Some("gguf") => ModelFormat::Gguf,
        Some("safetensors") => ModelFormat::SafeTensors,
        _ => ModelFormat::Demo,
    }
}

/// The ONE place `apr chat` decides what the user's file is — and the only place
/// allowed to conclude "nothing I can load".
///
/// **`Demo` is never a resolution of a path the user named.** By the time this runs,
/// `resolve_chat_model` has already proven the file exists, so every `Demo` here is a
/// silent substitution of tiny random weights for a real model — which is exactly how
/// #3022 read as a successful, empty 7B response: `Loaded Demo format in 0.00s (0.0 MB)`,
/// zero tokens, **exit code 0**, under a banner printing the real model's path.
///
/// The magic-byte probe is not a fallback to guessing; it is the opposite. A model whose
/// name carries an unusual extension is still a model, and reading its first 8 bytes says
/// so with certainty (ALB-099: 8 bytes, never the whole file). Only when neither the name
/// nor the bytes identify a format does this refuse — with a code from `error.rs`
/// (`ModelLoadFailed`, exit 6), never by loading something else.
///
/// # Errors
/// [`CliError::ModelLoadFailed`] when `path` is not a format `apr chat` can load.
fn resolve_chat_format(path: &Path) -> Result<ModelFormat, CliError> {
    let by_name = detect_format(path);
    if by_name != ModelFormat::Demo {
        return Ok(by_name);
    }
    if let Some(by_bytes) = format_from_leading_bytes(path) {
        if by_bytes != ModelFormat::Demo {
            return Ok(by_bytes);
        }
    }
    Err(CliError::ModelLoadFailed(format!(
        "{} is not a model format apr chat can load.\n  \
         Recognised: .apr, .gguf, .safetensors, and a sharded SafeTensors index (*.safetensors.index.json).\n  \
         apr chat will not substitute its built-in demo model for a file you named (#3022).",
        path.display()
    )))
}

/// `metadata.total_size` out of a `model.safetensors.index.json`, in bytes.
///
/// The manifest is the only place a sharded model states its own size before any shard is
/// opened, and reporting it is what keeps the load line honest: the bytes of the index
/// itself are ~20 KB regardless of whether it names a 0.5B or a 70B (#3022).
fn sharded_total_size(index_bytes: &[u8]) -> Option<u64> {
    let v: serde_json::Value = serde_json::from_slice(index_bytes).ok()?;
    v.get("metadata")?.get("total_size")?.as_u64()
}

/// The first 8 bytes of `path`, classified — or `None` if it cannot be read.
///
/// Deliberately 8 bytes and not `read_to_end`: the caller may have been handed a 30 GB
/// model, and the question ("what format is this?") is answered by the header.
fn format_from_leading_bytes(path: &Path) -> Option<ModelFormat> {
    use std::io::Read;
    let mut head = [0_u8; 8];
    let mut file = std::fs::File::open(path).ok()?;
    let mut filled = 0;
    while filled < head.len() {
        match file.read(&mut head[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(_) => return None,
        }
    }
    Some(detect_format_from_bytes(&head[..filled]))
}

/// Try loading a tokenizer from a specific path, printing success/failure.
fn try_load_tokenizer(path: &Path, label: &str) -> Option<Qwen2BpeTokenizer> {
    match Qwen2BpeTokenizer::from_file(path) {
        Ok(tok) => {
            println!(
                "{} {} ({})",
                format!("Loaded tokenizer{label}:").green(),
                path.display(),
                format!("{} tokens", tok.vocab_size()).dimmed()
            );
            Some(tok)
        }
        Err(e) => {
            println!(
                "{} {}",
                format!("Warning: Failed to load tokenizer{label}:").yellow(),
                e
            );
            None
        }
    }
}

/// Search HuggingFace cache for Qwen tokenizer.json files.
fn search_hf_cache_tokenizer(hf_cache: &Path) -> Option<Qwen2BpeTokenizer> {
    let entries = std::fs::read_dir(hf_cache).ok()?;
    search_hf_entries(entries.flatten().map(|e| e.path()))
}

/// Visit cache entries IN THE GIVEN ORDER (#7057: the order is an input, so a
/// test can place an unreadable entry first on any host).
fn search_hf_entries<I: IntoIterator<Item = std::path::PathBuf>>(
    entries: I,
) -> Option<Qwen2BpeTokenizer> {
    for entry in entries {
        let is_qwen = entry
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("models--Qwen"));
        if !is_qwen {
            continue;
        }
        let snapshots_dir = entry.join("snapshots");
        // #3881: this was `.ok()?`, which returns None from the WHOLE function —
        // so the FIRST `models--Qwen*` entry with an unreadable `snapshots/`
        // ended the search and every later entry went unvisited. Measured on
        // lambda: 20 `models--Qwen*` entries, 3 unreadable, 12 carrying a
        // tokenizer — and `read_dir` returned an unreadable one FIRST, so the
        // search aborted on iteration 0 and `apr chat` reported the MODEL as
        // invalid while the right tokenizer sat three entries later. `read_dir`
        // order is arbitrary, so this is a coin flip per host, not a fixed bug.
        let Ok(snapshots) = std::fs::read_dir(&snapshots_dir) else {
            continue;
        };
        for snapshot in snapshots.flatten() {
            let tokenizer_path = snapshot.path().join("tokenizer.json");
            if tokenizer_path.exists() {
                if let Some(tok) = try_load_tokenizer(&tokenizer_path, " from HuggingFace cache") {
                    return Some(tok);
                }
            }
        }
    }
    None
}

/// Try to load tokenizer from a path if it exists.
fn try_tokenizer_at(path: &Path, label: &str) -> Option<Qwen2BpeTokenizer> {
    if path.exists() {
        try_load_tokenizer(path, label)
    } else {
        None
    }
}

/// The tokenizer an `.apr` carries INSIDE it (#3911).
///
/// `None` for any model that is not an `.apr`, cannot be opened, or embeds no
/// vocabulary/merges — all of which are "not my business", never an error: the
/// caller still has its own refusal to make.
///
/// The merges array holds `"left right"` strings, split on the FIRST space, which
/// is how `realizar::apr::metadata::get_embedded_merges` reads the same field. Two
/// readers of one format must agree about it, so this mirrors that split exactly
/// rather than inventing a second interpretation.
fn try_embedded_apr_tokenizer(model_path: &Path) -> Option<Qwen2BpeTokenizer> {
    let reader = AprReader::open(model_path).ok()?;

    let vocab: Vec<String> = reader
        .get_metadata("tokenizer.vocabulary")?
        .as_array()?
        .iter()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();

    let merges: Vec<(String, String)> = reader
        .get_metadata("tokenizer.merges")?
        .as_array()?
        .iter()
        .filter_map(|v| {
            let s = v.as_str()?;
            let mut parts = s.splitn(2, ' ');
            Some((parts.next()?.to_string(), parts.next()?.to_string()))
        })
        .collect();

    // Vocabulary WITHOUT merges is a decode-only tokenizer; `chat` must encode, so
    // half an answer is not an answer. Fall through to the refusal, which names
    // what was searched.
    if vocab.is_empty() || merges.is_empty() {
        return None;
    }

    Qwen2BpeTokenizer::from_vocab_merges_data(&vocab, &merges).ok()
}

/// PMAT-109: Find Qwen tokenizer from model dir, HF cache, or APR cache.
/// Search for a Qwen tokenizer alongside the model file.
fn find_qwen_tokenizer_sibling(model_path: &Path) -> Option<Qwen2BpeTokenizer> {
    if let Some(parent) = model_path.parent() {
        if let Some(stem) = model_path.file_stem().and_then(|s| s.to_str()) {
            let prefixed = parent.join(format!("{stem}.tokenizer.json"));
            if let Some(tok) = try_tokenizer_at(&prefixed, " from pacha cache") {
                return Some(tok);
            }
        }
    }
    model_path
        .parent()
        .and_then(|p| try_tokenizer_at(&p.join("tokenizer.json"), ""))
}

fn find_qwen_tokenizer(model_path: &Path) -> Result<Option<Qwen2BpeTokenizer>, CliError> {
    find_qwen_tokenizer_from(model_path, dirs::home_dir().as_deref())
}

/// `find_qwen_tokenizer` with the MACHINE-GLOBAL cache root injected (#3917).
///
/// The two caches below live under `$HOME`, so the function's answer depends on
/// unrelated work the machine has done. `test_find_qwen_tokenizer_nonexistent_path`
/// asserted `InvalidFormat` — which is the error a box WITH a Qwen cache produces,
/// because the search succeeds on some other model's tokenizer and the load then
/// fails. On a clean machine nothing is found and the error is
/// `MissingCompanionFile`. The test passed on developer boxes and failed on both CI
/// platforms, and the passing answer was the wrong one.
///
/// Taking `home` as a parameter rather than reading it makes the clean-machine
/// behaviour reachable from a test, so the assertion can be about the function
/// instead of about the machine.
fn find_qwen_tokenizer_from(
    model_path: &Path,
    home: Option<&Path>,
) -> Result<Option<Qwen2BpeTokenizer>, CliError> {
    if let Some(tok) = find_qwen_tokenizer_sibling(model_path) {
        return Ok(Some(tok));
    }

    // #3911: THE MODEL ITSELF — after the sibling files, BEFORE the machine-global
    // caches. An `.apr` converted from GGUF embeds `tokenizer.vocabulary` AND
    // `tokenizer.merges` (PMAT-171), which is a complete BPE tokenizer. `apr serve`
    // has always used it; `chat` searched four FILESYSTEM locations and reported
    // "No Qwen tokenizer found" for a model carrying one (measured on gx10:
    // `…-q4k.apr` failed chat rc=3 while serve answered all six routes 200 on the
    // same binary, minutes apart).
    //
    // THE ORDER IS THE CORRECTNESS, not a preference. The two searches below are
    // MACHINE-GLOBAL: `~/.cache/huggingface/hub/models--Qwen--*` and
    // `~/.apr/tokenizers/qwen2/` hold SOME Qwen tokenizer, from some other model.
    // Using one for THIS model is a guess that happens to work while the vocabulary
    // matches. The tokenizer inside the model is the model's own, so it must win
    // over any cache — while an explicit sibling file, which an operator placed
    // deliberately for this model, still wins over both.
    //
    // Placing it last instead (the first draft) meant it NEVER RAN on any box with
    // a Qwen cache, and an end-to-end test on such a box passed for the wrong
    // reason. That near-miss is why the test asserts `vocab_size`, not `is_some`.
    if let Some(tok) = try_embedded_apr_tokenizer(model_path) {
        return Ok(Some(tok));
    }

    if let Some(home) = home {
        if let Some(tok) = search_hf_cache_tokenizer(&home.join(".cache/huggingface/hub")) {
            return Ok(Some(tok));
        }
        if let Some(tok) = try_tokenizer_at(
            &home.join(".apr/tokenizers/qwen2/tokenizer.json"),
            " from APR cache",
        ) {
            return Ok(Some(tok));
        }
    }

    // #3881: this was `InvalidFormat`, whose Display hardcodes "Invalid APR
    // format: " and whose exit code is 4 — a judgement about the MODEL. Nothing
    // is wrong with the model: a companion file is absent. `MissingCompanionFile`
    // carries the message unprefixed and exits 3, the FileNotFound class. This
    // is the same correction `InvalidInput` already made one class over.
    Err(CliError::MissingCompanionFile(no_qwen_tokenizer_message(
        model_path,
    )))
}

/// The "no tokenizer" message for `model_path`, with every search location
/// spelled out as a concrete path.
///
/// This message used to print the literal text `{stem}.tokenizer.json` — the
/// format placeholder was written inside a plain string, so it was never
/// substituted and the user was shown a template instead of the filename `apr`
/// actually looked for. Naming the real paths is the difference between "go
/// find out what apr means by stem" and "create this file".
fn no_qwen_tokenizer_message(model_path: &Path) -> String {
    let dir = model_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| ".".to_string(), |p| p.display().to_string());
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("<model>");
    let home = dirs::home_dir().map_or_else(|| "~".to_string(), |h| h.display().to_string());

    format!(
        "No Qwen tokenizer found for {model}. Searched:\n\
         1. Pacha cache:       {dir}/{stem}.tokenizer.json\n\
         2. Model directory:   {dir}/tokenizer.json\n\
         3. HuggingFace cache: {home}/.cache/huggingface/hub/models--Qwen--*/snapshots/*/tokenizer.json\n\
         4. APR cache:         {home}/.apr/tokenizers/qwen2/tokenizer.json\n\n\
         To fix: Download a Qwen model with tokenizer:\n\
           apr pull hf://Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        model = model_path.display(),
    )
}

/// Check if text looks like the start of a new conversational turn.
fn looks_like_new_turn(text: &str) -> bool {
    text.starts_with("Suggest")
        || text.starts_with("What")
        || text.starts_with("How")
        || text.starts_with("Why")
        || text.starts_with("Can")
        || text.starts_with("Human:")
        || text.contains("<|im_start|>")
}

/// Clean ChatML markers and artifacts from model response (F-PIPE-166b).
fn clean_chat_response(raw: &str) -> String {
    let mut cleaned = raw.to_string();

    // Remove ChatML markers
    for marker in &[
        "<|im_start|>assistant\n",
        "<|im_start|>assistant",
        "<|im_end|>",
        "<|im_start|>",
        "<|endoftext|>",
    ] {
        cleaned = cleaned.replace(marker, "");
    }

    // F-PIPE-166b: Clean GPT-2/BPE tokenizer artifacts
    cleaned = cleaned.replace('\u{0120}', " ");
    cleaned = cleaned.replace('\u{010A}', "\n");
    cleaned = cleaned.replace("Ġ", " ");
    cleaned = cleaned.replace("Ċ", "\n");

    // VERBATIM (0.69.1 sweep, cop ruling): runs of `!`, `?`, `.` used to be capped at three here, which
    // rewrote the model's own output ("Wait...." -> "Wait..."), so chat and run disagreed and CRUX compared
    // chat against a reference that rewrites nothing. Only special tokens are removed.

    // WHITESPACE IS CONTENT (0.69.1 CRUX sweep, ctl-code-add RED in both thinking modes): a loop here
    // collapsed every run of spaces to one, so Python indentation came out as a single space while
    // llama.cpp kept four, and the whole reply was trim()med, which ate the FIRST line's indentation
    // too. Only the blank lines around the reply and its trailing whitespace are dropped.
    let trimmed = cleaned.trim_start_matches(['\n', '\r']).trim_end();

    // Stop at first line if the model started a new turn
    if let Some(first_newline) = trimmed.find('\n') {
        let first_line = trimmed[..first_newline].trim_end();
        let rest = trimmed[first_newline..].trim();
        if looks_like_new_turn(rest) {
            return first_line.to_string();
        }
    }

    trimmed.to_string()
}

/// Detect format from magic bytes (more reliable than extension). Pure, so not feature-gated: its caller
/// `format_from_leading_bytes` is compiled in every build (#4041).
fn detect_format_from_bytes(data: &[u8]) -> ModelFormat {
    if data.len() < 8 {
        return ModelFormat::Demo;
    }
    // APR v1: "APRN", APR v2: "APR2" or "APR\0"
    if &data[0..4] == b"APRN" || &data[0..4] == b"APR2" || &data[0..4] == b"APR\0" {
        return ModelFormat::Apr;
    }
    // GGUF: "GGUF"
    if &data[0..4] == b"GGUF" {
        return ModelFormat::Gguf;
    }
    // SafeTensors: first 8 bytes are header size (reasonable value)
    let header_size = u64::from_le_bytes(data[0..8].try_into().unwrap_or([0; 8]));
    if header_size > 0 && header_size < 100_000_000 {
        return ModelFormat::SafeTensors;
    }
    ModelFormat::Demo
}

/// #3990: does this model carry its OWN chat template, which `apr chat` renders in place of the
/// family detected from its name? Read from the GGUF header prefix, never a whole-file load.
fn declares_own_chat_template(path: &Path, format: ModelFormat) -> bool {
    format == ModelFormat::Gguf
        && super::model_header::gguf_header(path)
            .is_ok_and(|h| h.metadata.contains_key("tokenizer.chat_template"))
}

/// #3990: the banner's `Chat Template` value: the model's own template when it has one, else
/// the detected family, with the thinking mode that `--thinking` actually selects (absent = off,
/// production's default since #3801).
fn chat_template_banner(own: bool, family: &str, thinking: Option<bool>) -> String {
    let on = thinking == Some(true);
    if own {
        let mode = if on { "on" } else { "off" };
        format!("the model's own (tokenizer.chat_template), thinking {mode}")
    } else if on {
        family.replace("(thinking off)", "(thinking on)")
    } else {
        family.to_string()
    }
}

#[cfg(test)]
fn print_welcome_banner(path: &Path, config: &ChatConfig) {
    print_welcome_banner_for(path, detect_format(path), config);
}

/// The chat-template family the banner names, detected from the file name.
#[cfg(feature = "inference")]
fn banner_template_family(path: &Path) -> &'static str {
    // Detect chat template format from model name (Toyota Way: Visual Control)
    let model_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let template_format = detect_format_from_name(model_name);
    // #3801: ONE spelling of the name. This was a second copy of
    // `template_format_name`, and two copies of a match over an enum are how a
    // new variant gets handled in one place and not the other.
    crate::chat::realizar_chat::template_format_name(template_format)
}

/// #4972: without `inference` there is no template detector, and the session
/// refuses before its first turn.
#[cfg(not(feature = "inference"))]
fn banner_template_family(_path: &Path) -> &'static str {
    "none: this apr was built without the `inference` feature"
}

fn print_welcome_banner_for(path: &Path, format: ModelFormat, config: &ChatConfig) {
    let template_name = banner_template_family(path);

    match format {
        ModelFormat::Apr => {
            // Y13: Architecture detected from metadata, not hardcoded
            output::section("Model Chat (APR Format)");
            println!();
            println!(
                "{}",
                "Using APR v2 format with mmap (Native Library Mandate)".cyan()
            );
        }
        ModelFormat::Gguf => {
            // Y13/Y14: Architecture-agnostic GGUF support
            output::section("Model Chat (GGUF Format)");
            println!();
            println!(
                "{}",
                "Using GGUF format with realizar inference engine".cyan()
            );
        }
        ModelFormat::SafeTensors => {
            output::section("Model Chat (SafeTensors Format)");
            println!();
            println!(
                "{}",
                "Using SafeTensors with mmap (Native Library Mandate)".cyan()
            );
        }
        ModelFormat::ShardedSafeTensors => {
            output::section("Model Chat (Sharded SafeTensors)");
            println!();
            println!(
                "{}",
                "Using a sharded SafeTensors index (model.safetensors.index.json)".cyan()
            );
        }
        ModelFormat::Demo => {
            output::section("Chat Demo (Tiny Model)");
            println!();
            println!(
                "{}",
                "Note: Using tiny demo model. Pass .apr, .gguf, or .safetensors file for full model."
                    .yellow()
            );
        }
    }
    println!();
    output::kv("Model", path.display());
    // #3990: name what is RENDERED. A GGUF with its own template is rendered with it, so the
    // family guessed from the file name is only the fallback, and the mode is `--thinking`.
    let own = declares_own_chat_template(path, format);
    output::kv(
        "Chat Template",
        chat_template_banner(own, template_name, config.thinking),
    );
    output::kv("Temperature", config.temperature);
    output::kv("Top-P", config.top_p);
    output::kv("Max Tokens", config.max_tokens);

    if let Some(system) = &config.system {
        output::kv("System", system);
    }

    if config.inspect {
        println!();
        println!(
            "{}",
            "Inspection mode enabled - showing token probabilities".cyan()
        );
    }

    println!();
    println!("{}", "Commands:".white().bold());
    println!("  /quit     Exit the chat");
    println!("  /clear    Clear conversation history");
    println!("  /system   Set system prompt");
    println!("  /help     Show help");
    println!();
    println!("{}", "═".repeat(60));
    println!();
}

include!("chat_session.rs");
include!("chat_generate_session.rs");
include!("chat_04.rs");

/// #3794: the case table for `cuda_preload_allowed`.
#[cfg(test)]
mod pmat3794_chat_cuda_preload_gate {
    use super::{cuda_preload_allowed, ModelFormat};

    const FORMATS: &[(ModelFormat, &str)] = &[
        (
            ModelFormat::Gguf,
            "try_init_gguf_cuda — the format #3794 measured",
        ),
        (ModelFormat::Apr, "try_init_apr_cuda"),
        (ModelFormat::SafeTensors, "try_init_safetensors_cuda"),
    ];

    /// The defect: `apr chat --no-gpu` uploaded the weights anyway.
    #[test]
    fn force_cpu_preloads_no_accelerator_for_any_format() {
        let leaked: Vec<String> = FORMATS
            .iter()
            .filter(|(f, _)| cuda_preload_allowed(true, *f))
            .map(|(f, site)| format!("\n  - {f:?} ({site})"))
            .collect();
        assert!(
            leaked.is_empty(),
            "#3794 REGRESSION: --no-gpu / force_cpu would still initialise CUDA for \
             {} of {} formats, holding VRAM outside /tmp/apr-gpu.lock for a run that \
             asked for none (measured 4070 MiB peak before the fix):{}",
            leaked.len(),
            FORMATS.len(),
            leaked.join("")
        );
    }

    /// The over-correction: the fix must not disable the accelerator outright.
    #[test]
    fn without_force_cpu_the_accelerator_is_still_preloaded() {
        let blocked: Vec<String> = FORMATS
            .iter()
            .filter(|(f, _)| !cuda_preload_allowed(false, *f))
            .map(|(f, site)| format!("\n  - {f:?} ({site})"))
            .collect();
        assert!(
            blocked.is_empty(),
            "#3794 OVER-CORRECTION: the default (no --no-gpu) stopped pre-loading the \
             accelerator for {} of {} formats — the fix is to honour the flag, not to \
             remove the GPU path:{}",
            blocked.len(),
            FORMATS.len(),
            blocked.join("")
        );
    }
}

// #3881 — one unreadable HuggingFace cache entry ended the WHOLE tokenizer search.
//
// `search_hf_cache_tokenizer` opened each `models--Qwen*/snapshots` with
// `std::fs::read_dir(&snapshots_dir).ok()?`, and `?` on an `Option` returns from
// the FUNCTION, not the loop. So the first entry whose `snapshots/` could not be
// read ended the search and every later entry went unvisited.
//
// Measured on lambda: 20 `models--Qwen*` entries, 3 with an unreadable
// `snapshots/`, 12 carrying a `tokenizer.json` — and `read_dir` returned an
// unreadable one FIRST, so the search died on iteration 0 while the tokenizer
// for the model being loaded sat a few entries later. `apr chat` then exited 4
// reporting the MODEL as invalid.
//
// THE ANTI-VACUITY PROBLEM: `read_dir` order is arbitrary, so the search takes
// its entries as an ordered input (`search_hf_entries`, #7057) and the test
// passes the broken entry FIRST — constructible on every host.
#[cfg(test)]
mod hf_cache_search_survives_an_unreadable_entry_3881 {
    use super::{search_hf_cache_tokenizer, search_hf_entries};
    use std::fs;
    use std::path::Path;

    /// The smallest JSON `Qwen2BpeTokenizer::from_file` accepts.
    const MINIMAL_TOKENIZER: &str = r#"{"model":{"vocab":{"a":0,"b":1},"merges":[]}}"#;

    fn broken_entry(hub: &Path, name: &str) {
        // Present, matches `models--Qwen*`, and has NO readable `snapshots/`.
        fs::create_dir_all(hub.join(format!("models--Qwen--{name}"))).expect("mkdir broken");
    }

    fn good_entry(hub: &Path, name: &str) {
        let snap = hub
            .join(format!("models--Qwen--{name}"))
            .join("snapshots")
            .join("deadbeef");
        fs::create_dir_all(&snap).expect("mkdir good");
        fs::write(snap.join("tokenizer.json"), MINIMAL_TOKENIZER).expect("write tokenizer");
    }

    /// The order is an INPUT (#7057): the broken entry is placed first by
    /// construction, so this holds on every host and never depends on `read_dir`.
    #[test]
    fn a_broken_entry_before_a_good_one_does_not_end_the_search() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let hub = tmp.path();
        broken_entry(hub, "Broken-000");
        good_entry(hub, "Good-With-Tokenizer");
        let ordered = vec![
            hub.join("models--Qwen--Broken-000"),
            hub.join("models--Qwen--Good-With-Tokenizer"),
        ];
        assert!(
            search_hf_entries(ordered).is_some(),
            "FALSIFIED #3881: the search returned None although a readable tokenizer \
             exists — an unreadable entry visited first ended the whole search"
        );
    }

    /// Order-independent read_dir-level check: whatever order the host returns,
    /// the good entry is found.
    #[test]
    fn read_dir_wrapper_finds_the_good_entry_in_any_order() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let hub = tmp.path();
        for n in 0..8 {
            broken_entry(hub, &format!("Broken-{n:03}"));
        }
        good_entry(hub, "Good-With-Tokenizer");
        assert!(search_hf_cache_tokenizer(hub).is_some());
    }

    /// The negative control: with NO good entry the search must still return
    /// None. Without this, a fix that returned `Some` unconditionally would
    /// pass the test above.
    #[test]
    fn a_cache_with_no_tokenizer_still_returns_none() {
        let tmp = tempfile::tempdir().expect("tempdir");
        for n in 0..4 {
            broken_entry(tmp.path(), &format!("Broken-{n}"));
        }
        assert!(
            search_hf_cache_tokenizer(tmp.path()).is_none(),
            "a cache with no tokenizer must not report one"
        );
    }
}

/// #3911: `find_qwen_tokenizer` must consult the MODEL, not only the filesystem.
///
/// Hermetic on purpose — it writes a synthetic `.apr` carrying an embedded
/// vocabulary and merges, so it needs no downloaded model, no GPU and no network,
/// and it runs in CI where the real fixture (`qwen2.5-coder-1.5b-instruct-q4k.apr`)
/// does not exist.
#[cfg(test)]
mod embedded_tokenizer_tests {
    use super::*;
    use aprender::serialization::apr::AprWriter;
    use serde_json::json;
    use std::path::PathBuf;

    fn write_apr(dir: &std::path::Path, name: &str, vocab: &[&str], merges: &[&str]) -> PathBuf {
        let mut w = AprWriter::new();
        w.set_metadata("architecture", json!("qwen2"));
        if !vocab.is_empty() {
            w.set_metadata("tokenizer.vocabulary", json!(vocab));
        }
        if !merges.is_empty() {
            w.set_metadata("tokenizer.merges", json!(merges));
        }
        // A tensor, because an APR with none is a different kind of file.
        w.add_tensor_f32("token_embd.weight", vec![2, 2], &[0.0, 1.0, 2.0, 3.0]);
        let path = dir.join(name);
        w.write(&path).expect("synthetic apr writes");
        path
    }

    /// Id 0 is a SENTINEL no real Qwen vocabulary contains. That is what makes the
    /// assertion below able to fail: see the comment at its use.
    const SENTINEL: &str = "ZZ_EMBEDDED_FIXTURE_TOKEN";

    fn vocab_fixture() -> Vec<&'static str> {
        vec![
            SENTINEL,
            "a",
            "b",
            "ab",
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
        ]
    }

    /// THE GUARANTEE. A model with NO sibling tokenizer still resolves, because the
    /// tokenizer is inside it. Before #3911 this returned
    /// `MissingCompanionFile("No Qwen tokenizer found …")` for a model carrying one.
    #[test]
    fn an_apr_with_an_embedded_tokenizer_and_no_sibling_resolves() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = write_apr(dir.path(), "m.apr", &vocab_fixture(), &["a b"]);

        // ANTI-VACUITY: the pass must not be able to come from the sibling branch.
        // A fixture that has the file whose absence is the bug proves nothing.
        assert!(
            !dir.path().join("m.tokenizer.json").exists(),
            "the fixture must have NO sibling tokenizer"
        );
        assert!(
            !dir.path().join("tokenizer.json").exists(),
            "the fixture directory must have no bare tokenizer.json either"
        );

        let tok = find_qwen_tokenizer(&model)
            .expect("a model carrying vocab+merges must resolve without a sibling")
            .expect("must be Some");

        // THE DISCRIMINATOR, and the reason this assertion is not `is_some()`.
        //
        // `find_qwen_tokenizer` also searches two MACHINE-GLOBAL caches —
        // `~/.cache/huggingface/hub/models--Qwen--*/…` and
        // `~/.apr/tokenizers/qwen2/tokenizer.json`. On any box that ever pulled a
        // Qwen model those exist, so `is_some()` PASSES WITH THE EMBEDDED BRANCH
        // DELETED. Measured: the planted mutant passed 3/3 against `is_some()`.
        //
        // `vocab_size()` does NOT discriminate either, and that cost a second
        // round: it reports the CONFIG's `vocab_size` (151936 by default), not the
        // number of tokens loaded — so the fixture and a real cache report the same
        // number. The only thing that separates them is CONTENT.
        //
        // Id 0 of this fixture is a sentinel string no Qwen vocabulary contains, so
        // decoding it can only succeed if the embedded vocabulary was the one
        // loaded.
        assert_eq!(
            tok.decode(&[0]),
            SENTINEL,
            "id 0 must decode to this fixture's sentinel — anything else means a \
             machine-global Qwen cache answered and the embedded branch never ran"
        );
    }

    /// Vocabulary WITHOUT merges is a DECODE-ONLY tokenizer, and `chat` encodes.
    /// Half an answer must not be accepted as a whole one — the refusal still names
    /// what it searched.
    #[test]
    fn vocabulary_without_merges_is_not_accepted_as_a_tokenizer() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = write_apr(dir.path(), "m.apr", &vocab_fixture(), &[]);
        assert!(
            try_embedded_apr_tokenizer(&model).is_none(),
            "vocab alone cannot encode, so it must not satisfy the embedded branch"
        );
    }

    /// An `.apr` embedding nothing is "not mine", never an error from this helper —
    /// the caller still owns the refusal.
    #[test]
    fn an_apr_embedding_no_tokenizer_returns_none_rather_than_erroring() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = write_apr(dir.path(), "m.apr", &[], &[]);
        assert!(try_embedded_apr_tokenizer(&model).is_none());
    }
}

/// #3990: the welcome banner named the family guessed from the FILE NAME and "thinking off"
/// even when the model's own template was rendered with `--thinking on` (83's smoke on
/// c08437cdd: "Qwen3NoThink (thinking off)" above a reply that reasoned).
#[cfg(test)]
mod chat_template_banner_3990 {
    use super::*;

    #[test]
    fn the_banner_names_what_is_rendered_and_the_effective_mode_3990() {
        let family = "Qwen3NoThink (thinking off)";
        assert_eq!(
            chat_template_banner(true, family, Some(true)),
            "the model's own (tokenizer.chat_template), thinking on"
        );
        assert_eq!(
            chat_template_banner(true, family, None),
            "the model's own (tokenizer.chat_template), thinking off"
        );
        assert_eq!(
            chat_template_banner(true, family, Some(false)),
            "the model's own (tokenizer.chat_template), thinking off"
        );
        assert_eq!(
            chat_template_banner(false, family, Some(true)),
            "Qwen3NoThink (thinking on)"
        );
        assert_eq!(chat_template_banner(false, family, None), family);
    }

    /// REAL FILE: the Qwen3.5 GGUF from the smoke declares its own template; a path that is
    /// not a GGUF does not. SKIP by name when the file is absent.
    #[test]
    fn a_gguf_with_a_template_is_detected_from_its_header_3990() {
        let path = Path::new("/home/noah/models/Qwen3.5-0.8B-Q4_K_M.gguf");
        if !path.exists() {
            eprintln!(
                "SKIP: {} not on this host -- the header check did NOT run",
                path.display()
            );
            return;
        }
        assert!(declares_own_chat_template(path, ModelFormat::Gguf));
        assert!(
            !declares_own_chat_template(path, ModelFormat::Apr),
            "only a GGUF's header is consulted"
        );
        assert!(!declares_own_chat_template(
            Path::new("/nonexistent/x.gguf"),
            ModelFormat::Gguf
        ));
    }
}

#[cfg(all(test, feature = "inference"))]
#[path = "chat_control_marks_tests.rs"]
mod control_marks_tests;
