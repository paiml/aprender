//! Perplexity evaluation for GGUF, APR, and SafeTensors models.
//!
//! Implements spec H13: Perplexity evaluation on standard datasets.

use crate::error::{CliError, Result};
use colored::Colorize;
use std::path::Path;
use std::time::Instant;

use super::{get_eval_text, EvalConfig, EvalResult};

pub(crate) fn run_evaluation(path: &Path, config: &EvalConfig, json: bool) -> Result<EvalResult> {
    // Detect format
    let is_safetensors = path.extension().is_some_and(|e| e == "safetensors");
    let is_apr = path.extension().is_some_and(|e| e == "apr");
    let is_gguf = path.extension().is_some_and(|e| e == "gguf");

    // GH-242: All 3 formats supported via realizar inference engine
    if is_gguf {
        return run_gguf_evaluation(path, config, json);
    }
    if is_apr {
        return run_apr_evaluation(path, config, json);
    }
    if is_safetensors {
        return run_safetensors_evaluation(path, config, json);
    }

    Err(CliError::ValidationFailed(format!(
        "Unsupported format for eval: {}. Supported: .gguf, .apr, .safetensors",
        path.display()
    )))
}

/// PMAT-128: Run GGUF evaluation using realizar's inference engine
///
/// This fixes the F-EVAL bug where GGUF models showed PPL ~1000 due to
/// uninitialized weights. Now uses realizar's `OwnedQuantizedModel` which
/// properly loads GGUF weights.
#[cfg(feature = "inference")]
fn run_gguf_evaluation(path: &Path, config: &EvalConfig, json: bool) -> Result<EvalResult> {
    use realizar::gguf::{MappedGGUFModel, OwnedQuantizedModel};

    // GH-257: Progress to stderr when --json, so stdout is clean JSON
    macro_rules! progress {
        ($($arg:tt)*) => {
            if json { eprintln!($($arg)*); } else { println!($($arg)*); }
        };
    }

    progress!("{}", "Loading GGUF model (realizar)...".yellow());
    let start = Instant::now();

    // #9100: route qwen4exp split/single GGUFs through Qwen4SplitReader + Qwen4CpuRunner.
    if crate::commands::qwen4_run::is_qwen4_gguf_path(path) {
        return run_qwen4_evaluation(path, config, json, start);
    }

    // Load GGUF via mmap
    let mapped = MappedGGUFModel::from_path(path)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to load GGUF: {e}")))?;

    // #4270: a Qwen3.5 hybrid is scored by the one engine `apr run`/`chat`/`serve`
    // use (Session::score), never by the dense OwnedQuantizedModel, which has no
    // Gated DeltaNet layers to run it with.
    if realizar::gguf::hybrid_forward_handles(mapped.model.architecture().unwrap_or_default()) {
        return run_qwen35_session_evaluation(&mapped, config, json, start);
    }

    // Create quantized model
    let model = OwnedQuantizedModel::from_mapped(&mapped)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to parse GGUF: {e}")))?;

    let load_time = start.elapsed();
    progress!(
        "{} in {:.2}s ({} layers, vocab_size={})",
        "Model ready".green(),
        load_time.as_secs_f32(),
        model.config().num_layers,
        model.config().vocab_size
    );
    progress!();

    // Get evaluation text
    let eval_text = get_eval_text(config)?;
    progress!(
        "{}",
        format!("Evaluating on {} characters...", eval_text.len()).yellow()
    );

    // Tokenize using GGUF's embedded tokenizer
    let tokens = mapped
        .model
        .encode(&eval_text)
        .ok_or_else(|| CliError::ValidationFailed("GGUF model has no tokenizer".to_string()))?;

    // Limit tokens
    let tokens: Vec<u32> = if tokens.len() > config.max_tokens {
        tokens[..config.max_tokens].to_vec()
    } else {
        tokens
    };

    if tokens.len() < 2 {
        return Err(CliError::ValidationFailed(
            "Need at least 2 tokens for perplexity calculation".to_string(),
        ));
    }

    progress!(
        "{}",
        format!("Calculating perplexity on {} tokens...", tokens.len()).yellow()
    );

    // Calculate perplexity using realizar's forward pass
    let eval_start = Instant::now();
    let (perplexity, cross_entropy) = super::calculate_gguf_perplexity(&model, &tokens)?;
    let eval_time = eval_start.elapsed();

    let passed = perplexity <= config.threshold;

    Ok(EvalResult {
        perplexity,
        cross_entropy,
        tokens_evaluated: tokens.len(),
        eval_time_secs: eval_time.as_secs_f32(),
        passed,
        threshold: config.threshold,
    })
}

/// Q4-VERB-04: Pure device policy for hybrid perplexity evaluation (`!cuda_compiled`).
#[cfg_attr(not(feature = "inference"), allow(dead_code))]
pub(crate) const fn eval_session_force_cpu_for(cuda_compiled: bool) -> bool {
    !cuda_compiled
}

/// Q4-VERB-04: Default hybrid perplexity `force_cpu` flag for the current build features.
#[cfg_attr(not(feature = "inference"), allow(dead_code))]
pub(crate) const fn eval_session_force_cpu() -> bool {
    eval_session_force_cpu_for(cfg!(feature = "cuda"))
}

/// Q4-VERB-04: Invoke a session loader with the build's `eval_session_force_cpu()` policy
/// and map loader errors into `CliError::ValidationFailed`.
#[cfg_attr(not(feature = "inference"), allow(dead_code))]
pub(crate) fn load_qwen35_session_with<M, S, E: std::fmt::Display>(
    mapped: M,
    load: impl FnOnce(M, bool) -> std::result::Result<S, E>,
) -> Result<S> {
    load(mapped, eval_session_force_cpu())
        .map_err(|e| CliError::ValidationFailed(format!("Qwen3.5 hybrid: {e}")))
}

#[cfg(feature = "inference")]
pub(crate) trait Qwen35EvalSession {
    fn notices(&self) -> &[String];
    fn on_gpu(&self) -> bool;
    fn score_tokens(&mut self, tokens: &[u32]) -> Result<(f32, f32)>;
}

#[cfg(feature = "inference")]
impl Qwen35EvalSession for realizar::gguf::qwen35_session::Qwen35Session {
    fn notices(&self) -> &[String] {
        self.notices()
    }
    fn on_gpu(&self) -> bool {
        self.on_gpu()
    }
    fn score_tokens(&mut self, tokens: &[u32]) -> Result<(f32, f32)> {
        super::session_perplexity(self, tokens)
    }
}

/// #4270 / Q4-VERB-04: perplexity of a Qwen3.5 hybrid GGUF through `Qwen35Session::score`.
#[cfg(feature = "inference")]
pub(crate) fn run_qwen35_session_evaluation(
    mapped: &realizar::gguf::MappedGGUFModel,
    config: &EvalConfig,
    json: bool,
    start: Instant,
) -> Result<EvalResult> {
    run_qwen35_session_evaluation_with(
        mapped,
        config,
        json,
        start,
        realizar::gguf::qwen35_session::Qwen35Session::load,
    )
}

#[cfg(feature = "inference")]
pub(crate) fn run_qwen35_session_evaluation_with<S: Qwen35EvalSession, E: std::fmt::Display>(
    mapped: &realizar::gguf::MappedGGUFModel,
    config: &EvalConfig,
    json: bool,
    start: Instant,
    load: impl FnOnce(&realizar::gguf::MappedGGUFModel, bool) -> std::result::Result<S, E>,
) -> Result<EvalResult> {
    let say = |m: &str| {
        if json {
            eprintln!("{m}")
        } else {
            println!("{m}")
        }
    };
    let mut session = load_qwen35_session_with(mapped, load)?;
    for notice in session.notices() {
        say(notice);
    }
    say(&format!(
        "{} in {:.2}s (qwen35 session, on_gpu={})",
        "Model ready".green(),
        start.elapsed().as_secs_f32(),
        session.on_gpu()
    ));

    let eval_text = get_eval_text(config)?;
    let tokens = mapped
        .model
        .encode(&eval_text)
        .ok_or_else(|| CliError::ValidationFailed("GGUF model has no tokenizer".to_string()))?;
    let tokens: Vec<u32> = tokens.into_iter().take(config.max_tokens).collect();
    if tokens.len() < 2 {
        return Err(CliError::ValidationFailed(
            "Need at least 2 tokens for perplexity calculation".to_string(),
        ));
    }
    say(
        &format!("Calculating perplexity on {} tokens...", tokens.len())
            .yellow()
            .to_string(),
    );

    let eval_start = Instant::now();
    let (perplexity, cross_entropy) = session.score_tokens(&tokens)?;
    let eval_time = eval_start.elapsed();
    Ok(EvalResult {
        perplexity,
        cross_entropy,
        tokens_evaluated: tokens.len(),
        eval_time_secs: eval_time.as_secs_f32(),
        passed: perplexity <= config.threshold,
        threshold: config.threshold,
    })
}

/// #9100: perplexity of a `qwen4exp` split/single GGUF via `Qwen4SplitReader` + `Qwen4CpuRunner`.
#[cfg(feature = "inference")]
fn run_qwen4_evaluation(
    path: &Path,
    config: &EvalConfig,
    json: bool,
    start: Instant,
) -> Result<EvalResult> {
    use realizar::qwen4_p1_state::MVP1_STATE_MAX_CTX;
    let say = |m: &str| {
        if json {
            eprintln!("{m}")
        } else {
            println!("{m}")
        }
    };
    let mut session = crate::commands::qwen4_run::Qwen4CpuSession::open(path)?;
    say(&format!(
        "{} in {:.2}s (qwen4exp CPU split-GGUF, {} layers, vocab_size={})",
        "Model ready".green(),
        start.elapsed().as_secs_f32(),
        session.num_layers(),
        session.vocab_size()
    ));
    let eval_text = get_eval_text(config)?;
    let max_n = config.max_tokens.min(MVP1_STATE_MAX_CTX);
    let tokens: Vec<u32> = session
        .encode(&eval_text)?
        .into_iter()
        .take(max_n)
        .collect();
    say(
        &format!("Calculating perplexity on {} tokens...", tokens.len())
            .yellow()
            .to_string(),
    );
    let eval_start = Instant::now();
    let (perplexity, cross_entropy) = session.score_perplexity(&tokens)?;
    Ok(EvalResult {
        perplexity,
        cross_entropy,
        tokens_evaluated: tokens.len(),
        eval_time_secs: eval_start.elapsed().as_secs_f32(),
        passed: perplexity <= config.threshold,
        threshold: config.threshold,
    })
}

/// PMAT-128: Fallback for non-inference builds
#[cfg(not(feature = "inference"))]
fn run_gguf_evaluation(_path: &Path, _config: &EvalConfig, _json: bool) -> Result<EvalResult> {
    Err(CliError::ValidationFailed(
        "Evaluation requires 'inference' feature. Rebuild with: \
         cargo install --path crates/apr-cli --features inference"
            .to_string(),
    ))
}

/// GH-242: APR evaluation using realizar's AprTransformer
#[cfg(feature = "inference")]
fn run_apr_evaluation(path: &Path, config: &EvalConfig, json: bool) -> Result<EvalResult> {
    use realizar::apr_transformer::{AprKVCache, AprTransformer};

    macro_rules! progress {
        ($($arg:tt)*) => {
            if json { eprintln!($($arg)*); } else { println!($($arg)*); }
        };
    }

    progress!("{}", "Loading APR model (realizar)...".yellow());
    let start = Instant::now();

    let transformer = AprTransformer::from_apr_file(path)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to load APR: {e}")))?;

    let load_time = start.elapsed();
    progress!(
        "{} in {:.2}s ({} layers, vocab_size={})",
        "Model ready".green(),
        load_time.as_secs_f32(),
        transformer.config.num_layers,
        transformer.config.vocab_size
    );
    progress!();

    let eval_text = get_eval_text(config)?;
    let tokens = super::tokenize_for_eval(path, &eval_text)?;
    let tokens: Vec<u32> = if tokens.len() > config.max_tokens {
        tokens[..config.max_tokens].to_vec()
    } else {
        tokens
    };
    super::validate_token_count(&tokens)?;

    progress!(
        "{}",
        format!("Calculating perplexity on {} tokens...", tokens.len()).yellow()
    );

    let eval_start = Instant::now();
    let vocab_size = transformer.config.vocab_size;
    let mut cache = AprKVCache::new(&transformer.config);
    let (perplexity, cross_entropy) =
        super::calculate_apr_perplexity(&transformer, &mut cache, &tokens, vocab_size)?;
    let eval_time = eval_start.elapsed();

    let passed = perplexity <= config.threshold;
    Ok(EvalResult {
        perplexity,
        cross_entropy,
        tokens_evaluated: tokens.len(),
        eval_time_secs: eval_time.as_secs_f32(),
        passed,
        threshold: config.threshold,
    })
}

#[cfg(not(feature = "inference"))]
fn run_apr_evaluation(_path: &Path, _config: &EvalConfig, _json: bool) -> Result<EvalResult> {
    Err(CliError::ValidationFailed(
        "Evaluation requires 'inference' feature. Rebuild with: \
         cargo install --path crates/apr-cli --features inference"
            .to_string(),
    ))
}

/// GH-242: SafeTensors evaluation using realizar's SafeTensors->AprTransformer path
#[cfg(feature = "inference")]
fn run_safetensors_evaluation(path: &Path, config: &EvalConfig, json: bool) -> Result<EvalResult> {
    use realizar::apr_transformer::AprKVCache;
    use realizar::safetensors_infer::SafetensorsToAprConverter;

    macro_rules! progress {
        ($($arg:tt)*) => {
            if json { eprintln!($($arg)*); } else { println!($($arg)*); }
        };
    }

    progress!("{}", "Loading SafeTensors model (realizar)...".yellow());
    let start = Instant::now();

    let transformer = SafetensorsToAprConverter::convert(path)
        .map_err(|e| CliError::ValidationFailed(format!("Failed to load SafeTensors: {e}")))?;

    let load_time = start.elapsed();
    progress!(
        "{} in {:.2}s ({} layers, vocab_size={})",
        "Model ready".green(),
        load_time.as_secs_f32(),
        transformer.config.num_layers,
        transformer.config.vocab_size
    );
    progress!();

    let eval_text = get_eval_text(config)?;
    let tokens = super::tokenize_for_eval(path, &eval_text)?;
    let tokens: Vec<u32> = if tokens.len() > config.max_tokens {
        tokens[..config.max_tokens].to_vec()
    } else {
        tokens
    };
    super::validate_token_count(&tokens)?;

    progress!(
        "{}",
        format!("Calculating perplexity on {} tokens...", tokens.len()).yellow()
    );

    let eval_start = Instant::now();
    let vocab_size = transformer.config.vocab_size;
    let mut cache = AprKVCache::new(&transformer.config);
    let (perplexity, cross_entropy) =
        super::calculate_apr_perplexity(&transformer, &mut cache, &tokens, vocab_size)?;
    let eval_time = eval_start.elapsed();

    let passed = perplexity <= config.threshold;
    Ok(EvalResult {
        perplexity,
        cross_entropy,
        tokens_evaluated: tokens.len(),
        eval_time_secs: eval_time.as_secs_f32(),
        passed,
        threshold: config.threshold,
    })
}

#[cfg(not(feature = "inference"))]
fn run_safetensors_evaluation(
    _path: &Path,
    _config: &EvalConfig,
    _json: bool,
) -> Result<EvalResult> {
    Err(CliError::ValidationFailed(
        "Evaluation requires 'inference' feature. Rebuild with: \
         cargo install --path crates/apr-cli --features inference"
            .to_string(),
    ))
}

#[cfg(all(test, feature = "inference"))]
#[path = "perplexity_qwen35_tests.rs"]
mod qwen35_tests;

#[cfg(test)]
#[path = "perplexity_device_tests.rs"]
mod device_tests;
