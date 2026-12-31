//! QWEN4-001 Q4-CLI (#8079): `apr run` and `apr qa` CPU wiring for `qwen4exp` split-GGUF models.
#[cfg(feature = "inference")]
use crate::error::{CliError, Result};
#[cfg(feature = "inference")]
use std::path::Path;

#[cfg(feature = "inference")]
pub(crate) fn is_qwen4_gguf_arch(arch: &str) -> bool {
    realizar::gguf::qwen4exp_load::is_qwen4_gguf_arch(arch)
}

#[cfg(feature = "inference")]
pub(crate) fn is_qwen4_gguf_path(path: &Path) -> bool {
    super::model_header::gguf_arch_and_tensors(path).is_some_and(|(a, _)| is_qwen4_gguf_arch(&a))
}

/// Default CLI context length for `qwen4exp` sessions (lifts MVP-1 2048 cap to > 2048; FUJ-01).
#[cfg(feature = "inference")]
pub(crate) const QWEN4_DEFAULT_CLI_CTX: usize = 4096;

/// Is `--backend wgpu` asked for, and not taken back by `--no-gpu`? A forced accelerator is CUDA
/// for a Qwen4 file, so `apr run` and `apr chat` refuse this by name (#8079).
#[cfg(feature = "inference")]
pub(crate) fn wgpu_asked(accel_forced: bool, backend: Option<&str>) -> bool {
    accel_forced && backend == Some("wgpu")
}

/// Resolve and validate `qwen4exp` context length within `1..=QWEN4_MAX_CTX_32K`.
#[cfg(feature = "inference")]
pub(crate) fn resolve_qwen4_ctx(requested: Option<usize>, meta_ctx: Option<u64>) -> Result<usize> {
    use realizar::qwen4_p1_state::QWEN4_MAX_CTX_32K;
    let ctx = match requested {
        Some(c) => c,
        None => meta_ctx
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .map_or(QWEN4_DEFAULT_CLI_CTX, |v| v.min(QWEN4_DEFAULT_CLI_CTX)),
    };
    if ctx == 0 || ctx > QWEN4_MAX_CTX_32K {
        return Err(CliError::ValidationFailed(format!(
            "Qwen4 max_ctx {ctx} out of range 1..={QWEN4_MAX_CTX_32K}"
        )));
    }
    Ok(ctx)
}

/// Collects valid in-vocab stop tokens for `qwen4exp` (`tokenizer.ggml.eos_token_id` and `qwen4exp.ple.eos_token_id`).
/// Fails closed if `qwen4exp.ple.eos_token_id` is present with a non-integer type or out-of-vocab ID.
#[cfg(feature = "inference")]
#[rustfmt::skip]
pub(crate) fn qwen4_stop_tokens(gguf: &realizar::gguf::GGUFModel, n_vocab: u32) -> Result<Vec<u32>> {
    use realizar::gguf::GGUFValue;
    let mut stops = Vec::with_capacity(2);
    if let Some(e) = gguf.eos_token_id().filter(|&e| e < n_vocab) { stops.push(e); }
    if let Some(raw) = gguf.metadata.get("qwen4exp.ple.eos_token_id") {
        let e = match raw {
            GGUFValue::UInt32(v) => Ok(*v),
            GGUFValue::UInt64(v) => u32::try_from(*v).map_err(|_| ()),
            GGUFValue::Int32(v) => u32::try_from(*v).map_err(|_| ()),
            GGUFValue::Int64(v) => u32::try_from(*v).map_err(|_| ()),
            _ => Err(()),
        }
        .ok()
        .filter(|&e| e < n_vocab)
        .ok_or_else(|| CliError::ValidationFailed(format!("invalid qwen4exp.ple.eos_token_id for n_vocab={n_vocab}")))?;
        if !stops.contains(&e) { stops.push(e); }
    }
    // The other end marks count too: an answer that ends on one must not run on (#8079).
    for (id, piece) in (0..n_vocab).zip(gguf.vocabulary().unwrap_or_default()) {
        if realizar::chat_template::EOG_MARKERS.contains(&piece.as_str()) && !stops.contains(&id) { stops.push(id); }
    }
    Ok(stops)
}

/// How a decode picks each token (#8079). The default is greedy.
#[cfg(feature = "inference")]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Qwen4Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: Option<f32>,
    pub seed: u64,
}

/// The first `apr run` option this decoder has not built, or a sampling value out of range:
/// refused by name, never dropped (#8079).
#[cfg(feature = "inference")]
pub(crate) fn refuse_unbuilt_options(o: &crate::commands::run::RunOptions) -> Result<()> {
    // Every option is named: a new field of `RunOptions` does not compile until somebody decides
    // here that this decoder obeys it or refuses it by name. Never add `..`.
    let crate::commands::run::RunOptions {
        // Obeyed: the prompt, its format and the budget.
        input: _,
        prompt: _,
        chat_template: _,
        thinking: _,
        max_tokens: _,
        // Obeyed: where it runs and how it is loaded. A forced accelerator is CUDA.
        no_gpu: _,
        accel_forced,
        offline: _,
        force: _,
        // Obeyed: what is printed.
        stream: _,
        benchmark: _,
        verbose: _,
        profile: _,
        // Obeyed: how a token is picked.
        temperature,
        top_k: _,
        top_p,
        seed: _,
        // Refused below, at a value that asks for something this decoder does not do.
        output_format,
        repeat_penalty,
        repeat_last_n,
        split_prompt,
        language,
        task,
        revalidate,
        backend,
        logprobs_top_k,
        constraint,
        trace,
        trace_level,
        trace_steps,
        trace_verbose,
        trace_output,
    } = o;
    let out_of_range = |why: &str| Err(CliError::InvalidInput(format!("{why} (#8079)")));
    if !temperature.is_finite() || *temperature < 0.0 {
        return out_of_range("--temperature must be 0 or more");
    }
    if top_p.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
        return out_of_range("--top-p must be between 0 and 1");
    }
    let not_built =
        |flag: &str| format!("{flag} is not built for qwen4exp yet: refused, not ignored (#8079)");
    let constraints = [
        (&constraint.json_schema, "--json-schema"),
        (&constraint.grammar, "--grammar"),
    ];
    if let Some((_, flag)) = constraints.iter().find(|(given, _)| given.is_some()) {
        return Err(CliError::ConstraintRefused(
            crate::error::ConstraintRefusal {
                kind: "SchemaUnsupportedPath",
                message: format!("SchemaUnsupportedPath: {}", not_built(flag)),
                removed_by: None,
                finish_reason: None,
            },
        ));
    }
    // A basic trace records nothing for this decoder; the other levels print their estimates,
    // and without `--trace` a level prints nothing.
    let chrome = *trace && trace_level == "chrome";
    let level_alone = !*trace && !matches!(trace_level.as_str(), "basic" | "none");
    let unbuilt = [
        (*logprobs_top_k > 0, "--logprobs"),
        (
            *repeat_penalty != 1.0 && *repeat_last_n > 0,
            "--repeat-penalty",
        ),
        (*split_prompt, "--split-prompt"),
        (*revalidate, "--revalidate"),
        (
            wgpu_asked(*accel_forced, backend.as_deref()),
            "--backend wgpu",
        ),
        (language.is_some(), "--language"),
        (task.is_some(), "--task"),
        (output_format == "srt", "--format srt"),
        (output_format == "vtt", "--format vtt"),
        (trace_steps.is_some(), "--trace-steps"),
        (*trace_verbose, "--trace-verbose"),
        (trace_output.is_some() && !chrome, "--trace-output"),
        (*trace && trace_level == "basic", "--trace"),
        (level_alone, "--trace-level without --trace"),
    ];
    match unbuilt.iter().find(|(set, _)| *set) {
        Some((_, flag)) => Err(CliError::InvalidInput(not_built(flag))),
        None => Ok(()),
    }
}

#[cfg(feature = "inference")]
pub(crate) struct Qwen4CpuSession {
    runner: realizar::qwen4_cpu_runner::Qwen4CpuRunner,
    gguf: realizar::gguf::GGUFModel,
    n_vocab: u32,
    max_ctx: usize,
    /// How the next decode picks its tokens.
    pub(crate) sampling: Qwen4Sampling,
}

#[cfg(feature = "inference")]
impl Qwen4CpuSession {
    /// The control marks of the loaded file.
    pub(crate) fn control_marks(&self) -> realizar::control_marks::ControlMarks {
        realizar::control_marks::ControlMarks::from_gguf(&self.gguf)
    }

    pub(crate) fn open(path: &Path) -> Result<Self> {
        Self::open_with_ctx(path, QWEN4_DEFAULT_CLI_CTX)
    }

    fn from_runner(
        runner: realizar::qwen4_cpu_runner::Qwen4CpuRunner,
        max_ctx: usize,
    ) -> Result<Self> {
        use realizar::gguf::{GGUFHeader, GGUFModel, GGUF_MAGIC};
        let n_vocab = u32::try_from(runner.config().meta.n_vocab)
            .map_err(|_| CliError::ValidationFailed("Qwen4 n_vocab overflows u32".into()))?;
        let gguf = GGUFModel {
            header: GGUFHeader {
                magic: GGUF_MAGIC,
                version: 3,
                tensor_count: 0,
                metadata_count: 0,
            },
            metadata: runner.reader().metadata().clone(),
            tensors: Vec::new(),
            tensor_data_start: 0,
        };
        Ok(Self {
            runner,
            gguf,
            n_vocab,
            max_ctx,
            sampling: Qwen4Sampling::default(),
        })
    }

    /// Open a split or single-file `qwen4exp` GGUF via `Qwen4SplitReader::open_from_shard`
    /// with validated `max_ctx` up to `QWEN4_MAX_CTX_32K` (32,768).
    pub(crate) fn open_with_ctx(path: &Path, max_ctx: usize) -> Result<Self> {
        let max_ctx = resolve_qwen4_ctx(Some(max_ctx), None)?;
        let runner = realizar::qwen4_cpu_runner::Qwen4CpuRunner::open_32k(path, max_ctx)
            .map_err(|e| CliError::ValidationFailed(format!("Qwen4 CPU load failed: {e}")))?;
        Self::from_runner(runner, max_ctx)
    }

    /// Open a split or single-file `qwen4exp` GGUF with CUDA QSA acceleration (#8079).
    #[cfg(feature = "cuda")]
    pub(crate) fn open_with_cuda(path: &Path, max_ctx: usize, device_ordinal: i32) -> Result<Self> {
        let max_ctx = resolve_qwen4_ctx(Some(max_ctx), None)?;
        let runner = realizar::qwen4_cpu_runner::Qwen4CpuRunner::open_32k_cuda(
            path,
            max_ctx,
            device_ordinal,
        )
        .map_err(|e| CliError::ValidationFailed(format!("Qwen4 CUDA load failed: {e}")))?;
        Self::from_runner(runner, max_ctx)
    }

    pub(crate) fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// The text this file is sent for one prompt, by the rule of every GGUF route (#8079).
    #[rustfmt::skip]
    pub(crate) fn prompt_text(&self, path: &Path, prompt: &str, chat: bool, thinking: Option<bool>) -> Result<String> {
        if prompt.is_empty() { return Err(CliError::ValidationFailed("Qwen4 prompt must not be empty".into())); }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        realizar::infer::gguf_message_prompt_text(&self.gguf, name, prompt, chat, thinking).map_err(crate::commands::run::inference_error)
    }

    /// The text this file is sent for a conversation (#8079): every message, through its template.
    /// No file name: it only chooses a built-in format, and Qwen4 has none.
    #[rustfmt::skip]
    pub(crate) fn chat_text(&self, messages: &[realizar::chat_template::ChatMessage], thinking: Option<bool>) -> Result<String> {
        realizar::infer::gguf_chat_text(&self.gguf, "", messages, thinking).map_err(crate::commands::run::inference_error)
    }

    /// Why a decode ended. The loop stops short of its budget only at an end mark.
    pub(crate) fn finish_reason(
        &self,
        generated: usize,
        max_tokens: usize,
        prompt_n: usize,
    ) -> &'static str {
        if generated < max_tokens.min(self.max_ctx.saturating_sub(prompt_n)) {
            "stop"
        } else {
            "length"
        }
    }

    pub(crate) fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.gguf
            .encode(text)
            .filter(|ts| !ts.is_empty() && ts.iter().all(|&t| t < self.n_vocab))
            .ok_or_else(|| CliError::ValidationFailed("Qwen4 tokenizer encode failed".into()))
    }

    pub(crate) fn num_layers(&self) -> u64 {
        self.runner.config().meta.n_layer
    }
    pub(crate) fn vocab_size(&self) -> u32 {
        self.n_vocab
    }

    pub(crate) fn score_perplexity(&mut self, tokens: &[u32]) -> Result<(f32, f32)> {
        if tokens.len() < 2 {
            return Err(CliError::ValidationFailed("Need at least 2 tokens".into()));
        }
        self.runner
            .reset_checked()
            .map_err(|e| CliError::ValidationFailed(format!("Qwen4 reset failed: {e}")))?;
        let mut total_lp = 0.0f64;
        for w in tokens.windows(2) {
            let logits = self
                .runner
                .forward_token(w[0])
                .map_err(|e| CliError::ValidationFailed(format!("Qwen4 forward failed: {e}")))?;
            let target = *logits
                .get(w[1] as usize)
                .ok_or_else(|| CliError::ValidationFailed("target token out of vocab".into()))?;
            let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let lse = logits
                .iter()
                .map(|&l| f64::from(l - max).exp())
                .sum::<f64>()
                .ln()
                + f64::from(max);
            total_lp += f64::from(target) - lse;
        }
        let ce = (-total_lp / (tokens.len() - 1) as f64) as f32;
        Ok((ce.exp(), ce))
    }

    pub(crate) fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, String, usize, f64)> {
        self.generate_streaming(prompt, max_tokens, None)
    }

    /// FUJ-04: Generate, streaming NDJSON token events live to `stream_out` when `Some`.
    #[rustfmt::skip]
    pub(crate) fn generate_streaming(
        &mut self, prompt: &str, max_tokens: usize, mut stream_out: Option<&mut dyn std::io::Write>,
    ) -> Result<(Vec<u32>, String, usize, f64)> {
        let mut idx = 0u32;
        crate::commands::qwen4_bench_metrics::set_qwen4_streamed_live(false);
        let (generated, m) = self.generate_timed_streaming(prompt, max_tokens, |tok, piece| {
            if let Some(w) = stream_out.as_deref_mut() {
                let evt = serde_json::json!({"event": "token", "index": idx, "token_id": tok, "text": piece});
                let _ = writeln!(w, "{}", serde_json::to_string(&evt).unwrap_or_default());
                let _ = w.flush(); idx += 1;
            }
        })?;
        crate::commands::qwen4_bench_metrics::set_qwen4_streamed_live(stream_out.is_some());
        let text = self.gguf.decode(&generated);
        Ok(crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics::summarize_generation(generated, text, m))
    }

    /// Q4-VERB-05 / FUJ-01 / FUJ-04: Generate with real per-token callback streaming and split `pp`/`tg` timing.
    #[rustfmt::skip]
    pub(crate) fn generate_timed_streaming<C: FnMut(u32, &str)>(
        &mut self, prompt: &str, max_tokens: usize, mut on_token: C,
    ) -> Result<(Vec<u32>, crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics)> {
        if prompt.is_empty() { return Err(CliError::ValidationFailed("Qwen4 prompt must not be empty".into())); }
        let prompt_tokens = self.gguf.encode(prompt).filter(|ts| !ts.is_empty() && ts.iter().all(|&t| t < self.n_vocab))
            .ok_or_else(|| CliError::ValidationFailed("Qwen4 tokenizer failed to encode prompt (missing tokenizer or token out of vocab)".into()))?;
        if prompt_tokens.len() >= self.max_ctx {
            return Err(CliError::ValidationFailed(format!("Qwen4 prompt length {} >= max context {}", prompt_tokens.len(), self.max_ctx)));
        }
        let (stops, budget) = (qwen4_stop_tokens(&self.gguf, self.n_vocab)?, max_tokens.min(self.max_ctx - prompt_tokens.len()));
        self.runner
            .reset_checked()
            .map_err(|e| CliError::ValidationFailed(format!("Qwen4 reset failed: {e}")))?;
        let Qwen4Sampling { temperature, top_k, top_p, seed } = self.sampling;
        let (greedy, mut rng) = (realizar::sampling::is_greedy(temperature, top_k), realizar::sampling::seeded_rng(seed));
        let pick = |logits: &[f32]| if greedy { crate::commands::qwen4_bench_metrics::greedy_argmax(logits) } else { realizar::sampling::draw_seeded(logits, temperature, top_k, top_p.unwrap_or(1.0), &mut rng) };
        let (runner, mut decoder, mut emitted, mut pending) = (&mut self.runner, realizar::gguf::stream_decode::StreamDecoder::new(&self.gguf), 0usize, Vec::<(u32, String)>::new());
        let (gen, m) = crate::commands::qwen4_bench_metrics::run_timed_phases_streaming_stops(&prompt_tokens, budget, &stops, |tok| {
            runner.forward_token(tok).map_err(|e| CliError::ValidationFailed(format!("Qwen4 forward failed: {e}")))
        }, |tok, is_final| {
            let full = decoder.push(tok);
            let delta = crate::commands::qwen4_bench_metrics::utf8_stream_delta(full, &mut emitted, is_final);
            if !is_final && emitted < full.len() { pending.push((tok, delta.to_string())); }
            else { for (p, s) in pending.drain(..) { on_token(p, &s); } on_token(tok, delta); }
        }, pick)?;
        if let Some((last, head)) = pending.pop() {
            for (p, s) in pending.drain(..) { on_token(p, &s); }
            on_token(last, &format!("{head}{}", crate::commands::qwen4_bench_metrics::utf8_stream_delta(decoder.as_str(), &mut emitted, true)));
        }
        crate::commands::qwen4_bench_metrics::set_last_qwen4_metrics(Some(m));
        Ok((gen, m))
    }

    /// Q4-VERB-05: Generate greedily while timing prefill (`pp`) and decode (`tg`) separately.
    #[rustfmt::skip]
    pub(crate) fn generate_timed(&mut self, prompt: &str, max_tokens: usize) -> Result<(Vec<u32>, crate::commands::qwen4_bench_metrics::Qwen4BenchMetrics)> {
        self.generate_timed_streaming(prompt, max_tokens, |_, _| {})
    }
}

#[cfg(feature = "inference")]
pub(crate) fn format_qwen4_gpu_fallback_msg(
    use_gpu: bool,
    engaged: bool,
    first_fb: Option<(&str, u32)>,
) -> Option<String> {
    if !use_gpu || engaged {
        return None;
    }
    Some(match first_fb {
        Some((name, qtype)) => {
            format!("[qwen4-gpu] CPU fallback tensor: {name} (gguf qtype={qtype})")
        }
        None => "[qwen4-gpu] CPU fallback occurred (unattributed)".to_string(),
    })
}

#[cfg(feature = "inference")] #[rustfmt::skip]
pub(crate) fn finalize_qwen4_run_to<W: std::io::Write>(run: (Vec<u32>, String, usize, f64), use_gpu: bool, engaged: bool, first_fallback: Option<(&str, u32)>, err: &mut W) -> (Vec<u32>, String, usize, f64, bool) {
    if let Some(msg) = format_qwen4_gpu_fallback_msg(use_gpu, engaged, first_fallback) {
        let _ = writeln!(err, "{msg}");
    }
    (run.0, run.1, run.2, run.3, engaged)
}

#[cfg(feature = "inference")]
pub(crate) type Qwen4Run = (Vec<u32>, String, usize, f64, bool);

#[cfg(feature = "inference")] #[rustfmt::skip]
pub(crate) fn open_for_run(path: &Path, use_gpu: bool) -> Result<Qwen4CpuSession> {
    if use_gpu {
        #[cfg(feature = "cuda")] { Qwen4CpuSession::open_with_cuda(path, 2048, 0) }
        #[cfg(not(feature = "cuda"))] { Err(CliError::InferenceFailed("No CUDA forward for architecture 'qwen4exp' in this build (#8079); rebuild with --features cuda or re-run without --gpu.".into())) }
    } else { Qwen4CpuSession::open(path) }
}

#[cfg(feature = "inference")] #[rustfmt::skip]
pub(crate) fn decode_for_run(sess: &mut Qwen4CpuSession, prompt: &str, max_tokens: usize, stream: bool, use_gpu: bool) -> Result<Qwen4Run> {
    let run = if stream {
        let mut out = std::io::stdout().lock();
        sess.generate_streaming(prompt, max_tokens, Some(&mut out))?
    } else {
        sess.generate_streaming(prompt, max_tokens, None)?
    };
    Ok(finalize_qwen4_run_to(run, use_gpu, sess.runner.gpu_fully_engaged(), sess.runner.first_cpu_fallback(), &mut std::io::stderr()))
}

#[cfg(feature = "inference")] #[rustfmt::skip]
pub(crate) fn run_qwen4_gguf_streaming(path: &Path, prompt: &str, max_tokens: usize, stream: bool, use_gpu: bool) -> Result<Qwen4Run> {
    decode_for_run(&mut open_for_run(path, use_gpu)?, prompt, max_tokens, stream, use_gpu)
}

/// `apr run` on a Qwen4 file. The second value says why the decode ended: stop or length.
#[cfg(feature = "inference")] #[rustfmt::skip]
pub(crate) fn run_qwen4_gguf_chat(path: &Path, prompt: &str, max_tokens: usize, stream: bool, use_gpu: bool, chat: bool, thinking: Option<bool>, sampling: Qwen4Sampling) -> Result<(Qwen4Run, &'static str)> {
    let mut sess = open_for_run(path, use_gpu)?;
    sess.sampling = sampling;
    let text = sess.prompt_text(path, prompt, chat, thinking)?;
    let run = decode_for_run(&mut sess, &text, max_tokens, stream, use_gpu)?;
    let why = sess.finish_reason(run.0.len(), max_tokens, run.2);
    Ok((run, why))
}

#[cfg(feature = "inference")] #[rustfmt::skip]
pub(crate) fn run_qwen4_gguf_cpu_streaming(path: &Path, prompt: &str, max_tokens: usize, stream: bool) -> Result<(Vec<u32>, String, usize, f64)> {
    let (toks, text, prompt_n, ms, _) = run_qwen4_gguf_streaming(path, prompt, max_tokens, stream, false)?;
    Ok((toks, text, prompt_n, ms))
}

#[cfg(feature = "inference")] #[rustfmt::skip]
pub(crate) fn run_qwen4_gguf_cpu(path: &Path, prompt: &str, max_tokens: usize) -> Result<(Vec<u32>, String, usize, f64)> {
    let (toks, text, prompt_n, ms, _) = run_qwen4_gguf_streaming(path, prompt, max_tokens, false, false)?;
    Ok((toks, text, prompt_n, ms))
}

#[cfg(test)]
#[path = "qwen4_run_tests.rs"]
mod tests;
