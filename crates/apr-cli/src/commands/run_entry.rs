/// Run command entry point
///
/// Per Section 9.2 (Sovereign AI), the `offline` flag enforces strict network isolation:
/// - When `true`, all network access is blocked at the type level
/// - Production deployments MUST use `--offline` mode
#[allow(clippy::too_many_arguments)]
#[provable_contracts_macros::contract(
    "apr-cli-command-safety-v1",
    equation = "long_running_graceful"
)]
pub(crate) fn run(
    source: &str,
    input: Option<&Path>,
    prompt: Option<&str>,
    max_tokens: usize,
    stream: bool,
    language: Option<&str>,
    task: Option<&str>,
    output_format: &str,
    no_gpu: bool,
    // #3602: the user EXPLICITLY asked for an accelerator, classified by
    // `crate::registry::Request::wanted` rather than re-derived here — two
    // spellings of one rule is how they drift apart. For THIS command that
    // means `--gpu` or `--backend cuda|wgpu|gpu`; `apr run` has no
    // `--gpu-layers` flag (that is `apr serve`'s), so the classifier's fourth
    // input is genuinely absent here rather than stubbed.
    accel_forced: bool,
    backend: Option<&str>,
    offline: bool,
    benchmark: bool,
    verbose: bool,
    trace: bool,
    trace_steps: Option<&[String]>,
    trace_verbose: bool,
    trace_output: Option<PathBuf>,
    trace_level: &str,
    profile: bool,
    // PMAT-496: Sampling parameters — previously silently dropped
    temperature: f32,
    top_k: usize,
    top_p: Option<f32>,
    seed: u64,
    repeat_penalty: f32,
    repeat_last_n: usize,
    split_prompt: bool,
    // #3672: apply the model's chat template once, in realizar; the prompt is raw text.
    chat_template: bool,
    // #3723: `--thinking on|off` (None: the production default), applied in realizar.
    thinking: Option<bool>,
    // #4026: `--logprobs K`: the K most likely tokens at every generated step.
    logprobs_top_k: usize,
    // #3793: --json-schema / --grammar
    constraint: super::run::ConstraintArgs,
) -> Result<()> {
    warn_unwired_flags(source, language, task);

    // #7331: a checkpoint known to fit no supported host is refused before
    // ANYTHING else: no banner, no alias/HF probe, no cache dir, no download.
    refuse_known_checkpoint(source)?;

    // #3817: refuse BEFORE the load when the user forced an accelerator this
    // build has no forward for. Placed above every print, so a refused run emits
    // no banner, no `Source:` line and no generation — the caller sees a named
    // refusal and nothing that looks like a result.
    refuse_forced_accelerator_without_forward(source, accel_forced)?;
    refuse_logprobs_without_machine_output(logprobs_top_k, stream, output_format, benchmark)?;

    // GH-240 / FUJ-04b: Emit run banners to stderr so stdout carries pure generated tokens (or JSON).
    emit_run_banners(output_format, source, offline);

    // Setup trace config if tracing enabled (APR-TRACE-001)
    if trace {
        print_trace_config(
            trace_level,
            trace_steps,
            trace_verbose,
            trace_output.as_ref(),
            profile,
        );
    }

    // Kept for the chrome-trace writer below: `RunOptions` takes ownership of
    // `trace_output`, and `--trace-level chrome` must honour the path the user
    // asked for instead of inventing `trace-<epoch>.json` in the CWD.
    let requested_trace_output = trace_output.clone();

    let options = RunOptions {
        input: input.map(Path::to_path_buf),
        prompt: prompt.map(String::from),
        max_tokens,
        output_format: output_format.to_string(),
        force: false,
        no_gpu,
        accel_forced,
        offline,
        benchmark,
        verbose,
        trace,
        trace_steps: trace_steps.map(<[std::string::String]>::to_vec),
        trace_verbose,
        trace_output,
        trace_level: trace_level.to_string(),
        profile,
        temperature,
        top_k,
        top_p,
        seed,
        repeat_penalty,
        repeat_last_n,
        split_prompt,
        language: language.map(String::from),
        task: task.map(String::from),
        // The flag reaches the guard, and this place, through this variable.
        revalidate: std::env::var("APR_F2_REVALIDATE").is_ok_and(|v| v == "1"),
        backend: backend.map(String::from),
        chat_template,
        thinking,
        logprobs_top_k,
        stream,
        constraint,
    };

    let result = run_model_answering_refusals(source, &options)?;

    print_verbose_backend(&result, accel_forced, verbose);

    if trace && trace_level == "layer" {
        print_layer_trace(&result, max_tokens);
    }

    if trace && trace_level == "payload" {
        print_payload_trace(&result, max_tokens);
    }

    // F-CLIPARITY-01 / PMAT-386: Chrome trace JSON output
    // Integrates layer trace + brick profile into chrome://tracing format.
    // Usage: apr run model.gguf "prompt" --trace --trace-level chrome --profile
    if trace && trace_level == "chrome" {
        print_chrome_trace(
            &result,
            source,
            max_tokens,
            profile,
            requested_trace_output.as_deref(),
        );
    }

    if profile && trace_level != "chrome" {
        print_roofline_profile(&result, max_tokens);
    }

    // #3602: reconcile what was ASKED FOR with what RAN, then emit. Extracted because
    // inlining it took `run`'s cognitive complexity to 27 against a ceiling of 25 — the
    // ratchet is measured against origin/main and there is nothing to edit in a baseline
    // to make that pass, which is the point of it.
    reconcile_and_emit(
        &result,
        source,
        output_format,
        max_tokens,
        benchmark,
        stream,
        accel_forced,
    )?;

    Ok(())
}

/// GH-516: warns on `--language` and `--task`, since whisper integration is not yet wired up.
/// A Qwen4 file refuses them by name further down (#8079), so it is not also told here that
/// they were ignored.
#[cfg_attr(not(feature = "inference"), allow(unused_variables))]
fn warn_unwired_flags(source: &str, language: Option<&str>, task: Option<&str>) {
    if language.is_none() && task.is_none() {
        return;
    }
    #[cfg(feature = "inference")]
    if super::qwen4_run::is_qwen4_gguf_path(Path::new(source)) {
        return;
    }
    if language.is_some() {
        eprintln!("Warning: --language is not yet supported for inference. Flag ignored.");
    }
    if task.is_some() {
        eprintln!("Warning: --task is not yet supported for inference. Flag ignored.");
    }
}

/// Reconcile the requested accelerator against the one that ran, then emit the run's output.
///
/// The two are one step because their ORDER is the decision: `after_generation`'s contract says a
/// forced refusal prints no output, and #3602 item 1 wants the rejection visible in `--json`.
///
/// DELIBERATE DEVIATION, named rather than quiet. The no-output rule protects a reader from
/// mistaking a fallback for success. A structured document carrying `"backend": {"fell_back": true}`
/// beside exit 14 cannot be misread that way, while a human-formatted success blob can. So the
/// MACHINE surfaces still emit and the HUMAN surface stays silent — the protective half of the
/// contract is kept, and a `--json` consumer stops having to infer a refusal from an exit code.
///
/// # Errors
/// [`crate::error::CliError::BackendUnavailable`] when an accelerator was forced and CPU ran, and
/// whatever [`print_run_output`] returns.
#[allow(clippy::too_many_arguments)]
fn reconcile_and_emit(
    result: &super::run::RunResult,
    source: &str,
    output_format: &str,
    max_tokens: usize,
    benchmark: bool,
    stream: bool,
    accel_forced: bool,
) -> Result<()> {
    // #3793: a constrained output refused after it was produced (Truncated, SchemaViolation)
    // follows the same rule: the machine surfaces emit it beside the refusal, the human one
    // stays silent, and the run exits non-zero
    let reconciled = reconcile_accelerator(accel_forced, result).and_then(|()| {
        result.constraint_refusal.clone().map_or(Ok(()), |r| {
            Err(crate::error::CliError::ConstraintRefused(r))
        })
    });
    if reconciled.is_ok() || emits_machine_output(stream, output_format, benchmark) {
        print_run_output(
            result,
            source,
            output_format,
            max_tokens,
            benchmark,
            stream,
            accel_forced,
        )?;
    }
    reconciled
}

/// #3817: the refusal text for a forced accelerator this build has no forward
/// for, or `None` when there is nothing to refuse.
///
/// Pure, so the rule is testable without a model on disk. `architecture` is the
/// model's declared `general.architecture`; `None` means we could not read one
/// (not a GGUF, a hub id rather than a path, an unreadable header), and an
/// unknown architecture is never refused — this predicate lists what we know we
/// did NOT build, never what we support.
#[cfg(feature = "inference")]
pub(crate) fn forced_accelerator_refusal(
    accel_forced: bool,
    architecture: Option<&str>,
) -> Option<String> {
    if !accel_forced {
        return None;
    }
    realizar::capability::no_cuda_forward_reason(architecture?)
}

/// #4972: a build without `inference` has no forward on any accelerator, so a
/// forced one is refused whatever the architecture, including an unread one.
#[cfg(not(feature = "inference"))]
pub(crate) fn forced_accelerator_refusal(
    accel_forced: bool,
    _architecture: Option<&str>,
) -> Option<String> {
    accel_forced.then(|| {
        "an accelerator was forced, but this apr was built without the `inference` \
         feature, so it has no forward on any device (#4972)"
            .to_string()
    })
}

/// Read the declared architecture from a model path without loading it.
///
/// **A bounded PREFIX read, deliberately not an mmap.** The first draft called
/// `MappedGGUFModel::from_path`, which maps with `MAP_POPULATE` (PMAT-304,
/// matching llama.cpp) — that synchronously pre-faults *every* page. Measured on
/// `Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf`: the refusal was correct (rc 12,
/// nothing on stdout) and still touched **18 GB**, maxRSS 18,155,520 kB, 2.2 s
/// warm and 8.8 s cold. A refusal that faults in the file it is refusing to load
/// is not a pre-load refusal; it is the load, followed by a message.
///
/// GGUF places the header, the metadata KVs and the tensor INFO table before the
/// tensor data, so a prefix carries `general.architecture`. The probe grows
/// because a 579-tensor MoE has a larger info table than a 1.5B dense model, and
/// stops at 64 MiB: past that we are reading weights, and an unread architecture
/// is answered `None` — no refusal — rather than by paying for the whole file.
fn declared_architecture(source: &str) -> Option<String> {
    use std::io::Read;

    let path = Path::new(source);
    if !path.is_file() {
        return None;
    }
    for prefix in [1_usize << 20, 8 << 20, 64 << 20] {
        let Ok(file) = std::fs::File::open(path) else {
            return None;
        };
        let mut buf = Vec::with_capacity(prefix.min(1 << 22));
        if file.take(prefix as u64).read_to_end(&mut buf).is_err() {
            return None;
        }
        let read = buf.len();
        if let Ok(reader) = aprender::format::gguf::reader::GgufReader::from_bytes(buf) {
            if let Some(arch) = reader.architecture() {
                return Some(arch);
            }
        }
        // A prefix that did not reach the end of the file may simply have been
        // too short for the metadata; one that did is as much as there is.
        if read < prefix {
            return None;
        }
    }
    None
}

/// A checkpoint that is KNOWN, from its published config and index, to be
/// unrunnable here: `(repo id, model_type, approx bf16 bytes)`. The facts come from
/// the checkpoint's `config.json` / `model.safetensors.index.json` (#7318); the
/// table lists what we know we cannot run, never what we support.
const KNOWN_UNRUNNABLE_CHECKPOINTS: &[(&str, &str, u64)] = &[(
    "Qwen/Qwen3.8-2.4T-A95B",
    "qwen3_5_moe_text",
    4_900_000_000_000,
)];

/// #7331: the refusal text for a checkpoint in [`KNOWN_UNRUNNABLE_CHECKPOINTS`], or
/// `None`. Pure string work on the argument: it reads no file, opens no socket and
/// allocates nothing proportional to the model, so it can run before everything.
/// The match is on the repo id alone, any case, as [`checkpoint_repo_id`] normalises it:
/// the first two path segments of every source form, bare `org/repo/file` included, since
/// `apr run` promotes that to `hf://` and downloads it (PR #7356 lane 2). A longer repo name
/// that merely starts with the id, or a non-Hugging-Face host, is not refused.
pub(crate) fn known_checkpoint_refusal(source: &str) -> Option<String> {
    let id = checkpoint_repo_id(source)?;
    let (name, model_type, bytes) = KNOWN_UNRUNNABLE_CHECKPOINTS
        .iter()
        .find(|(name, _, _)| name.eq_ignore_ascii_case(&id))?;
    #[cfg(feature = "inference")]
    let forward = realizar::capability::no_cuda_forward_reason(model_type)
        .unwrap_or_else(|| format!("no CUDA forward for architecture '{model_type}'"));
    #[cfg(not(feature = "inference"))]
    let forward = format!("no CUDA forward for architecture '{model_type}'");
    Some(refusal_text(name, model_type, *bytes, &forward))
}

/// The #7331 refusal sentence. `forward` is the capability reason: when it is only the
/// generic "no CUDA forward for architecture …" it is not repeated after the clause that
/// already says so, and the sentence before "Refused …" always ends in exactly one full
/// stop (PR #7356 round 3, lane 2 finding 4).
fn refusal_text(name: &str, model_type: &str, bytes: u64, forward: &str) -> String {
    // The capability reason is a whole refusal of its own ("this build has no CUDA forward
    // for architecture 'X': <why>. Re-run without --gpu ... This is a refusal, ..."). Keep
    // only <why>: the clause before it already says there is no CUDA forward, and the
    // CPU advice and the second refusal sentence contradict this refusal (PR #7356 round 4,
    // lane 2 F1).
    let mut forward = forward.trim();
    for cut in [" Re-run without", " This is a refusal"] {
        if let Some(i) = forward.find(cut) {
            forward = &forward[..i];
        }
    }
    let forward = forward.trim().trim_end_matches('.');
    let forward = match forward
        .strip_prefix("this build has no CUDA forward for architecture")
        .or_else(|| forward.strip_prefix("no CUDA forward for architecture"))
    {
        // "'X': <why>" or just "'X'": keep what follows the colon.
        Some(rest) => rest.split_once(':').map_or("", |(_, why)| why.trim()),
        None => forward,
    };
    let forward = if forward.is_empty() {
        String::new()
    } else {
        format!(": {forward}")
    };
    // TB with one decimal: 4_900_000_000_000 -> "4.9 TB".
    let tb = bytes as f64 / 1e12;
    format!(
        "refusing to run {name}: the checkpoint is about {tb:.1} TB in bf16 \
         (model_type {model_type}), which exceeds every supported host, and there is \
         no CUDA forward for it{forward}. Refused before any download or allocation: \
         nothing was downloaded and nothing was loaded (#7331)."
    )
}

/// Hosts that serve Hugging Face repos at `/<org>/<repo>/…`.
const HF_HOSTS: &[&str] = &["huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"];

/// The one normaliser for [`known_checkpoint_refusal`] (PR #7356 lane 2, rounds 2-3): the
/// `org/repo` a run source names, or `None` when it names no Hugging Face repo.
///
/// Every form reaches it: `hf://org/repo[/file]`; `http(s)://` on any of [`HF_HOSTS`], with
/// or without the scheme, including `/api/models/org/repo`; and a bare scheme-less
/// `org/repo[/file]`, which `run.rs::resolve_model_source` promotes to `hf://` when it is
/// not on disk. URLs go through a real URL parser (`url`, WHATWG), so the host is compared
/// after the parser drops userinfo and the port and lowercases it, and a trailing-dot host
/// (`huggingface.co.`) is the same host. The path is then canonicalised: percent-decoded
/// (`Qwen%2FQwen3.8-…`), `api/models/` dropped, and from the repo segment an `@revision`,
/// a `:tag` and a `.git` suffix. A `?query` and `#fragment` are dropped. Any other scheme
/// or host names no repo.
fn checkpoint_repo_id(source: &str) -> Option<String> {
    let path = if let Some((scheme, rest)) = source.split_once("://") {
        if scheme.eq_ignore_ascii_case("hf") {
            rest.split(['?', '#']).next().unwrap_or("").to_string()
        } else {
            hub_path(source)?
        }
    } else {
        // Scheme-less: a host-qualified form if its host is a Hugging Face host, else a
        // bare `org/repo[/file]`.
        hub_path(&format!("https://{source}"))
            .unwrap_or_else(|| source.split(['?', '#']).next().unwrap_or("").to_string())
    };
    let path = percent_encoding::percent_decode_str(&path).decode_utf8_lossy();
    let path = path.strip_prefix('/').unwrap_or(&path);
    let path = path.strip_prefix("api/models/").unwrap_or(path);
    let mut segs = path.split('/').filter(|s| !s.is_empty());
    let org = segs.next()?;
    let repo = segs.next()?;
    let repo = repo.split('@').next().unwrap_or(repo);
    let repo = repo.split(':').next().unwrap_or(repo);
    let repo = match repo.len().checked_sub(4) {
        Some(n) if repo.is_char_boundary(n) && repo[n..].eq_ignore_ascii_case(".git") => &repo[..n],
        _ => repo,
    };
    if repo.is_empty() {
        return None;
    }
    Some(format!("{org}/{repo}"))
}

/// The (still percent-encoded) path of an `http(s)` URL whose host is one of [`HF_HOSTS`],
/// else `None`. The host comes from the URL parser, so userinfo and port are not part of
/// it; a single trailing dot is trimmed.
fn hub_path(url: &str) -> Option<String> {
    let parsed = url::Url::parse(url).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    let host = parsed.host_str()?;
    let host = host.strip_suffix('.').unwrap_or(host);
    HF_HOSTS
        .iter()
        .any(|h| h.eq_ignore_ascii_case(host))
        .then(|| parsed.path().to_string())
}

/// Exit 12 (`NotImplemented`) for a known-unrunnable checkpoint. Every `apr run` entry
/// calls it first: the dispatch arm, [`run`] and [`run_batch`].
pub(crate) fn refuse_known_checkpoint(source: &str) -> Result<()> {
    match known_checkpoint_refusal(source) {
        Some(reason) => Err(CliError::NotImplemented(reason)),
        None => Ok(()),
    }
}

/// #3817: `apr run --gpu` on an architecture with no CUDA forward refuses by
/// name, before loading, with exit 12 (`NotImplemented` — "this build cannot do
/// that", distinct from 14, which means "it tried and fell back").
///
/// # Errors
/// [`crate::error::CliError::NotImplemented`] naming the architecture, the
/// ticket and the release the path lands in.
fn refuse_forced_accelerator_without_forward(source: &str, accel_forced: bool) -> Result<()> {
    if !accel_forced {
        return Ok(());
    }
    let arch = declared_architecture(source);
    match forced_accelerator_refusal(true, arch.as_deref()) {
        Some(reason) => Err(CliError::NotImplemented(reason)),
        None => Ok(()),
    }
}

/// [`run_model`], where a constrained run refused before it produced output (#3793) still
/// answers a machine-readable request: the refusal document on stdout, then the error.
fn run_model_answering_refusals(
    source: &str,
    options: &RunOptions,
) -> Result<super::run::RunResult> {
    match run_model(source, options) {
        Err(crate::error::CliError::ConstraintRefused(refusal)) => {
            if emits_machine_output(options.stream, &options.output_format, options.benchmark) {
                let doc = refusal_doc(source, &refusal);
                println!(
                    "{}",
                    if options.stream {
                        serde_json::to_string(&doc).unwrap_or_default()
                    } else {
                        serde_json::to_string_pretty(&doc).unwrap_or_default()
                    }
                );
            }
            Err(crate::error::CliError::ConstraintRefused(refusal))
        }
        other => other,
    }
}

/// #3720: the document for a run refused before it produced output carries the same consumer
/// envelope as a completed one (`status`, `error`, `model_digest`), so a consumer reads one shape.
fn refusal_doc(source: &str, refusal: &crate::error::ConstraintRefusal) -> serde_json::Value {
    with_model_digest(
        serde_json::json!({
            "model": source,
            "text": serde_json::Value::Null,
            "finish_reason": refusal.finish_reason,
            "refusal": refusal.to_json(),
            "status": RunStatus::Refused.as_str(),
            "error": {
                "kind": "constraint_refused",
                "message": refusal.message,
                "exit_code": crate::error::CliError::ConstraintRefused(refusal.clone()).exit_code_value(),
            },
            "apr_version": env!("CARGO_PKG_VERSION"),
            "apr_commit": option_env!("APR_GIT_SHA").unwrap_or("unknown"),
        }),
        source,
    )
}

/// Does [`print_run_output`] emit a MACHINE-readable document for these flags?
///
/// The refusal path above needs to know this, and the first draft answered it
/// with its own copy — `stream || output_format == "json"` — which omitted
/// `!benchmark`. A quorum lane found the consequence: `--json --benchmark` on a
/// refused run took the branch, matched neither machine arm inside
/// `print_run_output`, and fell through to the HUMAN benchmark blob, printing a
/// success rendering for a run being refused. Two spellings of one condition,
/// drifting apart in the gap between them.
///
/// One spelling now. `the_machine_output_predicate_matches_print_run_output`
/// pins it to the arms it describes over every flag combination, so a change to
/// either side that does not change the other turns the test red.
pub(crate) fn emits_machine_output(stream: bool, output_format: &str, benchmark: bool) -> bool {
    !benchmark && (stream || output_format == "json")
}

/// #4026: `--logprobs K` is reported only in the `--json` and `--stream` documents
/// ([`emits_machine_output`]). On the text and `--benchmark` surfaces the run would record
/// them, print none and exit 0, so K > 0 is refused by name there, before the load.
///
/// # Errors
/// [`CliError::InvalidInput`] when `top_k > 0` and the flags select a human surface.
pub(crate) fn refuse_logprobs_without_machine_output(
    top_k: usize,
    stream: bool,
    output_format: &str,
    benchmark: bool,
) -> Result<()> {
    if top_k == 0 || emits_machine_output(stream, output_format, benchmark) {
        return Ok(());
    }
    let surface = if benchmark { "--benchmark" } else { "text" };
    Err(CliError::InvalidInput(format!(
        "--logprobs {top_k}: the {surface} output does not report logprobs; only the \
         --json and --stream documents do (#4026). Add --json (without --benchmark), \
         or drop --logprobs."
    )))
}

/// Compare the accelerator the user ASKED for against the one that RAN.
///
/// Delegates the decision to [`crate::registry::after_generation`], which is
/// where it is recorded (R-0b, #3002/#3042) and unit-tested: a FORCED
/// accelerator that fell to CPU is a refusal (exit 14, no output), a DEFAULT
/// selection that fell to CPU returns a corrective line to print.
///
/// **This wires the FORCED half only, and says so rather than carrying a branch
/// that cannot run.** Under `forced = true`, `after_generation` returns either
/// `Err` (the refusal) or `Ok(None)`; its corrective-line branch requires
/// `forced == false` *and* a non-`cpu` announcement, so it is unreachable from
/// here by construction.
///
/// That case is deliberately not wired. Nothing in the run path calls
/// `registry::announce`, so there is no recorded announcement for a default
/// selection to be compared against, and manufacturing one would assert a
/// choice this process never made. Wiring `announce` is the larger REG-8 job.
///
/// An earlier draft of this function returned `Result<Option<String>>` and the
/// caller did `if let Some(note) = …`. A quorum lane caught that the `Some` arm
/// could never execute — **a branch with no reachable caller, which is the exact
/// defect this PR exists to fix, reproduced one layer down while fixing it.**
///
/// # Errors
/// [`crate::error::CliError::BackendUnavailable`] when an accelerator was
/// forced and the generation ran on CPU.
fn reconcile_accelerator(accel_forced: bool, result: &super::run::RunResult) -> Result<()> {
    if !accel_forced {
        return Ok(());
    }
    let _unreachable_here: Option<String> =
        crate::registry::after_generation(true, Some("gpu"), result.used_gpu)?;
    Ok(())
}

/// F-CLIPARITY-01 / PMAT-386: Chrome trace JSON output.
/// Integrates layer trace + brick profile into chrome://tracing format.
///
/// Destination: `--trace-output FILE` when the caller gave one, otherwise
/// `trace-{timestamp}.json` in the CWD (matches Candle's `--tracing` output).
///
/// The path argument exists because `--trace-level chrome` used to ignore
/// `--trace-output` unconditionally: the chrome JSON landed in an auto-named
/// file in the working directory while the path the user asked for was left
/// holding the summary stub, so a scripted consumer silently read the wrong
/// file.
fn print_chrome_trace(
    result: &super::run::RunResult,
    source: &str,
    max_tokens: usize,
    include_profile: bool,
    trace_output: Option<&Path>,
) {
    use std::time::{SystemTime, UNIX_EPOCH};

    let filename = match trace_output {
        Some(p) => p.to_path_buf(),
        None => {
            let timestamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            PathBuf::from(format!("trace-{timestamp}.json"))
        }
    };

    let trace = build_chrome_trace(result, source, max_tokens, include_profile);

    match std::fs::write(
        &filename,
        serde_json::to_string_pretty(&trace).unwrap_or_default(),
    ) {
        Ok(()) => eprintln!(
            "Chrome trace written to: {} (load in chrome://tracing)",
            filename.display()
        ),
        Err(e) => eprintln!("Failed to write chrome trace: {e}"),
    }
}

/// Build the chrome://tracing document for a completed run.
///
/// Split out of [`print_chrome_trace`] so the document can be asserted on
/// directly. The tests used to assert against a *copy* of this logic kept in
/// the test file, which proved only that the copy agreed with itself.
///
/// `metadata.timing_model` is `"derived"`: apart from the run's total wall
/// clock, the per-event durations here are a fixed split of that total, not
/// measured spans. Real per-operation timing comes from the brick profiler
/// (`apr profile --granular`).
pub(crate) fn build_chrome_trace(
    result: &super::run::RunResult,
    source: &str,
    max_tokens: usize,
    include_profile: bool,
) -> serde_json::Value {
    let mut events = Vec::new();
    let mut ts_us: u64 = 0;

    // Model load event
    let load_dur = (result.duration_secs * 1_000_000.0) as u64;
    events.push(serde_json::json!({
        "name": "model_load",
        "cat": "lifecycle",
        "ph": "X",
        "ts": 0,
        "dur": load_dur / 10, // ~10% of total is load
        "pid": 1,
        "tid": 1,
        "args": {"source": source, "max_tokens": max_tokens}
    }));
    ts_us = load_dur / 10;

    // Contract: apr-chrome-trace-v1.yaml — trace_event_categories equation
    // Required categories: tokenize, embed, layer, sample, decode

    // Tokenize event
    let tokenize_dur = load_dur / 100; // ~1% of total
    events.push(serde_json::json!({
        "name": "tokenize",
        "cat": "tokenize",
        "ph": "X",
        "ts": ts_us,
        "dur": tokenize_dur,
        "pid": 1, "tid": 1,
        "args": {"source": source}
    }));
    ts_us += tokenize_dur;

    // Embed event
    let embed_dur = load_dur / 100;
    events.push(serde_json::json!({
        "name": "embed",
        "cat": "embed",
        "ph": "X",
        "ts": ts_us,
        "dur": embed_dur,
        "pid": 1, "tid": 1
    }));
    ts_us += embed_dur;

    // Token generation events (decode + sample per token)
    if let Some(count) = result.tokens_generated {
        let gen_dur = load_dur - ts_us;
        let per_token = if count > 0 {
            gen_dur / count as u64
        } else {
            gen_dur
        };
        for i in 0..count {
            let token_start = ts_us + (i as u64 * per_token);
            // Layer forward pass (~90% of per-token time)
            let layer_dur = per_token * 9 / 10;
            events.push(serde_json::json!({
                "name": format!("layer_{}", i % 28),
                "cat": "layer",
                "ph": "X",
                "ts": token_start,
                "dur": layer_dur,
                "pid": 1, "tid": 1,
                "args": {"token_idx": i, "layer": i % 28}
            }));
            // Sample step (~10% of per-token time)
            events.push(serde_json::json!({
                "name": "sample",
                "cat": "sample",
                "ph": "X",
                "ts": token_start + layer_dur,
                "dur": per_token - layer_dur,
                "pid": 1, "tid": 1,
                "args": {"token_idx": i}
            }));
            // Decode event (instant marker)
            events.push(serde_json::json!({
                "name": format!("token_{}", i),
                "cat": "decode",
                "ph": "X",
                "ts": token_start,
                "dur": per_token,
                "pid": 1, "tid": 1,
                "args": {"token_idx": i}
            }));
        }
    }

    serde_json::json!({
        "traceEvents": events,
        "displayTimeUnit": "ms",
        "metadata": {
            "source": source,
            "tool": "apr run --trace --trace-level chrome",
            "max_tokens": max_tokens,
            "tok_per_sec": result.tok_per_sec,
            "include_profile": include_profile,
            // Honesty marker: only the run total is measured; the per-event
            // durations below are a fixed split of it.
            "timing_model": "derived"
        }
    })
}

/// Print trace configuration when tracing is enabled.
fn print_trace_config(
    trace_level: &str,
    trace_steps: Option<&[String]>,
    trace_verbose: bool,
    trace_output: Option<&PathBuf>,
    profile: bool,
) {
    eprintln!("{}", "Inference tracing enabled (APR-TRACE-001)".cyan());
    eprintln!("  Trace level: {}", trace_level);
    if let Some(steps) = trace_steps {
        eprintln!("  Trace steps: {}", steps.join(", "));
    }
    if trace_verbose {
        eprintln!("  Verbose mode enabled");
    }
    if let Some(path) = trace_output {
        eprintln!("  Output: {}", path.display());
    }
    if profile {
        eprintln!("  Roofline profiling enabled");
    }
}

/// Print the final run output (benchmark, stream, or batch mode).
///
/// # Streaming mode (`--stream`)
///
/// When `stream` is true, output becomes a JSONL stream:
/// - One `{"event":"token", "index":N, "token_id":U, "text":"..."}` line per
///   generated token, in order.
/// - One terminal `{"event":"final", ...}` line carrying the same fields the
///   `--json` output mode emits today (model, text, tokens, tok_per_sec, ...).
///
/// # Implementation note
///
/// The current realizar `run_inference()` API returns the full token sequence
/// only after generation completes — there is no per-token callback hook
/// today. This function therefore emits all token events post-hoc just before
/// the final blob. The JSONL wire contract is identical to what a true
/// streaming implementation would produce; when realizar grows a callback the
/// emit point can move into the decode loop without touching consumers.
fn print_run_output(
    result: &RunResult,
    source: &str,
    output_format: &str,
    max_tokens: usize,
    benchmark: bool,
    stream: bool,
    accel_forced: bool,
) -> Result<()> {
    print_run_output_to(
        result,
        source,
        output_format,
        max_tokens,
        benchmark,
        stream,
        accel_forced,
        &mut std::io::stdout(),
        &mut std::io::stderr(),
    )
}

#[allow(clippy::too_many_arguments)]
fn print_run_output_to(
    result: &RunResult,
    source: &str,
    output_format: &str,
    max_tokens: usize,
    benchmark: bool,
    stream: bool,
    accel_forced: bool,
    out: &mut impl std::io::Write,
    err: &mut impl std::io::Write,
) -> Result<()> {
    if stream && !benchmark {
        print_stream_output(result, source, max_tokens, accel_forced)?;
        return empty_completion_exit(result, accel_forced);
    }
    if output_format == "json" && !benchmark {
        let json = with_model_digest(
            build_final_json(result, source, max_tokens, accel_forced),
            source,
        );
        let _ = writeln!(
            out,
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
        return empty_completion_exit(result, accel_forced);
    }
    if benchmark {
        print_benchmark_results(result, source, output_format, max_tokens);
    } else {
        if let Some(note) = cpu_fallback_notice(result, accel_forced) {
            let _ = writeln!(err, "{note}");
        }
        let _ = write_run_text_result(out, err, &result.text, result.duration_secs, result.cached);
        return empty_completion_exit(result, accel_forced);
    }
    empty_completion_exit(result, accel_forced)
}

/// FUJ-04b: Route non-JSON `apr run` banners directly to OS stderr (never stdout).
#[rustfmt::skip]
fn emit_run_banners(output_format: &str, source: &str, offline: bool) {
    if output_format != "json" { let _ = write_run_banners(&mut std::io::stderr(), source, offline); }
}
/// FUJ-04b: Write `apr run` banner lines to `err` (stderr) so stdout remains pure token output.
#[rustfmt::skip]
fn write_run_banners(err: &mut impl std::io::Write, source: &str, offline: bool) -> std::io::Result<()> {
    if offline {
        writeln!(err, "{}", "=== APR Run (OFFLINE MODE) ===".cyan().bold())?;
        writeln!(err, "{}", "Network access disabled. Only local/cached models allowed.".yellow())?;
    } else {
        writeln!(err, "{}", "=== APR Run ===".cyan().bold())?;
    }
    writeln!(err, "Source: {source}")
}
/// FUJ-04b: Write pure generated text to `out` (stdout) and completion + split `pp`/`tg` timing to `err` (stderr).
#[rustfmt::skip]
fn write_run_text_result(out: &mut impl std::io::Write, err: &mut impl std::io::Write, text: &str, duration_secs: f64, cached: bool) -> std::io::Result<()> {
    writeln!(out, "{text}")?;
    if let Some(m) = crate::commands::qwen4_bench_metrics::take_last_qwen4_metrics() { writeln!(err, "{}", m.format_stderr_timing_banner(None))?; }
    writeln!(err, "Completed in {:.2}s {}", duration_secs, if cached { "(cached)".dimmed() } else { "(downloaded)".dimmed() })
}

/// `tok_per_sec` when the inference engine reported one (GH-250); otherwise
/// derived from `tokens_generated / duration_secs`, or `0.0` on a zero
/// duration (nothing decoded, so there is no rate to report).
fn effective_tok_per_sec(result: &RunResult, tokens_generated: usize) -> f64 {
    result.tok_per_sec.unwrap_or_else(|| {
        if result.duration_secs > 0.0 {
            tokens_generated as f64 / result.duration_secs
        } else {
            0.0
        }
    })
}

/// #3602/#3826: an accelerator was tried (asked for, or entered) and CPU answered. One definition for the
/// `--json` `backend.fell_back` and the text-mode notice, so the two surfaces cannot disagree.
fn fell_back_to_cpu(result: &RunResult, accel_forced: bool) -> bool {
    result.used_gpu == Some(false) && (accel_forced || result.gpu_attempted == Some(true))
}

/// #4977: the one stderr line a TEXT-mode run prints when the accelerator did not produce the answer. A forced
/// `--gpu` that fell back is refused (exit 14) before this is reached, so this covers the default selection.
pub(crate) const CPU_FALLBACK_NOTICE: &str =
    "note: GPU backend did not run, falling back to CPU (backend.fell_back = true)";

/// The notice for `result`, or `None` when nothing fell back.
fn cpu_fallback_notice(result: &RunResult, accel_forced: bool) -> Option<&'static str> {
    fell_back_to_cpu(result, accel_forced).then_some(CPU_FALLBACK_NOTICE)
}

/// #3602/#3826/#3606: the `backend` object distinguishing a deliberate CPU
/// run from a rejected GPU run. See the long comment on its call site in
/// [`build_final_json`] for why each field exists and why `accel_forced`
/// alone cannot be dropped in favor of `gpu_attempted`.
fn backend_json(result: &RunResult, accel_forced: bool) -> serde_json::Value {
    serde_json::json!({
        "requested": if accel_forced { "gpu" } else { "default" },
        "ran": if result.used_gpu == Some(true) { "gpu" } else { "cpu" },
        "fell_back": fell_back_to_cpu(result, accel_forced),
    })
}

/// U-05 (#7483): the `--verbose` line naming the backend that ran. Derived from
/// [`backend_json`] so the stderr line and the `backend` object in `--json`
/// cannot disagree.
fn backend_verbose_line(result: &RunResult, accel_forced: bool) -> String {
    let b = backend_json(result, accel_forced);
    format!(
        "verbose: backend = {} (requested: {}, fell_back: {})",
        b["ran"].as_str().unwrap_or("cpu"),
        b["requested"].as_str().unwrap_or("default"),
        b["fell_back"]
    )
}

/// U-05 (#7483): under `--verbose`, print [`backend_verbose_line`] to stderr so
/// stdout stays clean. Kept out of `run` itself: an inline `if` there pushed the
/// function over the cyclomatic/cognitive ceiling (pre-commit gate).
fn print_verbose_backend(result: &RunResult, accel_forced: bool, verbose: bool) {
    if verbose {
        eprintln!("{}", backend_verbose_line(result, accel_forced));
    }
}

/// Build the terminal JSON blob shared by `--json` and `--stream` final events.
fn build_final_json(
    result: &RunResult,
    source: &str,
    max_tokens: usize,
    accel_forced: bool,
) -> serde_json::Value {
    let tokens_generated = result.tokens_generated.unwrap_or(0);
    let tok_per_sec = effective_tok_per_sec(result, tokens_generated);
    // GH-250: Include generated token IDs for parity checking
    let tokens_json = result.generated_tokens.as_deref().unwrap_or(&[]);
    let mut json = serde_json::json!({
        "model": source,
        "text": result.text,
        "tokens": tokens_json,
        "tokens_generated": tokens_generated,
        "max_tokens": max_tokens,
        "tok_per_sec": (tok_per_sec * 10.0).round() / 10.0,
        "inference_time_ms": (result.duration_secs * 1000.0 * 100.0).round() / 100.0,
        "used_gpu": result.used_gpu.unwrap_or(false),
        "cached": result.cached,
        // #3718: what the model read and why it stopped writing. `prompt_tokens` is
        // the post-chat-template count (BOS included) fed to the model, so a
        // consumer no longer rebuilds the tokenizer to learn it. `finish_reason`
        // is "length" when the budget ended the reply, so a cut answer is never
        // mistaken for a finished one. Each is null when the path did not report it.
        "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": result.usage.completion_tokens,
        "finish_reason": result.usage.finish_reason,
        // #7482 U-04: the same reason under the name the ticket uses; `end-of-turn` is
        // the EOS stop, `length` the budget cut.
        "stop_reason": stop_reason_label(result.usage.finish_reason),
        "context_length": result.usage.context_length,
        // #3981: `tok_per_sec` is over generation when these are present. `inference_time_ms`
        // is the whole window (load, upload, F2, generation), kept for compatibility.
        "generation_ms": result.usage.generation_ms,
        "setup_ms": result.usage.setup_ms,
        // #4026: always present, and `null` unless `--logprobs K` asked for it; then
        // the prompt ids the model read and, per generated step, the K most likely
        // tokens before any penalty or sampling. A path that cannot record them
        // refused the run.
        "logprobs": result.logprobs,
        // #3602: `used_gpu: false` alone collapses two different outcomes — "no
        // accelerator was asked for" and "one was asked for, attempted, and
        // REFUSED at runtime". A consumer cannot tell a CPU run from a rejected
        // GPU run, which is how a 33.6 s fallback was read as a GPU timing.
        //
        // `requested` is what the USER asked for, `ran` is what executed, and
        // `fell_back` is whether an accelerator was tried and did not produce
        // the answer. The rejection's REASON (e.g. `cosine 0.4153` at a named
        // position) is on stderr but not yet here: it is produced inside
        // realizar's F2 gate and no channel carries it to the CLI. Adding one is
        // the #3606-shaped follow-up named in the PR — NOT silently
        // approximated with a guess.
        //
        // #3826: `fell_back` used to be `accel_forced && used_gpu == Some(false)`
        // — it required the user to have ASKED. A bare `apr run` on a cuda build
        // attempts CUDA without being asked, and when the F2 gate refuses that
        // result (cosine 0.4153 on qwen2.5-coder-0.5b, #3804/#3602) the run fell
        // back to CPU and reported `"fell_back": false`. Its own stderr said
        // `attempting fallback` on the same run, so the machine-readable surface
        // contradicted the human-readable one and a consumer counting fallbacks
        // saw none, ever.
        //
        // Dropping `accel_forced` alone would be the opposite error: `used_gpu`
        // records whether the GPU PRODUCED tokens, so every CPU-only run would
        // then claim a fallback. `gpu_attempted` is the missing term — set by
        // whichever path ENTERS a GPU backend, before its result is judged.
        //
        // So asking is SUFFICIENT but not NECESSARY, and the two terms are a
        // disjunction rather than a replacement. `accel_forced` alone still
        // carries #3602 — a requested GPU that never ran is a fallback even
        // when nothing reported entering one. Making `gpu_attempted` the sole
        // term would have silently retired that, which is how this was caught:
        // `the_json_distinguishes_a_deliberate_cpu_run_from_a_rejected_gpu_run`
        // went RED against the narrower predicate.
        //
        // `used_gpu == Some(false)`, not `!= Some(true)`: absent is Unknown,
        // never Fail, so a backend that did not report has not reported a
        // fallback. That is `reconcile_accelerator`'s own rule, and the JSON
        // must not contradict the check that runs beside it.
        "backend": backend_json(result, accel_forced),
        // #3793: a constrained output refused after it was produced (Truncated,
        // SchemaViolation); null otherwise
        "refusal": result.constraint_refusal.as_ref().map(crate::error::ConstraintRefusal::to_json),
        // #3720: the consumer envelope. `status` is ok|refused|failed, `error` is null on ok.
        "status": run_status(result, accel_forced).as_str(),
        "error": run_error_json(result, accel_forced),
        "apr_version": env!("CARGO_PKG_VERSION"),
        "apr_commit": option_env!("APR_GIT_SHA").unwrap_or("unknown"),
    });
    if let (Some(m), Some(obj)) = (
        crate::commands::qwen4_bench_metrics::take_last_qwen4_metrics(),
        json.as_object_mut(),
    ) {
        m.insert_run_telemetry_json(None, obj);
    }
    json
}

/// Emit one JSON line per generated token plus a terminal `final` blob.
///
/// Wire format (one JSON object per line, NDJSON):
/// ```text
/// {"event":"token","index":0,"token_id":1234,"text":""}
/// {"event":"token","index":1,"token_id":5678,"text":""}
/// ...
/// {"event":"final","model":"...","text":"...","tokens":[...],"tok_per_sec":42.0,...}
/// ```
///
/// Per-token `text` carries that token's own decoded text, so a consumer can
/// render the reply as the events arrive. It falls back to an empty string
/// only when no tokenizer could be resolved for the model; the token id is
/// always present and exact, and the terminal `final` event always carries the
/// authoritative full text.
fn print_stream_output(
    result: &RunResult,
    source: &str,
    max_tokens: usize,
    accel_forced: bool,
) -> Result<()> {
    use std::io::Write;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    write_stream_output(&mut out, result, source, max_tokens, accel_forced)?;
    out.flush()?;
    Ok(())
}

/// Write the stream NDJSON to a generic `Write` sink. Extracted from
/// [`print_stream_output`] for direct testing without stdout capture.
pub(crate) fn write_stream_output<W: std::io::Write>(
    out: &mut W,
    result: &RunResult,
    source: &str,
    max_tokens: usize,
    accel_forced: bool,
) -> std::io::Result<()> {
    let replay_tokens = !crate::commands::qwen4_bench_metrics::take_qwen4_streamed_live();
    if let Some(tokens) = replay_tokens
        .then(|| result.generated_tokens.as_deref())
        .flatten()
    {
        let texts = result.token_texts.as_deref().unwrap_or(&[]);
        for (index, token_id) in tokens.iter().copied().enumerate() {
            let evt = serde_json::json!({
                "event": "token",
                "index": index as u32,
                "token_id": token_id,
                "text": texts.get(index).map_or("", String::as_str),
            });
            writeln!(out, "{}", serde_json::to_string(&evt).unwrap_or_default())?;
        }
    }

    let mut final_blob = with_model_digest(
        build_final_json(result, source, max_tokens, accel_forced),
        source,
    );
    if let Some(obj) = final_blob.as_object_mut() {
        obj.insert(
            "event".to_string(),
            serde_json::Value::String("final".to_string()),
        );
    }
    writeln!(
        out,
        "{}",
        serde_json::to_string(&final_blob).unwrap_or_default()
    )
}

/// Batch inference: load model once, process JSONL prompts.
///
/// Eliminates per-invocation model load + CUDA JIT overhead by keeping the
/// model resident across all prompts. Input/output are JSONL.
#[cfg(feature = "inference")]
pub(crate) fn run_batch(
    source: &str,
    batch_file: &Path,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    no_gpu: bool,
    verbose: bool,
    // #3793: the batch loop applies no constraint, so a constrained batch is refused
    constraint: &super::run::ConstraintArgs,
) -> Result<()> {
    use realizar::{run_batch_inference, BatchInferenceConfig};
    // #7331: before the constraint check, the parse and `resolve_model` (the download).
    refuse_known_checkpoint(source)?;
    if constraint.is_set() {
        return Err(crate::error::CliError::ConstraintRefused(
            crate::error::ConstraintRefusal {
                kind: "SchemaUnsupportedPath",
                message: "SchemaUnsupportedPath: the batch generation path (--batch-jsonl) does \
                          not apply a constraint yet, so it refuses rather than running \
                          unconstrained"
                    .to_string(),
                removed_by: Some(
                    "not scheduled: #3568 constrains `apr run` on one prompt".to_string(),
                ),
                finish_reason: None,
            },
        ));
    }

    // Resolve model path (same logic as regular run)
    let model_source = ModelSource::parse(source)?;
    let model_path = resolve_model(&model_source, false, false)?;

    // #8079: the batch loop loads a dense GGUF, which a Qwen4 file is not: refused by name.
    if super::qwen4_run::is_qwen4_gguf_path(&model_path) {
        let why = "--batch-jsonl is not built for qwen4exp yet: refused, not ignored (#8079)";
        return Err(CliError::InvalidInput(why.to_string()));
    }

    let config = BatchInferenceConfig {
        model_path,
        max_tokens,
        temperature,
        top_k,
        no_gpu,
        verbose,
        stop_tokens: vec![],
    };

    let file = std::fs::File::open(batch_file)
        .map_err(|_| CliError::FileNotFound(batch_file.to_path_buf()))?;
    let reader = std::io::BufReader::new(file);
    let stdout = std::io::stdout();
    let writer = std::io::BufWriter::new(stdout.lock());

    let stats = run_batch_inference(&config, reader, writer)
        .map_err(|e| CliError::InferenceFailed(format!("Batch inference failed: {e}")))?;

    eprintln!(
        "[batch] Summary: {} prompts, {} ok, {} failed, {:.1} total tokens, {:.1}s model load",
        stats.total_prompts,
        stats.successful,
        stats.failed,
        stats.total_tokens_generated,
        stats.model_load_ms / 1000.0,
    );

    if stats.failed > 0 {
        eprintln!(
            "Warning: {} of {} prompts failed",
            stats.failed, stats.total_prompts
        );
    }

    Ok(())
}

/// Print benchmark results with optional JSON output.
fn print_benchmark_results(
    result: &RunResult,
    source: &str,
    output_format: &str,
    max_tokens: usize,
) {
    let tokens_generated = result.tokens_generated.unwrap_or(max_tokens);
    let tok_per_sec = if result.duration_secs > 0.0 {
        tokens_generated as f64 / result.duration_secs
    } else {
        0.0
    };

    println!();
    println!("{}", "=== Benchmark Results ===".cyan().bold());
    println!("tok/s: {:.1}", tok_per_sec);
    println!("tokens: {}", tokens_generated);
    println!("latency: {:.2}ms", result.duration_secs * 1000.0);
    println!("model: {}", source);
    println!();

    if output_format == "json" {
        println!(
            r#"{{"tok_s": {:.1}, "tokens": {}, "latency_ms": {:.2}}}"#,
            tok_per_sec,
            tokens_generated,
            result.duration_secs * 1000.0
        );
    }
}

/// #3720: the three outcomes a consumer must tell apart. `Refused` means the run was declined on
/// purpose (a forced accelerator that did not run, a constraint that rejected the output);
/// `Failed` means it ran and produced nothing usable. Both are `is_error`; neither is `Ok`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RunStatus {
    Ok,
    Refused,
    Failed,
}

impl RunStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Refused => "refused",
            Self::Failed => "failed",
        }
    }
}

/// An empty completion is a failure, not an answer: trimmed text with nothing in it.
fn is_empty_completion(result: &RunResult) -> bool {
    result.text.trim().is_empty()
}

fn run_status(result: &RunResult, accel_forced: bool) -> RunStatus {
    if result.constraint_refusal.is_some() || (accel_forced && result.used_gpu == Some(false)) {
        RunStatus::Refused
    } else if is_empty_completion(result) {
        RunStatus::Failed
    } else {
        RunStatus::Ok
    }
}

/// `{kind, message, exit_code}` when the run is not `ok`, `null` otherwise. The exit code is the
/// one the process exits with, so a consumer can read it without waiting for the process.
fn run_error_json(result: &RunResult, accel_forced: bool) -> serde_json::Value {
    use crate::error::CliError;
    // The accelerator refusal is checked first because `reconcile_accelerator` runs before the
    // constraint refusal in `reconcile_and_emit`: when both fire, the process exits with the
    // accelerator's code, so the document must name that one. Codes come from `CliError`, so a
    // remap in error.rs reaches the document; the one literal is the unreachable no-refusal fallback below.
    let accel_refused = accel_forced && result.used_gpu == Some(false);
    let (kind, message, exit_code) = match run_status(result, accel_forced) {
        RunStatus::Ok => return serde_json::Value::Null,
        RunStatus::Refused if accel_refused => {
            let message = "an accelerator was forced and the run did not use it".to_string();
            let code = CliError::BackendUnavailable(message.clone()).exit_code_value();
            ("backend_unavailable", message, code)
        }
        RunStatus::Refused => {
            // `run_status` is Refused only for an accelerator or a constraint refusal, so a
            // missing refusal here cannot happen; the fallback is 15, ConstraintRefused's code in
            // error.rs. The message is the refusal's own, as in the constraint-refused document above.
            let message = result.constraint_refusal.as_ref().map_or_else(
                || "the constrained output was refused after it was produced".to_string(),
                |r| r.message.clone(),
            );
            let code = result
                .constraint_refusal
                .clone()
                .map_or(15, |r| CliError::ConstraintRefused(r).exit_code_value());
            ("constraint_refused", message, code)
        }
        RunStatus::Failed => {
            let message = "the model produced no text".to_string();
            let code = CliError::InferenceFailed(message.clone()).exit_code_value();
            ("empty_completion", message, code)
        }
    };
    serde_json::json!({"kind": kind, "message": message, "exit_code": exit_code})
}

/// A machine surface that printed an empty completion exits with the inference-failure code, so
/// the exit status and the document agree. Other non-ok states are already errors upstream.
fn empty_completion_exit(result: &RunResult, accel_forced: bool) -> Result<()> {
    if run_status(result, accel_forced) == RunStatus::Failed {
        return Err(crate::error::CliError::InferenceFailed(
            "empty completion: the model produced no text (#3720)".to_string(),
        ));
    }
    Ok(())
}

/// #3720: lowercase hex SHA-256 of a file, streamed so a multi-GB model is never held in memory.
fn sha256_file_hex(path: &std::path::Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// #3720: `model_digest` is the SHA-256 of the weights file named by `source`; `null` when the
/// source is not a local file, never a guess. Known limit: a hub id or registry name resolves to
/// a cached file only later in `run`, so it reads `null` here; threading the resolved path
/// through is follow-up work, together with the `serve` surface of the same ticket.
/// The digest hashes the WHOLE file in 1 MiB reads (no mmap): one sequential pass over the weights
/// after the run has finished. Full-file SHA-256 is chosen over a header or sampled hash because a
/// partial hash could not tell two quantisations of one model apart. An unreadable file reads `null`.
fn with_model_digest(mut json: serde_json::Value, source: &str) -> serde_json::Value {
    let path = std::path::Path::new(source);
    let digest = if path.is_file() {
        sha256_file_hex(path).ok()
    } else {
        None
    };
    if let Some(obj) = json.as_object_mut() {
        obj.insert("model_digest".to_string(), serde_json::json!(digest));
    }
    json
}

#[cfg(test)]
#[path = "run_entry_banner_tests.rs"]
mod banner_tests;
#[cfg(test)]
#[path = "run_entry_stream_tests.rs"]
mod stream_tests;
