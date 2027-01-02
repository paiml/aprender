/// Dispatch core commands (run, serve, inspection, format operations).
///
/// Delegates to sub-dispatchers to keep cyclomatic complexity below 10 per function.
fn dispatch_core_command(cli: &Cli) -> Option<Result<(), CliError>> {
    contract_pre_side_effect_classification!();
    contract_pre_dispatch_completeness!();
    contract_pre_output_format_fidelity!();
    // #3745 S1: the gate input, answered before any command that loads a model.
    if matches!(cli.command.as_ref(), Commands::Surface) {
        return Some(crate::surface::run());
    }

    // Try runtime commands first (check, run, serve)
    if let Some(result) = dispatch_runtime_commands(cli) {
        return Some(result);
    }

    // Try inspection commands (inspect, debug, validate, lint, explain, canary)
    if let Some(result) = dispatch_inspection_commands(cli) {
        return Some(result);
    }

    // Try diagnostic commands (trace, tensors, diff)
    if let Some(result) = dispatch_diagnostic_commands(cli) {
        return Some(result);
    }

    // Try format commands (export, import, convert, quantize)
    if let Some(result) = dispatch_format_commands(cli) {
        return Some(result);
    }

    // Try model management commands (merge, finetune, prune, distill, pull, list, rm, tui)
    if let Some(result) = dispatch_model_commands(cli) {
        contract_post_side_effect_classification!(&());
        contract_post_output_format_fidelity!(&());
        return Some(result);
    }

    // Sibling CLIs whose whole command surface used to be reachable only from
    // their own binary (trueno-rag, trueno-zram).
    if let Some(result) = dispatch_sibling_cli_commands(cli) {
        return Some(result);
    }

    // Monorepo management (publish, shims, audit, archive) — dev-only
    #[cfg(feature = "dev")]
    if let Commands::Mono(command) = cli.command.as_ref() {
        return Some(crate::commands::mono::run(command.clone()));
    }

    contract_post_side_effect_classification!(&());
    contract_post_output_format_fidelity!(&());
    None
}

/// Dispatch the commands whose implementation lives in a sibling crate's CLI
/// library: `apr rag` -> `aprender_rag_cli`, `apr zram` -> `aprender_zram_cli`.
///
/// Each arm calls the SAME `dispatch` function the standalone binary calls, so
/// `apr rag index` and `aprender-rag index` cannot drift apart. Before this, both
/// command enums lived in a `main.rs`, which is importable by nothing -- the
/// separate binary was the only way to reach any of it.
fn dispatch_sibling_cli_commands(cli: &Cli) -> Option<Result<(), CliError>> {
    match cli.command.as_ref() {
        Commands::Rag(command) => Some(
            aprender_rag_cli::dispatch(command.clone())
                .map_err(|e| CliError::ValidationFailed(format!("rag: {e}"))),
        ),
        Commands::Zram(command) => {
            let format = if cli.json {
                aprender_zram_cli::output::OutputFormat::Json
            } else {
                aprender_zram_cli::output::OutputFormat::Table
            };
            Some(
                aprender_zram_cli::dispatch(command, format)
                    .map_err(|e| CliError::ValidationFailed(format!("zram: {e}"))),
            )
        }
        Commands::Sim(command) => {
            // #2493 and #2527 each converted simular to clap independently and
            // chose different type names; the batch takes #2527's (richer case
            // table, and it owns the parser ban). Its root is `Cli` with an
            // Option<Commands>, not `Args` with a bare `command`.
            let code = simular::cli::run_cli(simular::cli::Cli {
                command: Some(command.clone()),
            });
            Some(if code == std::process::ExitCode::SUCCESS {
                Ok(())
            } else {
                Err(CliError::ValidationFailed("sim command failed".to_string()))
            })
        }
        Commands::Cgp(command) => Some(
            cgp::cli::dispatch(command.clone(), cli.json)
                .map_err(|e| CliError::ValidationFailed(format!("cgp: {e}"))),
        ),
        Commands::PtxDebug(command) => Some(ptx_debug_result(trueno_ptx_debug::run::run(
            command.clone(),
        ))),
        Commands::Pv(command) => Some(pv_result(command)),
        #[cfg(feature = "visualization")]
        Commands::Plot(args) => Some(plot_result(args, cli.json, cli.quiet)),
        Commands::Readme(action) => Some(readme_result(action)),
        #[cfg(feature = "visualization")]
        Commands::Map(MapCommand::Bundle(args)) => Some(map_bundle_result(args, cli.json)),
        Commands::Bio(command) => Some(crate::commands::bio::run(command, cli.json, cli.quiet)),
        Commands::Project(command) => Some(crate::commands::project::run(command, cli.json)),
        Commands::Critic(command) => {
            Some(crate::commands::critic::run(command, cli.json, cli.quiet))
        }
        _ => None,
    }
}

/// `apr pv` / `apr contract` dispatches through `aprender_contracts_cli::dispatch_exit_code`,
/// preserving standalone `pv`'s exact `{verdict}: {e}` stderr and exit codes (0 / 1 / 2).
fn pv_result(command: &aprender_contracts_cli::cli::Commands) -> Result<(), CliError> {
    let code = aprender_contracts_cli::dispatch_exit_code(command.clone());
    if code == 0 {
        return Ok(());
    }
    std::process::exit(code)
}

/// `apr readme` exits 0 · 1 violations · 2 usage or unmeasured, run in the current directory.
fn readme_result(action: &aprender_contracts_cli::readme_apr::Action) -> Result<(), CliError> {
    let (code, text) = aprender_contracts_cli::readme_apr::run(action, std::path::Path::new("."));
    if code == 0 {
        println!("{text}");
        return Ok(());
    }
    eprintln!("{text}");
    std::process::exit(i32::from(code))
}

/// `apr map bundle` (APR-MAP-001 MAP-4): `trueno_viz::bundle::cli` builds and writes the bundle;
/// this only passes the paths through and prints its report: text, or one JSON object under
/// `--json`. Every refusal names the offending path or input; a write failure exits as I/O.
#[cfg(feature = "visualization")]
fn map_bundle_result(args: &MapBundleFlags, json: bool) -> Result<(), CliError> {
    let value_columns = batuta_common::cli_roles::strings(&args.values);
    let summary =
        trueno_viz::bundle::cli::run_map_bundle(&trueno_viz::bundle::cli::MapBundleArgs {
            shapes: args.shapes.as_path(),
            topojson: args.topojson,
            join_property: args.join.as_str(),
            csv: args.csv.as_path(),
            key_column: args.key.as_str(),
            value_columns: &value_columns,
            hex_radius: args.hex_radius,
            out: args.out.as_path(),
            force: args.force,
        })
        .map_err(map_bundle_error_to_cli)?;
    // No `quiet` parameter: the crate-wide print macros already drop text under --quiet, and
    // --quiet never suppresses --json (contracts/apr-global-verbosity-wiring-v1.yaml).
    if json {
        println!("{}", map_bundle_summary_json(&summary));
    } else {
        print!("{}", summary.render());
    }
    Ok(())
}

/// The `--json` report: one object, the parts in manifest order and the eager gzip total.
#[cfg(feature = "visualization")]
fn map_bundle_summary_json(summary: &trueno_viz::bundle::cli::Summary) -> serde_json::Value {
    use trueno_viz::bundle::manifest::PartKind;
    let parts: Vec<serde_json::Value> = summary
        .parts
        .iter()
        .map(|p| {
            let kind = match p.kind {
                PartKind::Eager => "eager",
                PartKind::Lazy => "lazy",
            };
            serde_json::json!({"name": p.name, "kind": kind, "bytes": p.bytes, "rows": p.rows})
        })
        .collect();
    serde_json::json!({"parts": parts, "eager_gzip_bytes": summary.eager_gzip_bytes})
}

/// A refused input or flag is `InvalidInput` (4). A file that could not be written is an I/O
/// failure (7), named by path, so a full disk is not reported as a bad argument.
#[cfg(feature = "visualization")]
fn map_bundle_error_to_cli(e: trueno_viz::bundle::cli::MapBundleError) -> CliError {
    use trueno_viz::bundle::cli::MapBundleError;
    match e {
        MapBundleError::Refused(e) => CliError::InvalidInput(format!("map bundle: {e}")),
        MapBundleError::Write { path, source } => CliError::Io(std::io::Error::new(
            source.kind(),
            format!("map bundle: cannot write {}: {source}", path.display()),
        )),
    }
}

/// `apr plot` (#6991): the proven-only verb, run from the `plot_cli` library function, so
/// the grammar cannot drift from the contract. The plot goes to stdout; a refusal names what is not
/// proven and exits non-zero.
#[cfg(feature = "visualization")]
fn plot_result(
    args: &trueno_viz::plot_cli::cli::PlotFlags,
    json: bool,
    quiet: bool,
) -> Result<(), CliError> {
    // The plot is the output and has no JSON form; a flag that would change the output is
    // refused, not accepted and ignored.
    for (on, flag) in [(json, "--json"), (quiet, "--quiet")] {
        if on {
            return Err(CliError::ValidationFailed(format!(
                "plot: {flag} is not supported; the plot goes to stdout"
            )));
        }
    }
    let env = trueno_viz::plot_cli::Env::from_process();
    let (mut out, mut err) = (std::io::stdout().lock(), std::io::stderr().lock());
    trueno_viz::plot_cli::cli::run(args, &env, &mut out, &mut err).map_err(plot_error_to_cli)
}

/// Keep `plot_cli`'s usage/failed split (PMAT-7082) on apr's existing exit codes: a command the verb
/// does not take is `ValidationFailed` (5, as the `--json` refusal above); a bad or unreadable input
/// is `InvalidInput` (4, "the input could not be parsed"). No new code, no contract change.
#[cfg(feature = "visualization")]
fn plot_error_to_cli(e: trueno_viz::plot_cli::PlotError) -> CliError {
    use trueno_viz::plot_cli::PlotError;
    match e {
        PlotError::Usage(m) => CliError::ValidationFailed(format!("plot: {m}")),
        PlotError::Failed(m) => CliError::InvalidInput(format!("plot: {m}")),
    }
}

/// #3604: `--revalidate` reaches the F2 hybrid guard through the same env seam the guard already
/// reads `SKIP_PARITY_GATE` from (`realizar::gguf::f2_receipt::revalidate_requested`). Chosen over
/// threading a bool through `run_entry::run`'s 37 positional parameters and the six forward
/// signatures that #3606 is changing at the same time; the flag is still a flag to the user, and
/// the guard prints `--revalidate` as its reason when it fires. (Extracted from
/// `dispatch_runtime_commands` unchanged, to keep it under the complexity ratchet.)
/// Map an `apr ptx-debug` outcome onto apr's error type (#4062).
///
/// The standalone binary exits 1/2/3 for its analysis verdict (score < 90,
/// score < `--min-score`, critical bugs). apr has one exit-code convention, so
/// every non-zero verdict becomes a validation failure (exit 5) whose message
/// names the verdict — a failing analysis must never exit 0.
fn ptx_debug_result(outcome: Result<i32, String>) -> Result<(), CliError> {
    let verdict = match outcome {
        Ok(0) => return Ok(()),
        Ok(1) => "score below 90",
        Ok(2) => "score below --min-score",
        Ok(3) => "critical bugs present",
        Ok(_) => "analysis failed",
        Err(e) => return Err(CliError::ValidationFailed(format!("ptx-debug: {e}"))),
    };
    Err(CliError::ValidationFailed(format!("ptx-debug: {verdict}")))
}

fn request_f2_revalidate(revalidate: bool) {
    if revalidate {
        // SAFETY-BY-ORDER: set before any inference thread exists; the
        // only reader is the guard, on this process.
        std::env::set_var("APR_F2_REVALIDATE", "1");
    }
}

/// #3602: classify an `apr run` request ONCE, with the same tested classifier the registry uses.
/// `after_generation` refuses to report a forced accelerator that fell to CPU as success; before
/// this it had no production caller at all, so `apr run --gpu` on a model the GPU gate rejects
/// printed a result and exited 0. (Extracted from `dispatch_runtime_commands` unchanged.)
fn run_accelerator_forced(gpu: bool, no_gpu: bool, backend: Option<&str>) -> bool {
    matches!(
        crate::registry::Request {
            gpu,
            no_gpu,
            backend,
            // `apr run` exposes no `--gpu-layers` (see `Commands::Run`
            // in commands_enum.rs — it carries `gpu` and `no_gpu` and
            // nothing else); that flag belongs to `apr serve`. So this
            // is ABSENT for this surface, not a placeholder to fill in.
            layers_want_accelerator: false,
        }
        .wanted(),
        crate::registry::Wanted::Kind(_) | crate::registry::Wanted::AnyAccelerator
    )
}

/// GH-614: announce a `--backend` override, and refuse `--backend cuda` on a build
/// without the `cuda` feature (FALSIFY-BACKEND-CUDA-HONESTY-001). Extracted from
/// `dispatch_runtime_commands` unchanged, to keep that function under the complexity
/// ratchet.
#[cfg(feature = "inference")]
pub(crate) fn check_run_backend(backend: Option<&str>) -> Result<(), CliError> {
    check_run_backend_with_registry(
        backend,
        crate::registry::current().map_err(|e| e.to_string()),
        &mut std::io::stderr(),
    )
}

/// The same check without `inference`: there is no registry crate and nothing but cpu is
/// compiled (see `registry.rs`), so every other backend is refused by name.
#[cfg(not(feature = "inference"))]
pub(crate) fn check_run_backend(backend: Option<&str>) -> Result<(), CliError> {
    refuse_cuda_not_compiled(backend)?;
    match backend {
        None | Some("cpu") => Ok(()),
        Some(b) => Err(crate::registry::not_compiled(&format!("--backend {b}"), b)),
    }
}

#[cfg(feature = "inference")]
#[rustfmt::skip]
pub(crate) fn check_run_backend_with_registry(backend: Option<&str>, reg: std::result::Result<&trueno::registry::BackendRegistry, String>, out: &mut impl std::io::Write) -> Result<(), CliError> {
    if let Some(b) = backend {
        if b.eq_ignore_ascii_case("rocm") || b.eq_ignore_ascii_case("hip") {
            let arch_env = std::env::var("APR_AMD_GCN_ARCH").ok();
            let route = crate::commands::amd_dispatch::check_rocm_backend(arch_env.as_deref(), reg)?;
            let _ = writeln!(out, "Backend override: {b} ({route:?})");
        } else if b != "cpu" {
            let _ = writeln!(out, "Backend override: {b}");
        }
    }
    refuse_cuda_not_compiled(backend)
}

/// `--backend cuda` on a build without the `cuda` feature.
fn refuse_cuda_not_compiled(backend: Option<&str>) -> Result<(), CliError> {
    // FALSIFY-BACKEND-CUDA-HONESTY-001: refuse `--backend cuda` on a build
    // that has no CUDA compiled in, instead of silently serving wgpu/CPU.
    //
    // The CUDA generate path is behind `#[cfg(feature = "cuda")]`
    // (aprender-serve/src/infer/gguf_gpu_generate.rs:356). On a build without
    // that feature the whole block VANISHES, control falls through to the
    // GH-559 wgpu fallback, and the run prints:
    //     Backend override: cuda
    //     Backend: wgpu (Vulkan)
    // wgpu then fails its own cpu-parity gate (cosine 0.884 < 0.99) and
    // degrades again — ~20 tok/s where CUDA gives ~400. Measured 2026-07-27
    // on an RTX 4090 with nvcc 12.8 present, so this is NOT a
    // missing-hardware case; it is a build that cannot honour the flag
    // reporting success anyway.
    //
    // This silently invalidates any measurement taken through it. The
    // Pillar-4 decode beat run against such a binary reports
    // `ratio_median=0.070x` and a BEAT-REGRESSION panic — a fabricated 14x
    // regression with nothing wrong in apr's decode path.
    //
    // A 20x silent downgrade is never what the caller asked for. Fail.
    //
    // NOTE: this checks build capability only. When CUDA *is* compiled in
    // but fails at runtime (e.g. the Blackwell sm_121 JIT), the GH-559
    // wgpu fallback is deliberate and stays.
    if backend == Some("cuda") && !cfg!(feature = "cuda") {
        return Err(CliError::ValidationFailed(
            "--backend cuda requested, but this `apr` was built WITHOUT the \
`cuda` feature, so the CUDA backend does not exist in this binary. \
Refusing to silently fall back to wgpu/CPU: that path is ~20x slower \
(~20 tok/s vs ~400) and makes any throughput measurement taken through it \
meaningless. Rebuild with CUDA: `cargo build --release --features cuda` \
(the root facade) or `cargo build --release -p apr-cli --features cuda` \
(what the nightly CUDA asset builds). Both `apr` binaries run the same \
`apr_cli::cli_main`. To run on this build anyway, pass `--backend cpu` \
or drop `--backend`."
                .to_string(),
        ));
    }
    Ok(())
}

/// Batch JSONL mode: load the model once and process every prompt. #10159: forwards
/// `--thinking on|off` and `--json-schema`/`--grammar` into the batch path. #4026: the
/// batch path records no per-step logprobs, so `--logprobs K` > 0 is refused by name.
#[cfg(feature = "inference")]
#[allow(clippy::too_many_arguments)]
fn run_batch_jsonl(
    source: &str,
    batch_file: &std::path::Path,
    thinking: Option<bool>,
    logprobs_top_k: usize,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    no_gpu: bool,
    verbose: bool,
    constraint: &commands::run::ConstraintArgs,
) -> Result<(), CliError> {
    if logprobs_top_k > 0 {
        return Err(CliError::ValidationFailed(format!(
            "--logprobs {logprobs_top_k} is not supported with --batch-jsonl (#4026): the \
batch path records no per-step logprobs. Run each prompt through \
`apr run --json --logprobs {logprobs_top_k}` instead."
        )));
    }
    run::run_batch(
        source,
        batch_file,
        max_tokens,
        temperature,
        top_k,
        no_gpu,
        verbose,
        thinking,
        constraint,
    )
}

/// `apr run`'s accelerator checks, before anything loads: the backend, PERF-021's refusal,
/// and the resulting `(effective_no_gpu, accel_forced)`.
fn run_accel_plan(
    gpu: bool,
    no_gpu: bool,
    backend: Option<&str>,
) -> Result<(bool, bool), CliError> {
    // GH-614: --backend cpu forces CPU-only inference
    let backend_forces_cpu = backend == Some("cpu");
    check_run_backend(backend)?;
    // PERF-021: `apr run` is the surface #2696 was MEASURED through —
    // 15.7 tok/s decode, 0.099x llama.cpp — and it was the surface with
    // no guard. The jidoka refusal landed only on `apr serve`, one
    // command over from where the defect was recorded.
    //
    // Placed ABOVE `effective_no_gpu` and above the `batch_jsonl` early
    // return in the caller: that return bypasses `dispatch_run` entirely, so a
    // check any lower is skipped by `apr run --gpu --batch-jsonl f.jsonl`.
    crate::accel::ensure_available(gpu && !no_gpu, &crate::accel::asked_flag(gpu, backend))?;

    let accel_forced = run_accelerator_forced(gpu, no_gpu, backend);

    // GH-326: --gpu overrides --no-gpu when both specified
    let effective_no_gpu = if gpu {
        false
    } else {
        no_gpu || backend_forces_cpu
    };
    Ok((effective_no_gpu, accel_forced))
}

/// Dispatch runtime commands: check, run, serve.
fn dispatch_runtime_commands(cli: &Cli) -> Option<Result<(), CliError>> {
    Some(match cli.command.as_ref() {
        // GH-685: forward cli.verbose to check
        Commands::Check { file, no_gpu, json } => crate::error::resolve_model_path(file)
            .and_then(|r| commands::check::run(&r, *no_gpu, *json || cli.json, cli.verbose)),
        Commands::Run { .. } => return dispatch_run_command(cli),

        Commands::Serve { command } => dispatch_serve_command(command, cli),

        // PMAT-182: apr code — sovereign coding assistant
        Commands::Code {
            model,
            project,
            resume,
            prompt,
            print,
            max_turns,
            manifest,
            emit_trace,
            output_format,
            input_format,
            no_gpu,
            gpu: _,
            max_tokens,
            thinking,
        } => dispatch_code_command(CodeArgs {
            model: &model.as_deref().map(Path::to_path_buf),
            project,
            resume: &resume.as_ref().map(|r| r.as_ref().map(FreeText::to_string)),
            prompt: &batuta_common::cli_roles::strings(prompt),
            print: *print,
            max_turns: *max_turns,
            manifest: &manifest.as_deref().map(Path::to_path_buf),
            emit_trace: &emit_trace.as_deref().map(Path::to_path_buf),
            output_format: *output_format,
            input_format: *input_format,
            no_gpu: *no_gpu,
            max_tokens: *max_tokens,
            think: thinking.as_deref(),
        }),

        _ => return None,
    })
}

/// `apr run`, split out of [`dispatch_runtime_commands`] unchanged except that the batch
/// path now gets `--logprobs` to refuse (#4026): inline, this arm held that function's
/// cognitive complexity at 34 against the pre-commit ceiling of 25. `None` for any other
/// command.
fn dispatch_run_command(cli: &Cli) -> Option<Result<(), CliError>> {
    let Commands::Run {
        source,
        positional_prompt,
        input,
        prompt,
        max_tokens,
        stream,
        language,
        task,
        format,
        no_gpu,
        gpu,
        revalidate,
        offline,
        benchmark,
        trace,
        trace_steps,
        trace_verbose,
        trace_output,
        trace_level,
        trace_payload,
        profile,
        temperature,
        top_k,
        top_p,
        seed,
        repeat_penalty,
        repeat_last_n,
        logprobs,
        chat,
        split_prompt,
        batch_jsonl,
        verbose,
        backend: BackendArg { backend },
        thinking,
        json_schema,
        grammar,
    } = cli.command.as_ref()
    else {
        return None;
    };
    // #3793: --json-schema / --grammar, as given; read and checked before the model loads
    let constraint = commands::run::ConstraintArgs {
        json_schema: json_schema.as_deref().map(str::to_owned),
        grammar: grammar.as_deref().map(str::to_owned),
    };
    // #7331: the known-unrunnable refusal comes first on EVERY run entry (exit 12): above
    // the accelerator plan (exit 5 / 14) and the `--batch-jsonl` early return.
    if let Err(e) = commands::run::refuse_known_checkpoint(source) {
        return Some(Err(e));
    }
    request_f2_revalidate(*revalidate);
    // Above the `batch_jsonl` early return below (see `run_accel_plan`).
    let (effective_no_gpu, accel_forced) = match run_accel_plan(*gpu, *no_gpu, backend.as_deref()) {
        Ok(plan) => plan,
        Err(e) => return Some(Err(e)),
    };

    // Batch JSONL mode: load model once, process all prompts
    #[cfg(feature = "inference")]
    if let Some(ref batch_file) = batch_jsonl {
        return Some(run_batch_jsonl(
            source,
            batch_file,
            thinking.mode(),
            *logprobs,
            *max_tokens,
            *temperature,
            *top_k,
            effective_no_gpu,
            *verbose || cli.verbose,
            &constraint,
        ));
    }

    // GH-240: merge global --json flag into output format
    let effective_format = if cli.json { "json" } else { format.as_str() };
    let trace_steps = trace_steps
        .as_deref()
        .map(batuta_common::cli_roles::strings);
    Some(dispatch_run(
        source,
        positional_prompt.as_ref().map(PromptText::as_string),
        input.as_deref(),
        prompt.as_ref().map(PromptText::as_string),
        *max_tokens,
        *stream,
        language.as_deref(),
        task.as_deref(),
        effective_format,
        effective_no_gpu,
        accel_forced,
        backend.as_deref(),
        *offline,
        *benchmark,
        *verbose || cli.verbose,
        *trace,
        *trace_payload,
        trace_steps.as_deref(),
        *trace_verbose,
        trace_output.as_deref().map(Path::to_path_buf),
        trace_level.as_str(),
        *profile,
        *chat,
        // PMAT-496: Sampling parameters — no longer silently dropped
        *temperature,
        *top_k,
        *top_p,
        *seed,
        *repeat_penalty,
        *repeat_last_n,
        *split_prompt,
        thinking.mode(),
        *logprobs,
        constraint,
    ))
}

/// Borrowed view of the parsed `apr code` flags, so [`dispatch_code_command`]
/// takes one argument instead of ten.
struct CodeArgs<'a> {
    model: &'a Option<PathBuf>,
    project: &'a Path,
    resume: &'a Option<Option<String>>,
    prompt: &'a [String],
    print: bool,
    max_turns: u32,
    manifest: &'a Option<PathBuf>,
    emit_trace: &'a Option<PathBuf>,
    output_format: crate::CodeOutputFormat,
    input_format: crate::CodeInputFormat,
    no_gpu: bool,
    max_tokens: Option<u32>,
    think: Option<&'a str>,
}

/// Dispatch `apr code` (PMAT-182): the sovereign coding assistant.
///
/// Split out of `dispatch_runtime_commands` so the start-up guard below does
/// not add to that already-oversized match arm's cognitive complexity.
fn dispatch_code_command(args: CodeArgs<'_>) -> Result<(), CliError> {
    // #2607: `apr code` with NO arguments and a stdin that is not a terminal
    // used to auto-discover the largest local GGUF and spawn an `apr serve`
    // child for it. Print help instead — and print it BEFORE `cmd_code` runs,
    // so nothing is discovered and nothing is spawned. `cmd_code` refuses the
    // same shape on its own (it is a public library API); this exists so the
    // operator sees the real clap help for the subcommand, not a bare error.
    if batuta::agent::code::CodeInvocation::from_args(
        args.prompt,
        args.print,
        args.model.as_ref(),
        args.manifest.as_ref(),
        args.resume.as_ref(),
    )
    .wants_help()
    {
        print_code_help_and_exit();
    }
    // APR-EMBED-001 EG-5 (I-3): a named embedding model is refused by kind before the serve child
    // is spawned. A discovered model reaches `apr serve`, which refuses it the same way.
    if let Some(model) = args.model {
        crate::commands::model_kind_gate::refuse_non_generative_path(model, "code")?;
    }
    // PMAT-CODE-OUTPUT-FORMAT-001 / PMAT-CODE-INPUT-FORMAT-001: forward as
    // `&str` so the orchestrate crate need not depend on the apr-cli
    // ValueEnum types.
    let output_format = match args.output_format {
        crate::CodeOutputFormat::Text => "text",
        crate::CodeOutputFormat::Json => "json",
    };
    let started = std::time::Instant::now();
    // #3978: the serve child's backend, generation length and thinking mode.
    let serve_opts = batuta::agent::code::CodeServeOptions {
        serve: batuta::agent::driver::apr_serve::ServeLaunchOptions {
            backend: if args.no_gpu {
                batuta::agent::driver::apr_serve::ServeBackend::Cpu
            } else {
                batuta::agent::driver::apr_serve::ServeBackend::Gpu
            },
            max_tokens: args.max_tokens,
            // #3723: sent per request as chat_template_kwargs.enable_thinking.
            think: args.think.map(|t| t == "on"),
        },
        think: args.think.map(|t| t == "on"),
    };
    batuta::agent::code::cmd_code_with(
        args.model.clone(),
        args.project.to_path_buf(),
        args.resume.clone(),
        args.prompt.to_vec(),
        args.print,
        args.max_turns,
        args.manifest.clone(),
        args.emit_trace.clone(),
        output_format,
        match args.input_format {
            crate::CodeInputFormat::Text => "text",
            crate::CodeInputFormat::Json => "json",
        },
        serve_opts,
    )
    .map_err(|e| {
        let err = CliError::Aprender(e.to_string());
        // #3775: an error cmd_code returns still owes a -p json run its one
        // JSON document, carrying the exit code this error becomes.
        batuta::agent::code::emit_error_document(
            args.print,
            args.prompt,
            output_format,
            &e,
            i32::from(err.exit_code_value()),
            started.elapsed(),
        );
        err
    })
}

/// #2607: render the real `apr code --help` and leave, without running the
/// agent.
///
/// The exit status is clap's usage-error code (2), the same one
/// `apr code --nonsense` produces, so a script cannot mistake "I did nothing,
/// here is how to use me" for a completed run. Help goes to stderr for the
/// same reason: stdout of `apr code` is the assistant's answer.
fn print_code_help_and_exit() -> ! {
    let mut root = <Cli as clap::CommandFactory>::command();
    if let Some(sub) = root.find_subcommand_mut("code") {
        eprintln!("{}", sub.render_help());
    }
    eprintln!("{}", batuta::agent::code::NO_ARG_NON_INTERACTIVE);
    std::process::exit(2);
}

/// Dispatch `apr debug`: either the file dump or a debug subcommand.
///
/// aprender#2377 finding 3: `embed-viz-lint`'s help documented
/// `apr debug embed-viz` and no such subcommand existed. `file` is now optional
/// because a subcommand supplies its own input, and `apr debug` with neither
/// must REFUSE rather than dump nothing and exit 0.
fn dispatch_debug(
    cli: &Cli,
    file: Option<&Path>,
    action: Option<&DebugCommands>,
    flags: (bool, bool, bool, usize),
) -> Result<(), CliError> {
    if let Some(DebugCommands::EmbedViz {
        model,
        tensor,
        projection,
        seed,
        limit,
        tokens,
        output,
        force,
    }) = action
    {
        return commands::embed_viz::run(&commands::embed_viz::EmbedVizArgs {
            model: model.to_path_buf(),
            tensor: tensor.as_deref().map(str::to_string),
            projection: *projection,
            seed: *seed,
            limit: *limit,
            tokens: tokens.as_deref().map(Path::to_path_buf),
            output: output.as_deref().map(Path::to_path_buf),
            force: *force,
        });
    }
    let file = file.ok_or_else(|| {
        CliError::ValidationFailed(
            "apr debug: needs a model FILE (`apr debug model.apr`) or a subcommand \
             (`apr debug embed-viz --model model.apr`)"
                .to_string(),
        )
    })?;
    let (drama, hex, strings, limit) = flags;
    let (j, verb) = (cli.json, cli.verbose);
    crate::pipe::with_stdin_support(file, |p| debug::run(p, drama, hex, strings, limit, j, verb))
}

/// Dispatch inspection commands: inspect, debug, validate, lint, explain, canary.
#[allow(clippy::many_single_char_names)]
fn dispatch_inspection_commands(cli: &Cli) -> Option<Result<(), CliError>> {
    contract_pre_no_side_effects!();
    contract_pre_idempotent_inspection!();
    contract_pre_idempotent_output!();
    let result = match cli.command.as_ref() {
        Commands::Inspect {
            file,
            vocab,
            filters,
            weights,
            json,
            quality,
            no_weights,
        } => {
            let (v, f, w, j, q) = (*vocab, *filters, *weights, *json || cli.json, *quality);
            crate::invocation_context::live_budget_from_env().and_then(|(budget, gpu)| {
                if *no_weights {
                    // #7330: config + index only; still gated by UMD-01a open_no_weights_invocation.
                    let p: &std::path::Path = file.as_ref();
                    let tok =
                        crate::invocation_context::open_no_weights_invocation(p, budget, gpu)?;
                    crate::commands::inspect_families::run_no_weights(p, j, &tok)
                } else {
                    crate::pipe::with_stdin_support(file, |p| {
                        let (_ctx, tok) =
                            crate::invocation_context::open_local_invocation(p, budget, gpu)?;
                        inspect::run(p, v, f, w, j, q, &tok)
                    })
                }
            })
        }

        // GH-685: forward cli.verbose to debug
        Commands::Debug {
            file,
            action,
            drama,
            hex,
            strings,
            limit,
        } => dispatch_debug(
            cli,
            file.as_deref(),
            action.as_ref(),
            (*drama, *hex, *strings, *limit),
        ),

        Commands::Validate {
            file,
            quality,
            strict,
            min_score,
            checksum,
        } => {
            let (q, s, ms, j, sc, cs) = (
                *quality,
                *strict,
                *min_score,
                cli.json,
                cli.skip_contract,
                *checksum,
            );
            crate::pipe::with_stdin_support(file, |p| {
                validate::run_with_checksum(p, q, s, ms, j, sc, cs)
            })
        }

        Commands::ValidateManifest {
            file,
            artifact,
            live,
        } => {
            let live_check = *live && !cli.offline;
            validate_manifest::run(file, artifact.as_deref(), cli.json, live_check)
        }

        Commands::Lint { file, strict } => {
            let (j, q, st) = (cli.json, cli.quiet, *strict);
            crate::pipe::with_stdin_support(file, |p| lint::run(p, j, q, st))
        }

        Commands::BeatRun { contract, measured } => {
            commands::beat_run::run(contract, *measured, cli.json)
        }

        Commands::Manifest { files, output } => {
            // CRUX-G-05 — SHA-256 manifest of the input file set.
            commands::manifest::run(
                &batuta_common::cli_roles::path_bufs(files),
                output,
                cli.json,
            )
        }
        Commands::Explain {
            code_or_file,
            file,
            tensor,
            kernel,
            json,
            verbose,
            proof_status,
        } => explain::run(
            code_or_file.as_deref().map(str::to_string),
            file.as_deref().map(Path::to_path_buf),
            tensor.as_deref(),
            *kernel,
            *json || cli.json,
            *verbose || cli.verbose,
            *proof_status,
        ),
        Commands::Canary { command } => canary::run(command.clone()),

        _ => return None,
    };
    contract_post_no_side_effects!(&());
    contract_post_idempotent_output!(&());
    Some(result)
}

/// `apr trace --save-tensor` on `r`: the end-to-end save-tensor wrapper for a .apr or a
/// .gguf (`Some`), else a note on stderr and `None`, so the caller falls through to the
/// trace path.
#[cfg(feature = "inference")]
fn dispatch_trace_save_tensor(
    r: &Path,
    stages: &str,
    save_tensor_dir: Option<&Path>,
    save_tensor_layers: &str,
) -> Option<Result<(), CliError>> {
    let ext_lower = r
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext_lower.as_deref() {
        Some("apr") => Some(crate::commands::trace_save_tensor::run_save_tensor_apr(
            r,
            stages,
            save_tensor_dir,
            save_tensor_layers,
        )),
        // M-MOE-SUB-2 step (a) CLI completion: GGUF dispatches
        // to the MoE-traced wireup if the arch is qwen3_moe;
        // dense-GGUF will be wired in SHIP-007 PR-E.
        Some("gguf") => Some(
            crate::commands::trace_save_tensor::run_save_tensor_gguf_moe(
                r,
                stages,
                save_tensor_dir,
                save_tensor_layers,
            ),
        ),
        _ => {
            eprintln!(
                "apr trace --save-tensor: only .apr and .gguf (qwen3_moe arch) \
                 supported today; .safetensors will be wired in SHIP-007 PR-E \
                 (got {})",
                r.display()
            );
            None
        }
    }
}

/// Dispatch `apr trace` (bare model path or `model`/`exec`/`syscall`/`attach`).
fn dispatch_trace_command(cli: &Cli) -> Result<(), CliError> {
    let Commands::Trace {
        subcommand,
        file,
        layer,
        reference,
        json,
        verbose,
        payload,
        diff,
        interactive,
        save_tensor,
        save_tensor_dir,
        save_tensor_layers,
    } = cli.command.as_ref()
    else {
        unreachable!()
    };
    let (f, l, rf, j, v, p, d, i, st, sd, sl) = match subcommand.as_deref() {
        Some(
            sub @ (TraceSubcommand::Exec { .. }
            | TraceSubcommand::Syscall { .. }
            | TraceSubcommand::Attach { .. }),
        ) => return trace::run_renacer(sub),
        Some(TraceSubcommand::Model {
            file: f,
            layer: l,
            reference: r,
            json: j,
            verbose: v,
            payload: p,
            diff: d,
            interactive: i,
            save_tensor: st,
            save_tensor_dir: sd,
            save_tensor_layers: sl,
        }) => (f, l, r, *j, *v, *p, *d, *i, st, sd, sl),
        None => {
            let f = file.as_ref().ok_or_else(|| {
                CliError::ValidationFailed(
                    "apr trace requires a model <FILE> or subcommand (model, exec, syscall, attach)".into(),
                )
            })?;
            (
                f,
                layer,
                reference,
                *json,
                *verbose,
                *payload,
                *diff,
                *interactive,
                save_tensor,
                save_tensor_dir,
                save_tensor_layers,
            )
        }
    };
    let r = crate::error::resolve_model_path(f)?;
    #[cfg(feature = "inference")]
    if let Some(stages) = st.as_deref() {
        if let Some(done) = dispatch_trace_save_tensor(&r, stages, sd.as_deref(), sl) {
            return done;
        }
    }
    #[cfg(not(feature = "inference"))]
    let _ = (st, sd, sl);
    trace::run(
        &r,
        l.as_deref(),
        rf.as_deref(),
        j || cli.json,
        v || cli.verbose,
        p,
        d,
        i,
    )
}

/// Dispatch diagnostic commands: trace, tensors, diff.
fn dispatch_diagnostic_commands(cli: &Cli) -> Option<Result<(), CliError>> {
    Some(match cli.command.as_ref() {
        Commands::Trace { .. } => dispatch_trace_command(cli),

        Commands::Tensors {
            file,
            stats,
            filter,
            limit,
            json,
        } => {
            let (s, f, j, l) = (
                *stats,
                filter.as_deref().map(str::to_owned),
                *json || cli.json,
                *limit,
            );
            crate::pipe::with_stdin_support(file, |p| tensors::run(p, s, f.as_deref(), j, l))
        }

        Commands::Diff { .. } => return dispatch_diff_command(cli),

        _ => return None,
    })
}

/// CRUX-B-20 — render an `apr diff --quant-roundtrip` report.
fn dispatch_quant_roundtrip(
    reference: &std::path::Path,
    quantized: &std::path::Path,
    threshold: f32,
    no_threshold: bool,
    json: bool,
) -> Result<(), CliError> {
    use commands::diff_quant_roundtrip::{build_report, render_tsv};

    // GH-2391: `any_below_threshold` is an OR of `cosine < threshold`. Against a
    // NaN threshold every term is false, so the CRUX-B-20 exit-code gate reports
    // a clean roundtrip for a quantization it never checked.
    commands::threshold_arg::guard_f32("--threshold", threshold, commands::threshold_arg::COSINE)?;

    let report = build_report(reference, quantized, threshold)?;

    if json {
        let serialized = serde_json::to_string_pretty(&report).map_err(|e| {
            CliError::ValidationFailed(format!("serialize quant-roundtrip JSON: {e}"))
        })?;
        println!("{serialized}");
    } else {
        print!("{}", render_tsv(&report));
    }

    // Threshold gate per contract crux-B-20 invariant
    // "exit code ≠ 0 if any tensor cosine < 0.95 (unless --no-threshold)".
    if report.any_below_threshold && !no_threshold {
        return Err(CliError::ValidationFailed(format!(
            "quant-roundtrip: at least one tensor below cosine threshold {threshold}",
        )));
    }
    Ok(())
}

/// Dispatch format operation commands: export, import, convert, quantize.
fn dispatch_format_commands(cli: &Cli) -> Option<Result<(), CliError>> {
    Some(match cli.command.as_ref() {
        Commands::Export {
            file,
            format,
            output,
            quantize,
            list_formats,
            batch,
            json,
            plan,
            force,
        } => {
            match file
                .as_ref()
                .map(|f| crate::error::resolve_model_path(f))
                .transpose()
            {
                Ok(resolved) => export::run(
                    resolved.as_deref(),
                    format,
                    output.as_deref(),
                    quantize.as_deref(),
                    *list_formats,
                    batch.as_deref(),
                    *json || cli.json,
                    *plan,
                    *force,
                ),
                Err(e) => Err(e),
            }
        }
        Commands::Import {
            source,
            output,
            arch,
            quantize,
            strict,
            preserve_q4k,
            tokenizer,
            enforce_provenance,
            allow_no_config,
        } => {
            // GH-666: Reject network sources when --offline is set
            if cli.offline
                && (source.starts_with("hf://")
                    || source.starts_with("http://")
                    || source.starts_with("https://"))
            {
                return Some(Err(crate::error::CliError::NetworkError(format!(
                    "Cannot import from '{}' in --offline mode. Use a local file path.",
                    source
                ))));
            }
            import::run(
                source,
                output.as_deref(),
                Some(arch.as_str()),
                quantize.as_deref(),
                *strict,
                *preserve_q4k,
                tokenizer.as_deref().map(Path::to_path_buf).as_ref(),
                *enforce_provenance,
                *allow_no_config,
                cli.json,
            )
        }
        Commands::Convert {
            file,
            quantize,
            compress,
            output,
            force,
        } => crate::error::resolve_model_path(file).and_then(|r| {
            convert::run(
                &r,
                quantize.as_deref(),
                compress.as_deref(),
                output,
                *force,
                cli.json,
            )
        }),
        Commands::Stamp {
            file,
            license,
            data_source,
            data_license,
            hf_architecture,
            hf_model_type,
            architecture,
            tokenizer_dir,
            output,
            force,
        } => crate::error::resolve_model_path(file).and_then(|r| {
            stamp::run(
                &r,
                license.as_deref(),
                data_source.as_deref(),
                data_license.as_deref(),
                hf_architecture.as_deref(),
                hf_model_type.as_deref(),
                architecture.as_deref(),
                tokenizer_dir.as_deref(),
                output,
                *force,
                cli.json,
            )
        }),
        Commands::Compile {
            file,
            output,
            target,
            quantize,
            release,
            strip,
            lto,
            list_targets,
        } => {
            match file
                .as_ref()
                .map(|f| crate::error::resolve_model_path(f))
                .transpose()
            {
                Ok(resolved) => compile::run(
                    resolved.as_deref(),
                    output.as_deref(),
                    target.as_deref(),
                    quantize.as_deref(),
                    *release,
                    *strip,
                    *lto,
                    *list_targets,
                    cli.json,
                ),
                Err(e) => Err(e),
            }
        }
        Commands::Quantize {
            file,
            scheme,
            output,
            format,
            batch,
            plan,
            force,
        } => crate::error::resolve_model_path(file).and_then(|r| {
            quantize::run(
                &r,
                scheme,
                output.as_deref(),
                format.as_deref(),
                batch.as_deref(),
                *plan,
                *force,
                cli.json,
            )
        }),

        _ => return None,
    })
}

#[cfg(feature = "training")]
#[rustfmt::skip]
pub(crate) fn dispatch_finetune_early_to(cli: &Cli, out: &mut impl std::io::Write) -> Option<Result<(), CliError>> {
    let Commands::ModelOps(ModelOpsCommands::Finetune {
        file, preset, init_recipe, heldout, auto_split, seed, force, lora_plus_ratio, neftune_alpha, loftq_bits, method, rank, lora_alpha, lora_dropout, target_modules, vram, plan, data, output,
        adapter, merge, epochs, learning_rate, model_size, task, num_classes, checkpoint_format,
        oversample, max_seq_len, quantize_nf4, qlora, steps, gpus, gpu_backend, role, bind,
        coordinator, expect_workers, wait_gpu, adapters, adapters_config, experimental_mps,
        gpu_share, profile, recipe,
    }) = cli.command.as_ref() else { return None; };
    if let Some(out_recipe) = init_recipe.as_deref() {
        let Some(preset_name) = preset.as_deref() else {
            return Some(Err(CliError::ValidationFailed(
                "apr finetune --init-recipe requires --preset <NAME>".into(),
            )));
        };
        let Some(train_in) = data.as_deref() else {
            return Some(Err(CliError::ValidationFailed(
                "apr finetune --init-recipe requires --data <TRAIN_JSONL>".into(),
            )));
        };
        let base_path = file
            .as_deref()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| std::path::PathBuf::from("model.apr"));
        let res = commands::finetune_init::run_finetune_init(&commands::finetune_init::FinetuneInitArgs {
            preset: preset_name.to_string(),
            base: base_path,
            train_input: train_in.to_path_buf(),
            heldout: heldout.as_deref().map(Path::to_path_buf),
            auto_split: *auto_split,
            seed: *seed,
            vram_gb: *vram,
            out_recipe: out_recipe.to_path_buf(),
            force: *force,
        });
        return Some(res.map(|r| {
            let _ = writeln!(
                out,
                "Wrote validated apr-recipe-v1 to {} (train={} rows, heldout={} rows)",
                r.recipe_path.display(),
                r.train_rows,
                r.heldout_rows
            );
        }));
    }
    if let Err(e) = reject_unwired_finetune_knobs(*plan, *lora_plus_ratio, *neftune_alpha, *loftq_bits) {
        return Some(Err(e));
    }
    if *qlora || (steps.is_some() && method.eq_ignore_ascii_case("qlora")) {
        let bad = [
            (file.is_some(), "<model>"), (preset.is_some(), "--preset"), (data.is_some(), "--data"), (output.is_some(), "--output"),
            (recipe.is_some(), "--recipe"), (gpus.is_some(), "--gpus"), (gpu_backend != "auto", "--gpu-backend"),
            (*profile, "--profile"), (vram.is_some(), "--vram"), (*wait_gpu != 0, "--wait-gpu"),
            (*experimental_mps, "--experimental-mps"), (*gpu_share != 50, "--gpu-share"),
            (model_size.is_some(), "--model-size"), (checkpoint_format != "auto", "--checkpoint-format"),
            (*quantize_nf4, "--quantize-nf4"), (epochs.is_some(), "--epochs"), (role.is_some(), "--role"),
            (bind.is_some(), "--bind"), (coordinator.is_some(), "--coordinator"),
            (expect_workers.is_some(), "--expect-workers"), (adapter.is_some(), "--adapter"),
            (*merge, "--merge"), (task.is_some(), "--task"), (*num_classes != 5, "--num-classes"),
            (*oversample, "--oversample"), (!adapters.is_empty(), "--adapters"),
            (adapters_config.is_some(), "--adapters-config"), (lora_dropout.is_some(), "--lora-dropout"),
            (target_modules.is_some(), "--target-modules"),
            (!method.eq_ignore_ascii_case("auto") && !method.eq_ignore_ascii_case("qlora"), "--method"),
        ];
        return Some(commands::finetune_qwen4::validate_qwen4_qlora_flags(&bad).and_then(|()| {
            commands::finetune_qwen4::run_qwen4_qlora_cli_to(
                *rank, *lora_alpha, *learning_rate, *max_seq_len, steps.unwrap_or(50), *plan, cli.json, out,
            )
        }));
    }
    if steps.is_some() {
        return Some(Err(CliError::ValidationFailed("apr finetune --steps requires --qlora (or --method qlora)".into())));
    }
    if *profile { eprintln!("StepProfiler enabled for finetune (PMAT-486)"); }
    recipe.as_deref().map(|r| finetune::run_from_recipe(r, &finetune::RecipeRunFlags {
        vram_gb: vram.unwrap_or(16.0), plan_only: *plan, output_path: output.as_deref(), model_size: model_size.as_deref(),
        checkpoint_format, gpus: gpus.as_deref(), gpu_backend, wait_gpu: *wait_gpu,
        json_output: cli.json, experimental_mps: *experimental_mps, gpu_share: *gpu_share,
    }))
}

#[cfg(feature = "training")]
fn reject_unwired_finetune_knobs(
    plan: bool,
    lora_plus_ratio: Option<f64>,
    neftune_alpha: Option<f64>,
    loftq_bits: Option<u8>,
) -> std::result::Result<(), CliError> {
    if plan {
        return Ok(());
    }
    let knob = lora_plus_ratio
        .map(|_| "--lora-plus-ratio")
        .or_else(|| neftune_alpha.map(|_| "--neftune-alpha"))
        .or_else(|| loftq_bits.map(|_| "--loftq-bits"));
    if let Some(flag) = knob {
        return Err(CliError::ValidationFailed(format!(
            "{flag} is validated in apr-recipe-v1 but not yet wired into the selected trainer execution backend (fail-closed; refusing silent drop)"
        )));
    }
    Ok(())
}

/// Dispatch model management commands: merge, finetune, prune, distill, pull, list, rm, tui.
#[provable_contracts_macros::contract(
    "apr-cli-operations-v1",
    equation = "side_effect_classification"
)]
fn dispatch_model_commands(cli: &Cli) -> Option<Result<(), CliError>> {
    contract_pre_output_path_validation!();
    contract_pre_rm_confirmation_gate!();
    #[cfg(feature = "training")]
    if let Some(early) = dispatch_finetune_early_to(cli, &mut std::io::stdout()) {
        return Some(early);
    }
    if let Some(res) = crate::commands::learn::dispatch_to(cli, &mut std::io::stdout()) {
        return Some(res);
    }
    Some(match cli.command.as_ref() {
        Commands::Merge {
            files,
            strategy,
            output,
            weights,
            base_model,
            drop_rate,
            density,
            seed,
            plan,
            force,
        } => {
            let resolved: std::result::Result<Vec<std::path::PathBuf>, _> = files
                .iter()
                .map(|f| crate::error::resolve_model_path(f))
                .collect();
            match resolved {
                Ok(r) => merge::run(
                    &r,
                    strategy,
                    output.as_deref(),
                    weights.clone(),
                    base_model.as_deref().map(Path::to_path_buf),
                    *drop_rate,
                    *density,
                    *seed,
                    cli.json,
                    *plan,
                    *force,
                ),
                Err(e) => Err(e),
            }
        }
        #[cfg(feature = "training")]
        Commands::Gpu { json } => gpu::run(*json || cli.json),
        #[cfg(feature = "training")]
        Commands::ModelOps(ModelOpsCommands::Finetune {
            file,
            preset,
            init_recipe: _,
            heldout: _,
            auto_split: _,
            seed: _,
            force: _,
            lora_plus_ratio: _,
            neftune_alpha: _,
            loftq_bits: _,
            method,
            rank,
            lora_alpha,
            lora_dropout,
            target_modules,
            vram,
            plan,
            data,
            output,
            adapter,
            merge,
            epochs,
            learning_rate,
            model_size,
            task,
            num_classes,
            checkpoint_format,
            oversample,
            max_seq_len,
            quantize_nf4,
            qlora: _,
            steps: _,
            gpus,
            gpu_backend,
            role,
            bind,
            coordinator,
            expect_workers,
            wait_gpu,
            adapters,
            adapters_config,
            experimental_mps,
            gpu_share,
            profile: _,
            recipe: _,
        }) => {
            let resolved_preset = preset.as_deref().map(|preset_name| {
                commands::finetune_preset::resolve_preset_plan(
                    preset_name,
                    &commands::finetune_preset::PresetOverrides {
                        method: Some(method.to_string()),
                        vram_gb: *vram,
                        rank: *rank,
                        lora_alpha: lora_alpha.map(f64::from),
                        learning_rate: *learning_rate,
                        max_seq_len: *max_seq_len,
                        epochs: *epochs,
                        model_size: model_size.as_deref().map(String::from),
                        gpu_backend: Some(gpu_backend.clone()),
                        quantize_nf4: (*quantize_nf4).then_some(true),
                    },
                )
            });
            match resolved_preset.transpose() {
                Ok(Some(resolved)) => finetune::run(
                    file.as_deref(),
                    &resolved.method,
                    Some(resolved.rank),
                    resolved.vram_gb,
                    *plan,
                    data.as_deref(),
                    output.as_deref(),
                    adapter.as_deref(),
                    *merge,
                    resolved.epochs,
                    Some(resolved.learning_rate),
                    Some(resolved.model_size.as_str()),
                    task.as_deref(),
                    *num_classes,
                    checkpoint_format,
                    *oversample,
                    Some(resolved.max_seq_len),
                    resolved.quantize_nf4,
                    gpus.as_deref(),
                    gpu_backend,
                    role.as_deref(),
                    bind.as_deref(),
                    coordinator.as_deref(),
                    *expect_workers,
                    *wait_gpu,
                    &batuta_common::cli_roles::strings(adapters),
                    adapters_config.as_deref(),
                    cli.json,
                    *experimental_mps,
                    *gpu_share,
                    Some(resolved.lora_alpha as f32),
                    *lora_dropout,
                    target_modules.as_deref(),
                ),
                Err(e) => Err(e),
                Ok(None) => finetune::run(
                    file.as_deref(),
                    method,
                    *rank,
                    vram.unwrap_or(16.0),
                    *plan,
                    data.as_deref(),
                    output.as_deref(),
                    adapter.as_deref(),
                    *merge,
                    epochs.unwrap_or(3),
                    *learning_rate,
                    model_size.as_deref(),
                    task.as_deref(),
                    *num_classes,
                    checkpoint_format,
                    *oversample,
                    *max_seq_len,
                    *quantize_nf4,
                    gpus.as_deref(),
                    gpu_backend,
                    role.as_deref(),
                    bind.as_deref(),
                    coordinator.as_deref(),
                    *expect_workers,
                    *wait_gpu,
                    &batuta_common::cli_roles::strings(adapters),
                    adapters_config.as_deref(),
                    cli.json,
                    *experimental_mps,
                    *gpu_share,
                    *lora_alpha,
                    *lora_dropout,
                    target_modules.as_deref(),
                ),
            }
        }
        Commands::ModelOps(ModelOpsCommands::Prune {
            file,
            method,
            target_ratio,
            sparsity,
            output,
            remove_layers,
            analyze,
            plan,
            calibration,
        }) => crate::error::resolve_model_path(file).and_then(|r| {
            prune::run(
                &r,
                method,
                *target_ratio,
                *sparsity,
                output.as_deref(),
                remove_layers.as_deref(),
                *analyze,
                *plan,
                calibration.as_deref(),
                cli.json,
            )
        }),
        Commands::ModelOps(ModelOpsCommands::Distill {
            action: Some(DistillAction::Extract(args)),
            ..
        }) => commands::distill_extract::run(args, cli.json),
        Commands::ModelOps(ModelOpsCommands::Distill {
            action: None,
            teacher,
            student,
            data,
            output,
            strategy,
            temperature,
            alpha,
            epochs,
            plan,
            config,
            stage,
            backend,
            dataset,
        }) => distill::run(
            teacher.as_deref(),
            student.as_deref(),
            data.as_deref(),
            output.as_deref(),
            strategy,
            *temperature,
            *alpha,
            *epochs,
            *plan,
            config.as_deref(),
            stage.as_deref(),
            backend.as_str(),
            dataset.as_deref(),
            cli.json,
        ),
        Commands::Pull {
            model_ref,
            repo,
            force,
            dry_run,
            revision,
            offline,
            include,
            output,
            verify,
        } => {
            // CRUX-A-20: `pull` declares its OWN `--offline` in addition to the
            // clap global, and the dataset / `--verify` branches below never
            // enter `pull::run`. Arm the enforcement scope here, around all
            // three branches, from the variant's own flag — so the refusal does
            // not depend on clap continuing to populate the global as well.
            let _offline_scope = crate::commands::offline::scope(*offline);
            // SHIP-TWO-001 §26.8: when first positional is the literal
            // "dataset", treat the second positional as the HF dataset
            // repo and dispatch to the dataset puller. Otherwise fall
            // through to the existing model puller (backward compat).
            if model_ref == "dataset" {
                match repo.as_deref() {
                    // Issue #1410 / FALSIFY-PULL-DATASET-009: thread `dry_run`
                    // through to the dataset puller. Previously dropped on
                    // the floor, so `apr pull dataset --dry-run` performed
                    // full downloads in violation of the contract.
                    Some(r) => pull::run_dataset(
                        r,
                        &batuta_common::cli_roles::strings(include),
                        revision.as_deref(),
                        output.as_deref(),
                        *dry_run,
                    ),
                    None => Err(crate::error::CliError::ValidationFailed(
                        "apr pull dataset <REPO>: REPO argument required".to_string(),
                    )),
                }
            } else if *verify {
                // Verify-only: no network I/O, no download. Resolves the cache
                // directory for the reference and re-hashes what is on disk.
                crate::commands::pull::resolve_cache_dir_for_ref(model_ref)
                    .and_then(|dir| crate::commands::pull_verify::run_verify(&dir))
            } else {
                pull::run(
                    model_ref,
                    *force,
                    *dry_run,
                    revision.as_deref(),
                    *offline,
                    cli.json,
                )
            }
        }
        Commands::Registry { command } => crate::commands::registry::run(command.clone()),
        Commands::List => pull::list(cli.json, cli.quiet),
        Commands::Rm { model_ref } => pull::remove(model_ref, cli.json),
        Commands::Tui { file } => tui::run(file.as_deref().map(Path::to_path_buf)),
        Commands::Mcp {} => mcp::run(),

        _ => return None,
    })
}

/// `apr diff`: split out of [`dispatch_diagnostic_commands`] to keep it under the
/// complexity threshold (#5227). `None` when the command is not `diff`.
fn dispatch_diff_command(cli: &Cli) -> Option<Result<(), CliError>> {
    let Commands::Diff {
        file1,
        file2,
        weights,
        values,
        filter,
        limit,
        transpose_aware,
        json,
        quant_roundtrip,
        threshold,
        no_threshold,
    } = cli.command.as_ref()
    else {
        return None;
    };
    Some(crate::error::resolve_model_path(file1).and_then(|r1| {
        let r2 = crate::error::resolve_model_path(file2)?;
        if *quant_roundtrip {
            // CRUX-B-20: per-tensor quant roundtrip error report.
            dispatch_quant_roundtrip(&r1, &r2, *threshold, *no_threshold, *json || cli.json)
        } else {
            diff::run(
                &r1,
                &r2,
                *weights,
                *values,
                filter.as_deref(),
                *limit,
                *transpose_aware,
                *json || cli.json,
            )
        }
    }))
}

#[cfg(all(test, feature = "inference"))]
mod batch_jsonl_logprobs_4026 {
    use super::run_batch_jsonl;
    use std::path::Path;

    /// #4026: the batch path records no per-step logprobs, so `--logprobs K` > 0 is
    /// refused by name before anything is read. Neither path needs to exist.
    #[test]
    fn logprobs_under_batch_jsonl_is_refused_by_name() {
        let err = run_batch_jsonl(
            "/nonexistent-4026/model.gguf",
            Path::new("/nonexistent-4026/prompts.jsonl"),
            None,
            4,
            8,
            0.0,
            1,
            true,
            false,
            &super::commands::run::ConstraintArgs::default(),
        )
        .expect_err("refused");
        let msg = err.to_string();
        assert!(msg.contains("--logprobs 4"), "{msg}");
        assert!(msg.contains("--batch-jsonl"), "{msg}");
    }

    /// K = 0 is not refused: the call reaches the batch path and fails there, on the
    /// missing files, with an error that does not name `--logprobs`.
    #[test]
    fn logprobs_off_is_not_refused_under_batch_jsonl() {
        let err = run_batch_jsonl(
            "/nonexistent-4026/model.gguf",
            Path::new("/nonexistent-4026/prompts.jsonl"),
            None,
            0,
            8,
            0.0,
            1,
            true,
            false,
            &super::commands::run::ConstraintArgs::default(),
        )
        .expect_err("missing files");
        assert!(!err.to_string().contains("--logprobs"), "{err}");
    }

    /// #10159: `--thinking on|off` is forwarded through `run_batch_jsonl` (no longer
    /// refused upfront at dispatch) and malformed `--json-schema` fails closed with
    /// `SchemaInvalid` (exit 15) before resolving the model.
    #[test]
    fn thinking_and_json_schema_reach_batch_jsonl_10159() {
        for mode in [Some(true), Some(false)] {
            let err = run_batch_jsonl(
                "/nonexistent-10159/model.gguf",
                Path::new("/nonexistent-10159/prompts.jsonl"),
                mode,
                0,
                8,
                0.0,
                1,
                true,
                false,
                &super::commands::run::ConstraintArgs::default(),
            )
            .expect_err("missing model");
            let msg = err.to_string();
            assert!(
                !msg.contains("--thinking is not supported"),
                "dispatch must forward --thinking {mode:?}: {msg}"
            );
        }

        let bad_schema = super::commands::run::ConstraintArgs {
            json_schema: Some("{not-valid-json".to_string()),
            grammar: None,
        };
        let err = run_batch_jsonl(
            "/nonexistent-10159/model.gguf",
            Path::new("/nonexistent-10159/prompts.jsonl"),
            Some(false),
            0,
            8,
            0.0,
            1,
            true,
            false,
            &bad_schema,
        )
        .expect_err("malformed schema refused before model load");
        assert_eq!(err.exit_code_value(), 15, "{err}");
        assert!(err.to_string().contains("SchemaInvalid"), "{err}");
    }

    #[cfg(feature = "visualization")]
    #[test]
    fn plot_usage_error_exits_5() {
        let e =
            crate::plot_error_to_cli(trueno_viz::plot_cli::PlotError::Usage("unknown key".into()));
        assert_eq!(e.exit_code_value(), 5, "{e}");
        assert!(e.to_string().contains("plot: unknown key"), "{e}");
    }

    #[cfg(feature = "visualization")]
    #[test]
    fn plot_failure_exits_4() {
        let e = crate::plot_error_to_cli(trueno_viz::plot_cli::PlotError::Failed(
            "cannot read x.csv".into(),
        ));
        assert_eq!(e.exit_code_value(), 4, "{e}");
        assert!(e.to_string().contains("plot: cannot read x.csv"), "{e}");
    }
}

#[cfg(test)]
mod bio_dispatch_tests {
    use clap::Parser;

    /// `apr bio inspect <missing>` parsed from argv reaches `commands::bio::run`
    /// through the sibling-command dispatcher and reports the missing path.
    #[test]
    fn bio_inspect_is_routed_to_the_bio_handler() {
        // Parsing the full `Cli` needs more stack than a debug test thread has.
        std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(routed_case)
            .expect("spawn")
            .join()
            .expect("the routed case panicked");
    }

    fn routed_case() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("absent.fa");
        let cli = crate::Cli::try_parse_from([
            "apr",
            "bio",
            "inspect",
            missing.to_str().expect("utf-8 temp path"),
        ])
        .expect("argv parses");
        let result = super::dispatch_sibling_cli_commands(&cli).expect("the bio arm handles it");
        match result {
            Err(crate::error::CliError::FileNotFound(path)) => assert_eq!(path, missing),
            other => panic!("expected FileNotFound, got {other:?}"),
        }
    }
}

#[cfg(test)]
#[path = "dispatch_contract_tests.rs"]
mod contract_tests;
