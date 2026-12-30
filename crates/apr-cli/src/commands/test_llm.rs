//! `apr test llm` — GH-876 Milestone 2.
//!
//! A CLI surface over `aprender-test-lib`'s llm module, which is where this
//! project's inference-benchmark logic lives and has lived. Nothing in `apr`
//! could reach it: apr-cli carried only a DEV-dependency on the crate, without
//! its `llm` feature, and `commands/serve_loadtest.rs` — the single file that
//! imported it — was not listed in `commands/mod.rs`, so it never compiled.
//! Unreachable code that measures the thing you are trying to measure is worse
//! than absent code, because the measurement gets hand-rolled instead.
//!
//! It was, on 2026-08-24. Two errors followed that this harness makes
//! structurally hard:
//!
//!   · an END-TO-END rate (11.8 tok/s, including ~9.7 s of model load) quoted
//!     against a historical DECODE reference of ~40 tok/s — two different
//!     quantities compared as though they were one;
//!   · a differential built by subtracting a `latency` that itself INCLUDES
//!     the variable load time, yielding 244 tok/s where the true marginal
//!     decode rate is ~107.
//!
//! `LoadTestResult` already carries the right quantity for both:
//! `decode_tok_per_sec` = 1000 / `itl_p50_ms`, the inter-token rate, which
//! excludes time-to-first-token by construction and so cannot absorb a model
//! load. Reading a field beats deriving a number.
// #4041: a `--no-default-features` build has no tokio, so `dispatch` cannot run a benchmark and the benchmark
// code is unreachable there. Dead in that build only; every build with `inference` still lints it.
#![cfg_attr(not(feature = "inference"), allow(dead_code))]
use crate::error::{CliError, Result};
use apr_test::llm::{
    benchmark::{Benchmark, BenchmarkConfig, BenchmarkReport},
    client::ChatRequest,
    load_profile, load_prompt_corpus,
    loadtest::LoadTestResult,
    Corpus, PromptProfile,
};
use std::path::Path;
use std::time::Duration;

/// Arguments for one benchmark invocation.
///
/// A struct rather than a 16-argument function: the clippy pedantic lint that
/// would fire here is pointing at something real, since positional arguments of
/// the same type (five `u64` durations) are exactly where a caller silently
/// transposes warmup and cooldown.
pub struct BenchArgs<'a> {
    /// Endpoint under measurement.
    pub url: &'a str,
    /// Model name sent in the request body.
    pub model: &'a str,
    /// Command that starts the runtime, if the harness owns its lifecycle.
    pub start: Option<&'a str>,
    /// Seconds to wait for readiness.
    pub health_timeout: u64,
    /// Warm-up seconds, discarded.
    pub warmup: u64,
    /// Measured seconds per run.
    pub duration: u64,
    /// Concurrent request streams.
    pub concurrency: usize,
    /// Number of measured runs.
    pub runs: usize,
    /// Cooldown seconds between runs.
    pub cooldown: u64,
    /// Label recorded in the report.
    pub runtime_name: &'a str,
    /// Prior report or run to compare against.
    pub baseline: Option<&'a Path>,
    /// Fractional regression that fails the run.
    pub fail_on_regression: Option<f64>,
    /// Where to write the JSON report.
    pub output: Option<&'a Path>,
    /// Streaming responses, needed for TTFT and TPOT.
    pub stream: bool,
    /// Every request gets its own prompt, so no prompt cache can answer it.
    pub vary_prompts: bool,
    /// Named prompt profile.
    pub profile: &'a str,
    /// Prompt file, overriding the profile.
    pub prompts: Option<&'a Path>,
    /// Where to write the V2 serve receipt (#4953).
    pub serve_receipt: Option<&'a Path>,
    /// The model file the started server loads, hashed into the receipt.
    pub model_file: Option<&'a Path>,
    /// Host label for the receipt.
    pub host_label: &'a str,
}

/// Run the benchmark lifecycle and report.
pub async fn run_bench(args: BenchArgs<'_>) -> Result<()> {
    // A serve receipt from an earlier run must not survive this one failing
    // or being refused (#4953).
    if let Some(path) = args.serve_receipt {
        match std::fs::remove_file(path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    let prompts = resolve_prompts(args.profile, args.prompts)?;
    let workload = describe_workload(args.profile, args.prompts, prompts.len());
    let baseline = load_baseline(args.baseline)?;

    let config = BenchmarkConfig {
        url: args.url.to_string(),
        model: args.model.to_string(),
        start_command: args.start.map(str::to_string),
        health_timeout: Duration::from_secs(args.health_timeout),
        warmup: Duration::from_secs(args.warmup),
        duration: Duration::from_secs(args.duration),
        concurrency: args.concurrency,
        runs: args.runs,
        cooldown: Duration::from_secs(args.cooldown),
        prompts,
        runtime_name: args.runtime_name.to_string(),
        baseline,
        fail_on_regression: args.fail_on_regression,
        stream: args.stream,
        trace_level: None,
        num_layers: None,
    };

    println!("runtime  {}", args.runtime_name);
    println!("endpoint {}", args.url);
    println!("workload {workload}");
    println!(
        "protocol {} run(s) x {}s, warmup {}s, cooldown {}s, concurrency {}",
        args.runs, args.duration, args.warmup, args.cooldown, args.concurrency
    );

    let mut benchmark = Benchmark::new(config).varied_prompts(args.vary_prompts);
    let report = benchmark
        .run()
        .await
        .map_err(|e| CliError::InferenceFailed(e.to_string()))?;

    print_report(&report);

    if let Some(path) = args.output {
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| CliError::InvalidFormat(format!("serialising report: {e}")))?;
        std::fs::write(path, json)?;
        println!("\nreport written to {}", path.display());
    }

    // MEASUREMENT VALIDITY BEFORE MEASUREMENT — adopted from SGLang, which
    // asserts `res["completed"] == num_prompts` before it reads a throughput at
    // all (test_bench_serving.py). A request that never completed contributes
    // no sample, so a mean over the survivors silently EXCLUDES the failure and
    // reports the remainder as the result.
    //
    // That is not hypothetical here. `apr serve run --gpu --batch` hangs on four
    // concurrent chat requests; the benchmark reported `0.5 tok/s aggregate`
    // rather than an error, and a reader would call that slow rather than
    // broken (#2696).
    let failures: Vec<String> = report
        .runs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.failed > 0)
        .map(|(i, r)| format!("run {} had {} failed request(s)", i + 1, r.failed))
        .collect();
    if !failures.is_empty() {
        return Err(CliError::ValidationFailed(format!(
            "{} — a throughput averaged over the requests that survived is not a \
             measurement of this runtime, it is a measurement of its survivors",
            failures.join("; ")
        )));
    }

    // A RUN THAT GENERATED NO TOKENS IS A FAILED RUN, NOT A FAST ONE.
    //
    // `successful` counts HTTP 200. A server can answer 200 with an empty
    // completion, and then every derived rate is zero while the request count
    // and the throughput look spectacular. Observed here on 2026-08-24 while
    // testing PREFILL_GRAPH=1: 727 "successful" requests in 15s — 40x the
    // normal rate — every one of them carrying zero tokens, reported as
    // `decode 0.0 tok/s` beside a passing run. The same shape as every
    // cannot-fail gate this protocol exists to catch, sitting in the
    // measurement tool itself.
    let empty: Vec<usize> = report
        .runs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.successful > 0 && r.avg_tok_per_req <= 0.0)
        .map(|(i, _)| i + 1)
        .collect();
    if !empty.is_empty() {
        return Err(CliError::ValidationFailed(format!(
            "run(s) {} completed {} request(s) that generated ZERO tokens. A 200 \
             with an empty completion is not a measurement — every rate derived \
             from it is zero while the request count looks excellent.",
            empty
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", "),
            report.runs.iter().map(|r| r.successful).sum::<u64>()
        )));
    }

    if let Some(path) = args.serve_receipt {
        write_serve_receipt(&report, path, &args)?;
    }

    // A benchmark that detects a regression past its declared threshold and
    // then exits 0 is a gate that cannot fail.
    let failed: Vec<&str> = report
        .regressions
        .iter()
        .filter(|r| r.exceeds_threshold)
        .map(|r| r.metric.as_str())
        .collect();
    if failed.is_empty() {
        Ok(())
    } else {
        Err(CliError::ValidationFailed(format!(
            "regression past threshold in: {}",
            failed.join(", ")
        )))
    }
}

/// A file overrides the profile; an unknown profile name is rejected rather
/// than quietly falling back to a default, since a silent substitution changes
/// the workload the report then claims to have run.
pub(crate) fn resolve_prompts(profile: &str, file: Option<&Path>) -> Result<Vec<ChatRequest>> {
    resolve_corpus(profile, file).map(|c| c.requests)
}

/// As [`resolve_prompts`], but keeping the §4.3.1 prompt-length band the
/// corpus declared in its own `_meta` header.
///
/// The band is DROPPED by `resolve_prompts` and kept here because only the
/// §4.4-conformant band mode can check it: the invariant is over token counts
/// the *server* reports, so it cannot be evaluated until requests have run.
/// A built-in `--profile` declares no band — those prompt sets are not W1 and
/// synthesising a 512 ± 8 claim for them would be inventing the threshold.
pub(crate) fn resolve_corpus(profile: &str, file: Option<&Path>) -> Result<Corpus> {
    if let Some(p) = file {
        return load_prompt_corpus(p)
            .map_err(|e| CliError::InvalidFormat(format!("prompt corpus {e}")));
    }
    let parsed = PromptProfile::from_name(profile).ok_or_else(|| {
        CliError::InvalidInput(format!(
            "unknown prompt profile {profile:?}; expected micro, short, medium or long"
        ))
    })?;
    Ok(Corpus {
        requests: load_profile(parsed),
        band: None,
    })
}

/// One line naming the workload, so the report is self-describing.
pub(crate) fn describe_workload(profile: &str, file: Option<&Path>, count: usize) -> String {
    match file {
        Some(p) => format!("{} prompt(s) from {}", count, p.display()),
        None => format!("profile {profile} ({count} prompt(s))"),
    }
}

/// V2 (#4953): build the serve receipt from this run, or refuse with the
/// measurement it lacks. A refusal is an error, so a run that cannot carry
/// the claim exits non-zero and writes no receipt.
fn write_serve_receipt(report: &BenchmarkReport, path: &Path, args: &BenchArgs<'_>) -> Result<()> {
    let model = args.model_file.ok_or_else(|| {
        CliError::ValidationFailed("--serve-receipt needs --model-file".to_string())
    })?;
    // Hash the model only once the cheap refusals have passed: build with the
    // sha left empty, then fill it in.
    let meta = apr_test::llm::serve_receipt::ReceiptMeta {
        apr_version: env!("CARGO_PKG_VERSION").to_string(),
        apr_commit: env!("APR_GIT_SHA").to_string(),
        model_sha256: String::new(),
        host: args.host_label.to_string(),
        workload: args.prompts.map_or_else(
            || format!("profile {}", args.profile),
            |p| p.display().to_string(),
        ),
    };
    let mut receipt = apr_test::llm::serve_receipt::build(report, meta)
        .map_err(|e| CliError::ValidationFailed(format!("serve receipt refused: {e}")))?;
    receipt.meta.model_sha256 = super::manifest::sha256_of_file(model)?.1;
    let json = serde_json::to_string_pretty(&receipt)
        .map_err(|e| CliError::InvalidFormat(format!("serialising serve receipt: {e}")))?;
    std::fs::write(path, json)?;
    println!(
        "\nserve receipt  {} · load {:.0} ms · ttft p50 {:.1} ms · pp512 {:.1} tok/s · tg128 {:.1} tok/s · n {}",
        receipt.compute_mode,
        receipt.load_ms,
        receipt.ttft_ms.p50,
        receipt.pp512_tok_s,
        receipt.tg128_tok_s,
        receipt.n
    );
    println!("serve receipt written to {}", path.display());
    Ok(())
}

/// Accept either a full report or a bare run as the baseline.
fn load_baseline(path: Option<&Path>) -> Result<Option<LoadTestResult>> {
    let Some(p) = path else { return Ok(None) };
    let content = std::fs::read_to_string(p)?;
    if let Ok(report) = serde_json::from_str::<BenchmarkReport>(&content) {
        return Ok(report.runs.into_iter().next());
    }
    let single: LoadTestResult = serde_json::from_str(&content)
        .map_err(|e| CliError::InvalidFormat(format!("baseline {}: {e}", p.display())))?;
    Ok(Some(single))
}

fn print_report(report: &BenchmarkReport) {
    for (i, run) in report.runs.iter().enumerate() {
        println!("\n--- run {}/{} ---", i + 1, report.runs.len());
        println!(
            "  requests     {} ok / {} failed",
            run.successful, run.failed
        );
        println!("  ttft   p50   {:.1} ms", run.ttft_p50_ms);
        println!("  itl    p50   {:.2} ms", run.itl_p50_ms);
        // The headline number. Excludes TTFT, so a model load cannot inflate
        // or deflate it — unlike an end-to-end tokens/wall-clock rate.
        println!("  decode       {:.1} tok/s", run.decode_tok_per_sec);
        println!("  prefill      {:.1} tok/s", run.prefill_tok_per_sec);
        println!("  throughput   {:.2} req/s", run.throughput_rps);
        println!(
            "  end-to-end   {:.1} tok/s  (INCLUDES prefill; not a decode rate)",
            run.tokens_per_sec
        );
    }

    let a = &report.aggregate;
    println!("\n--- across {} run(s) ---", report.runs.len());
    print_stat("throughput (req/s)", &a.throughput_rps);
    print_stat("latency p50 (ms) ", &a.latency_p50);
    print_stat("ttft p50 (ms)    ", &a.ttft_p50);
    print_stat("tpot p50 (ms)    ", &a.tpot_p50);
    print_stat("tokens/s (e2e)   ", &a.tokens_per_sec);

    if !report.regressions.is_empty() {
        println!("\n--- vs baseline ---");
        for r in &report.regressions {
            let verdict = if r.exceeds_threshold { "FAIL" } else { "ok  " };
            println!(
                "  {verdict} {:<18} {:.2} -> {:.2}  ({:+.1}%)",
                r.metric, r.baseline_value, r.current_value, r.change_pct
            );
        }
    }
}

/// Print a metric with its spread. A single number with no interval invites
/// the reader to treat run-to-run noise as a result.
fn print_stat(label: &str, s: &apr_test::llm::benchmark::StatSummary) {
    println!(
        "  {label}  mean {:>9.2}  sd {:>8.2}  95% CI [{:.2}, {:.2}]  n={}",
        s.mean,
        s.stddev,
        s.ci_95_lower,
        s.ci_95_upper,
        s.values.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_named_profile_resolves_to_prompts() {
        for name in ["micro", "short", "medium", "long"] {
            let got = resolve_prompts(name, None)
                .unwrap_or_else(|e| panic!("profile {name} should resolve: {e}"));
            assert!(!got.is_empty(), "profile {name} yielded no prompts");
        }
    }

    #[test]
    fn an_unknown_profile_is_rejected_not_defaulted() {
        // A silent fallback would let the report name a workload it did not run.
        let err = resolve_prompts("gigantic", None).expect_err("must reject");
        let msg = err.to_string();
        assert!(
            msg.contains("gigantic"),
            "error should quote the input: {msg}"
        );
        assert!(
            msg.contains("medium"),
            "error should list the options: {msg}"
        );
    }

    #[test]
    fn profile_case_does_not_change_the_workload() {
        let lower = resolve_prompts("medium", None).expect("lower");
        let upper = resolve_prompts("MEDIUM", None).expect("upper");
        assert_eq!(lower.len(), upper.len());
    }

    #[test]
    fn a_prompt_file_overrides_the_profile() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("prompts.jsonl");
        // Two prompts, so the count cannot coincide with a one-prompt profile.
        // JSONL (PERF-039): one JSON object per line, no enclosing array.
        std::fs::write(
            &path,
            "{\"prompt\":\"hi\",\"max_tokens\":4}\n{\"prompt\":\"there\",\"max_tokens\":4}\n",
        )
        .expect("write");
        let from_file = resolve_prompts("long", Some(&path)).expect("file should load");
        let from_profile = resolve_prompts("long", None).expect("profile");
        assert_eq!(from_file.len(), 2, "the file defines the workload");
        assert_ne!(
            from_file.len(),
            from_profile.len(),
            "the file must not agree with the profile by accident, or the test proves nothing"
        );
    }

    #[test]
    fn a_malformed_prompt_file_fails_rather_than_falling_back() {
        let dir = tempfile::tempdir().expect("tempdir");

        // An empty workload would otherwise benchmark nothing and report a rate.
        let empty = dir.path().join("empty.jsonl");
        std::fs::write(&empty, "").expect("write");
        resolve_prompts("medium", Some(&empty)).expect_err("an empty prompt set must fail");

        // PERF-039: the YAML `prompts:` corpus this loader used to accept must
        // now be REFUSED here too, not silently resolved back to the profile.
        // A silent fallback would run the `medium` workload while the report
        // said it ran the file.
        let yaml = dir.path().join("legacy.yaml");
        std::fs::write(&yaml, "prompts:\n  - role: user\n    content: \"hi\"\n").expect("write");
        let err = resolve_prompts("medium", Some(&yaml))
            .expect_err("a YAML corpus must fail, not fall back to the profile");
        assert!(
            format!("{err}").contains("JSONL"),
            "the failure must name the expected format; got: {err}"
        );
    }

    #[test]
    fn a_missing_baseline_is_none_and_a_bad_one_is_an_error() {
        assert!(load_baseline(None).expect("none is fine").is_none());
        let dir = tempfile::tempdir().expect("tempdir");
        let bad = dir.path().join("bad.json");
        std::fs::write(&bad, "{\"not\": \"a result\"}").expect("write");
        load_baseline(Some(&bad)).expect_err("an unparseable baseline must fail loudly");
    }

    #[test]
    fn the_workload_line_names_its_source() {
        assert!(describe_workload("medium", None, 3).contains("profile medium"));
        let p = Path::new("/tmp/x.json");
        assert!(describe_workload("medium", Some(p), 7).contains("x.json"));
    }
}

// ===========================================================================
// PERF-025 — routing `apr test llm <SUB>`.
//
// The arm lives HERE rather than inline in `dispatch_analysis.rs`'s match.
// That router was already at cognitive 24 against a threshold of 25, so adding
// the band branch inline tipped it over; moving the whole arm out puts the
// routing next to the two functions it routes to and leaves the router simpler
// than it was.
// ===========================================================================
use crate::LlmSubcommand;

/// Route `apr test llm <SUB>` (GH-876 Milestone 2; PERF-025 band mode;
/// #4954 ttft-verdict and #4971 shape-check, which read files and need no
/// runtime, and #4971 parity, the perf041 probe).
///
/// # Errors
/// Propagates whichever mode ran.
pub fn dispatch(command: &LlmSubcommand) -> Result<()> {
    match command {
        LlmSubcommand::TtftVerdict { runs } => super::test_llm_ttft::run(runs),
        LlmSubcommand::ShapeCheck { witness } => super::test_llm_shape::run(witness),
        LlmSubcommand::Parity { .. } => dispatch_parity(command),
        LlmSubcommand::Bench { .. } => dispatch_bench(command),
    }
}

/// `apr test llm parity`: the probe drives its server through tokio.
#[cfg(feature = "inference")]
fn dispatch_parity(command: &LlmSubcommand) -> Result<()> {
    super::test_llm_parity::run(command)
}

/// As [`dispatch_bench`]'s stub: a minimal build names the missing feature.
///
/// # Errors
/// Always: this build cannot run the probe.
#[cfg(not(feature = "inference"))]
fn dispatch_parity(_command: &LlmSubcommand) -> Result<()> {
    Err(CliError::InferenceFailed(
        "`apr test llm parity` needs the `inference` feature (this apr was built without it)"
            .to_string(),
    ))
}

/// `apr test llm bench`, in either of its two modes.
#[cfg(feature = "inference")]
fn dispatch_bench(command: &LlmSubcommand) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| CliError::InferenceFailed(format!("tokio runtime: {e}")))?;
    match command {
        LlmSubcommand::Bench { band, .. } if *band => rt.block_on(dispatch_band(command)),
        _ => rt.block_on(dispatch_legacy(command)),
    }
}

/// #4041: the benchmark drives its server through tokio, which only the `inference` feature brings. A minimal
/// build (`--no-default-features`) names the missing feature instead of failing to compile.
/// `ttft-verdict` and `shape-check` read files only and never reach here, so
/// they run in every build (#4954, #4971).
///
/// # Errors
/// `bench`, always: this build cannot run the benchmark.
#[cfg(not(feature = "inference"))]
fn dispatch_bench(_command: &LlmSubcommand) -> Result<()> {
    Err(CliError::InferenceFailed(
        "`apr test llm bench` needs the `inference` feature (this apr was built without it)"
            .to_string(),
    ))
}

/// The refusal of a `bench` mode handed another subcommand. `dispatch` routes
/// only `bench` to them, so this names a routing defect if it ever prints.
fn not_bench() -> CliError {
    CliError::InvalidInput("`apr test llm`: only `bench` routes to a benchmark mode".to_string())
}

/// TWO MODES, ONE ENTRYPOINT — the §4.4-conformant one.
///
/// `--band` selects PERF-024's `run_band`, which until PERF-025 was called by
/// nothing outside its own tests.
async fn dispatch_band(command: &LlmSubcommand) -> Result<()> {
    let LlmSubcommand::Bench {
        url,
        model,
        stream,
        profile,
        prompts,
        receipt,
        bands,
        replicates,
        workload,
        host,
        accelerator,
        quantization,
        compute_class,
        server_features,
        tokenization,
        tokenizer_sha256,
        counts_special_tokens,
        counts_prompt_echo,
        commit,
        comparator_owner,
        comparator_url,
        comparator_model,
        comparator_commit,
        comparator_cmake,
        comparator_sha256,
        comparator_pin_expiry,
        comparator_n_batch,
        comparator_n_ctx_slot,
        comparator_fa,
        comparator_kv_type,
        witness_json,
        subject_binary,
        key_id,
        keyring,
        ..
    } = command
    else {
        return Err(not_bench());
    };
    // Unreachable: clap's `requires = "receipt"` enforces it. Stated rather
    // than unwrapped, because a receipt-less band run would measure for
    // minutes and then discard the measurement.
    let receipt = receipt
        .as_deref()
        .ok_or_else(|| CliError::InvalidInput("--band requires --receipt <DIR>".to_string()))?;
    super::test_llm_band::run_bands(super::test_llm_band::BandArgs {
        url,
        model,
        bands,
        replicates: *replicates,
        receipt,
        workload,
        host,
        accelerator,
        quantization,
        compute_class,
        server_features: &batuta_common::cli_roles::strings(server_features),
        tokenization,
        tokenizer_sha256: tokenizer_sha256.as_deref(),
        counts_special_tokens: *counts_special_tokens,
        counts_prompt_echo: *counts_prompt_echo,
        commit: commit.as_deref(),
        stream: *stream,
        profile,
        prompts: prompts.as_deref(),
        comparator_owner,
        comparator_url: comparator_url.as_deref(),
        comparator_model: comparator_model.as_deref(),
        comparator_commit: comparator_commit.as_deref(),
        comparator_cmake: comparator_cmake.as_deref(),
        comparator_sha256: comparator_sha256.as_deref(),
        comparator_pin_expiry: comparator_pin_expiry.as_deref(),
        comparator_n_batch: *comparator_n_batch,
        comparator_n_ctx_slot: *comparator_n_ctx_slot,
        comparator_fa: comparator_fa.as_deref(),
        comparator_kv_type: comparator_kv_type.as_deref(),
        key_id: key_id.as_deref(),
        keyring: keyring.as_deref(),
        witness_json: witness_json.as_deref(),
        subject_binary: subject_binary.as_deref(),
    })
    .await
}

/// The pre-existing `LoadTest::run` lifecycle, unchanged.
///
/// Its termination rule is not touched: a great deal of tooling reads
/// `LoadTestResult`, and changing when the run stops underneath those readers
/// would silently change every number they have ever recorded.
async fn dispatch_legacy(command: &LlmSubcommand) -> Result<()> {
    let LlmSubcommand::Bench {
        url,
        model,
        start,
        health_timeout,
        warmup,
        duration,
        concurrency,
        runs,
        cooldown,
        runtime_name,
        baseline,
        fail_on_regression,
        output,
        stream,
        vary_prompts,
        profile,
        prompts,
        serve_receipt,
        model_file,
        host_label,
        ..
    } = command
    else {
        return Err(not_bench());
    };
    run_bench(BenchArgs {
        url,
        model,
        start: start.as_deref(),
        health_timeout: *health_timeout,
        warmup: *warmup,
        duration: *duration,
        concurrency: *concurrency,
        runs: *runs,
        cooldown: *cooldown,
        runtime_name,
        baseline: baseline.as_deref(),
        fail_on_regression: *fail_on_regression,
        output: output.as_deref(),
        stream: *stream,
        vary_prompts: *vary_prompts,
        profile,
        prompts: prompts.as_deref(),
        serve_receipt: serve_receipt.as_deref(),
        model_file: model_file.as_deref(),
        host_label,
    })
    .await
}
