//! apr-cli library
//!
//! This library is the foundation for the apr CLI binary.
//! Exports CLI structures for testing and reuse.

// PMAT-540 declared `#![cfg_attr(coverage_nightly, coverage(off))]` in twenty
// files of this crate but never declared the feature that makes `coverage(off)`
// legal, and nothing in the workspace did. On the pinned stable toolchain
// (rust-toolchain.toml = 1.93.0) the `cfg_attr` is inert, so nobody noticed; the
// moment a coverage run sets `--cfg coverage_nightly` — which is exactly what
// `pmat quality-gates` does via `cargo +nightly llvm-cov` — the crate stops
// compiling:
//
//     crates/apr-cli/src/generated_contracts.rs:9:31: error[E0658]:
//     the `#[coverage]` attribute is an experimental feature
//
// and the coverage gate reports "failed to run" rather than a number. A gate
// that cannot run is not a gate that passed. This declaration is likewise
// gated, so stable builds are byte-identical.
#![cfg_attr(coverage_nightly, feature(coverage_attribute))]
// APR-MONO: Clippy pedantic allows for monorepo transition.
// unwrap() eliminated (524 → expect()). Style lints from 20 merged crates
// are suppressed at crate level. Will be incrementally addressed.
#![allow(clippy::all, clippy::pedantic, clippy::disallowed_methods)]
#![allow(
    unreachable_code,
    unused_variables,
    unused_imports,
    dead_code,
    unused_assignments
)]

use clap::{Parser, Subcommand, ValueEnum};
// #3745 S1: every free-form argument of the clap tree below is declared through
// one of these role types (`batuta_common::cli_roles`), which is how `apr
// surface` reads its role. A raw `PathBuf`/`String` there is RED in the marker guard.
pub use batuta_common::cli_roles::{
    ConfigPath, DirPath, EncodeText, FreeText, InputFile, ModelPath, ModelRef, OutputPath,
    PromptText,
};
use std::path::{Path, PathBuf};

// Contract assertions from YAML (pv codegen)
#[macro_use]
#[allow(unused_macros, clippy::duplicated_attributes)]
mod generated_contracts;

// #2401: `--quiet` / `--verbose` control. MUST come before `mod commands;` —
// it shadows `println!`/`print!` for every module declared after it, which is
// how the two global flags reach ~9 000 call sites without any command having
// to remember to forward a parameter.
#[macro_use]
#[allow(unused_macros)]
pub mod verbosity;

/// PERF-021: the accelerator refusal, shared by serve, run and chat.
mod accel;

mod commands;
pub mod error;
// UMD-01a: local model-invocation gate and sealed InvocationToken.
pub mod invocation_context;
// Issue #8635 D4: merged LoRA logits vs unmerged adapter logits (CLI MergeEngine vs training LoRALayer).
#[cfg(all(test, feature = "training"))]
mod merge_logits_d4_tests;
mod output;
pub mod pipe;
// #3745 S1: the surface the binary actually has, emitted by the binary.
pub mod surface;
// #3745 S3: release surfaces may not hand-list apr's verbs or flags. Test-only; the tree
// scan is a LAB check that runs in guards-nightly.yml, never on a PR path.
#[cfg(test)]
mod hand_list_guard;

pub use error::CliError;

// CRUX Magnitude M-1..M-4 (#8150) measurement discipline re-exports.
pub mod ab_verdict {
    pub use crate::commands::ab_verdict::{
        evaluate_ab, interleaved_round_order, summarize_side, validate_distinct_refs, AbComparison,
        AbError, AbSample, AbSideStats, AbVerdict,
    };
}
pub mod quiet_host_gate {
    pub use crate::commands::quiet_host_gate::{
        evaluate_quiet_host, HostSample, QuietHostPolicy, QuietHostTrace,
    };
}
pub mod parity_yardstick {
    pub use crate::commands::parity_yardstick::{
        evaluate_yardstick, FixedBarRelation, StoragePrecision, YardstickReport, DEFAULT_ALPHA,
        LEGACY_COSINE_BAR,
    };
}
pub mod decode_floor {
    pub use crate::commands::decode_floor::{
        evaluate_decode_floor, rank_decode_floor_rows, DecodeFloorRow,
    };
}

// Public re-exports for integration tests
pub mod qa_types {
    pub use crate::commands::qa::{GateResult, QaReport, SystemInfo};
}

// Public re-exports for downstream crates (whisper-apr proxies these)
pub mod model_pull {
    pub use crate::commands::pull::{list, run};
}

// HELIX-IDEA-009: API key auth re-exported so integration tests in
// `tests/falsify_auth_*.rs` can construct gates and middleware without
// reaching into the private `commands` tree.
/// The key check of `apr serve`, and the one way to start a server with it.
///
/// A router without the check does not compile:
///
/// ```compile_fail
/// # async fn start(listener: tokio::net::TcpListener) {
/// apr_cli::serve_auth::serve(listener, axum::Router::new(), async {}).await.ok();
/// # }
/// ```
///
/// Nor can a router without the check be passed off as a checked one:
///
/// ```compile_fail
/// let app = apr_cli::serve_auth::Gated(axum::Router::new());
/// ```
///
/// With the check the same start compiles, so the two blocks above fail for that alone:
///
/// ```no_run
/// # async fn start(listener: tokio::net::TcpListener) {
/// use apr_cli::serve_auth::{gated, serve, AuthGate};
/// let app = gated(AuthGate::disabled(), axum::Router::new());
/// serve(listener, app, async {}).await.ok();
/// # }
/// ```
pub mod serve_auth {
    #[cfg(feature = "inference")]
    pub use crate::commands::serve::auth::apply;
    #[cfg(feature = "inference")]
    pub use crate::commands::serve::auth::layer;
    pub use crate::commands::serve::auth::AuthGate;
    #[cfg(feature = "inference")]
    pub use crate::commands::serve::auth::{gated, serve, Gated};
}

// PMAT-923: e2e seam so `tests/ollama_api_serve_compat.rs` can build the REAL
// `apr serve` APR-CPU router (the one mounted for a `.apr` model) and prove the
// Ollama `/api/chat` + `/api/generate` routes are wired — not realizar's
// `create_router`.
#[cfg(feature = "inference")]
pub mod serve_test_support {
    pub use crate::commands::serve::handlers::build_demo_apr_cpu_router_for_test;
    // PMAT-928: streaming-capable demo router whose NDJSON path is driven by a
    // scripted token sequence, so the streaming falsifier observes real
    // multi-chunk NDJSON without loading a model.
    pub use crate::commands::serve::handlers::build_demo_streaming_apr_cpu_router_for_test;
}

#[cfg(feature = "inference")]
pub mod federation;

// Commands are crate-private, used internally by execute_command
use commands::{
    bench, canary, canary::CanaryCommands, cbtop, chat, compare_hf, compile, convert, data, debug,
    diagnose, diff, distill, eval, explain, export, flow, hex, import, inspect, lint, mcp, merge,
    oracle, pipeline, probar, profile, prune, publish, pull, qa, qualify, quantize, rosetta,
    rosetta::RosettaCommands, run, serve, showcase, stamp, tensors, tokenize, trace, tree, tui,
    validate, validate_manifest,
};
#[cfg(feature = "training")]
use commands::{finetune, gpu, train, tune};

#[cfg(feature = "training")]
pub use commands::pretrain::PretrainMode;
#[cfg(feature = "training")]
pub use commands::pretrain_subcommand::PretrainSubcommand;

/// Update identity (EPIC #4232). A cuda build installs the cuda release
/// asset and skips the nightly, whose `apr` is the cpu build.
const UPDATE_PRODUCT: sovereign_update::Product = sovereign_update::Product {
    bin: "apr",
    repo: "paiml/aprender",
    version: env!("CARGO_PKG_VERSION"),
    build_sha: Some(env!("APR_GIT_SHA")),
    #[cfg(feature = "cuda")]
    release_asset: Some("{bin}-{tag}-{target}-cuda.tar.gz"),
    #[cfg(not(feature = "cuda"))]
    release_asset: Some("{bin}-{tag}-{target}-cpu.tar.gz"),
    nightly: cfg!(not(feature = "cuda")),
};

/// Run `apr update [--check]` if that is what `args` asks for, else start
/// the non-blocking update check and return `None`. Called first by both
/// `apr` entry points (`src/main.rs` and the root facade via [`cli_main`]).
#[must_use]
pub fn update_or_check(args: &[String]) -> Option<std::process::ExitCode> {
    if args.get(1).is_some_and(|a| a == "update") {
        let rc = sovereign_update::update_main(&UPDATE_PRODUCT, &args[2..]);
        return Some(std::process::ExitCode::from(u8::try_from(rc).unwrap_or(1)));
    }
    sovereign_update::startup(&UPDATE_PRODUCT, args);
    None
}

/// apr - APR Model Operations Tool
///
/// Inspect, debug, and manage .apr model files.
/// Toyota Way: Genchi Genbutsu - Go and see the actual data.
#[derive(Parser, Debug)]
#[command(name = "apr")]
#[command(author, version = concat!(env!("CARGO_PKG_VERSION"), " (", env!("APR_GIT_SHA"), ")"), about, long_about = None)]
#[command(propagate_version = true)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Box<Commands>,

    /// Output as JSON
    #[arg(long, global = true)]
    pub json: bool,

    /// Verbose output: dispatch resolution, plus per-command detail where there is more to show
    #[arg(short, long, global = true)]
    pub verbose: bool,

    /// Quiet mode: suppress stdout (errors still go to stderr; --json still prints)
    #[arg(short, long, global = true)]
    pub quiet: bool,

    /// Disable network access (Sovereign AI compliance, Section 9)
    #[arg(long, global = true)]
    pub offline: bool,

    /// Skip tensor contract validation (PMAT-237: use with diagnostic tooling)
    #[arg(long, global = true)]
    pub skip_contract: bool,
}

include!("commands_enum.rs");
include!("model_ops_commands.rs");
include!("extended_commands.rs");
include!("tool_commands.rs");
include!("data_commands.rs");
#[cfg(feature = "training")]
include!("train_commands.rs");
include!("serve_commands.rs");
include!("tokenize_commands.rs");
include!("pipeline_commands.rs");
include!("validate.rs");
include!("dispatch_run.rs");
include!("dispatch.rs");
include!("dispatch_analysis.rs");
#[cfg(test)]
#[path = "probar_alias_tests.rs"]
mod probar_alias_tests;
include!("lib_07.rs");

/// G0.5 (#2582): the heap profiler's allocator lives HERE, next to `cli_main`,
/// so both `apr` bin targets (the root facade's `src/bin/apr.rs` and
/// `crates/apr-cli/src/main.rs`) get it. It used to exist only in apr-cli's
/// `main.rs`, one of the ways the two hand-copied entry points had diverged.
#[cfg(feature = "dhat-heap")]
#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

/// Full CLI entry point for `cargo install aprender`.
///
/// This function encapsulates the complete `apr` binary logic so that
/// the `aprender` facade crate can produce the same binary via
/// `cargo install aprender` (in addition to `cargo install apr-cli`).
pub fn cli_main() -> std::process::ExitCode {
    // GH-667: Reset SIGPIPE to default so piping to head/less doesn't panic.
    #[cfg(unix)]
    #[allow(unsafe_code)]
    // SAFETY: signal(SIGPIPE, SIG_DFL) is async-signal-safe per POSIX.
    // Called once at program start before any threads are spawned.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }

    // GH-646: Clear FPCR.FZ16 on aarch64 so f16 subnormals work.
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    // SAFETY: Reading/writing FPCR only affects floating-point behavior for the
    // current thread. Called once at program start before any FP operations.
    unsafe {
        let fpcr: u64;
        core::arch::asm!("mrs {}, fpcr", out(reg) fpcr);
        if fpcr & (1 << 19) != 0 {
            let new_fpcr = fpcr & !(1 << 19);
            core::arch::asm!("msr fpcr, {}", in(reg) new_fpcr);
        }
    }

    #[cfg(feature = "dhat-heap")]
    let _profiler = dhat::Profiler::new_heap();

    // GH-662: Respect NO_COLOR env var and non-TTY output.
    let no_color = std::env::var("NO_COLOR").is_ok();
    let is_tty = std::io::IsTerminal::is_terminal(&std::io::stdout());
    if no_color || !is_tty {
        colored::control::set_override(false);
    }

    // FALSIFY-GPUTRAIN-007 / INV-GPUTRAIN-007 — `apr --version --json` MUST
    // emit a machine-parseable object containing at least the three keys
    // { cuda_feature, cuda_runtime_available, visible_devices }. Intercept
    // this flag combo BEFORE clap's default `--version` handler exits the
    // process with a plain string. Bound by `gputrain_007.rs` — see
    // `AC_GPUTRAIN_007_REQUIRED_VERSION_JSON_KEYS`.
    let raw: Vec<String> = std::env::args().collect();
    if raw.iter().any(|a| a == "--version") && raw.iter().any(|a| a == "--json") {
        emit_version_json();
        return std::process::ExitCode::SUCCESS;
    }
    if let Some(rc) = update_or_check(&raw) {
        return rc;
    }

    let cli = Cli::parse_from(rewrite_trace_dashdash(raw));
    match execute_command(&cli) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            e.exit_code()
        }
    }
}

/// Rewrite `apr [flags] trace -- <cmd>...` into `exec` and disambiguate files named like subcommands.
pub fn rewrite_trace_dashdash(args: Vec<String>) -> Vec<String> {
    rewrite_trace_dashdash_with(args, |p| std::path::Path::new(p).is_file())
}

/// Testable core of [`rewrite_trace_dashdash`].
pub fn rewrite_trace_dashdash_with(
    mut args: Vec<String>,
    is_file: impl Fn(&str) -> bool,
) -> Vec<String> {
    let i = match args.iter().skip(1).position(|a| !a.starts_with('-')) {
        Some(k) if args[k + 1] == "trace" => k + 1,
        _ => return args,
    };
    let rest = args.get(i + 2..).unwrap_or(&[]);
    let has_pos = rest.iter().any(|a| !a.starts_with('-'));
    let has_dd = rest.iter().any(|a| a == "--");
    match args.get(i + 1).map(String::as_str) {
        Some("--") => args.insert(i + 1, "exec".into()),
        Some(a @ ("exec" | "model" | "syscall" | "attach"))
            if !has_dd && !(matches!(a, "attach" | "model") && has_pos) && is_file(a) =>
        {
            args.insert(i + 1, "model".into());
        }
        _ => {}
    }
    args
}

/// FALSIFY-GPUTRAIN-007 — emit `apr --version --json` output with the
/// 3-key schema required by `AC_GPUTRAIN_007_REQUIRED_VERSION_JSON_KEYS`.
///
/// Schema:
/// ```json
/// {
///   "name":    "apr",
///   "version": "<semver>",
///   "git_sha": "<commit>",
///   "cuda_feature":           <bool>,   // was the binary built --features cuda?
///   "cuda_runtime_available": <bool>,   // does cudaRuntimeGetVersion succeed?
///   "visible_devices":        ["0", "1", ...]  // nvidia-smi -L indices, empty if no runtime
/// }
/// ```
///
/// Consumers (`entrenar::train::gputrain_007::verdict_from_version_json_keys`
/// and `verdict_from_version_json_fields`) parse this and assert schema
/// completeness + field invariants (`visible_devices.len() <= 16`, no
/// `cuda_feature && !cuda_runtime_available` inconsistency).
pub fn emit_version_json() {
    let cuda_feature = cfg!(feature = "cuda");

    // cuda_runtime_available: try nvidia-smi -L. Present-and-exits-0 ⇒ true.
    // This matches how gputrain_003 queries nvidia-smi — keep the probe
    // consistent with the residency check.
    let cuda_runtime_available = std::process::Command::new("nvidia-smi")
        .arg("-L")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    // visible_devices: if the runtime is available, parse nvidia-smi -L
    // output (one GPU per line, "GPU 0: ...", "GPU 1: ..."). Emit the
    // index strings to match INV-GPUTRAIN-001 grammar (:0..:15).
    let visible_devices: Vec<String> = if cuda_runtime_available {
        std::process::Command::new("nvidia-smi")
            .arg("-L")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| {
                s.lines()
                    .filter_map(|line| {
                        // Expect "GPU <idx>: <name> (UUID: <uuid>)"
                        line.strip_prefix("GPU ").and_then(|rest| {
                            rest.split_once(':').map(|(idx, _)| idx.trim().to_string())
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let body = serde_json::json!({
        "name": "apr",
        "version": env!("CARGO_PKG_VERSION"),
        "git_sha": env!("APR_GIT_SHA"),
        "cuda_feature": cuda_feature,
        "cuda_runtime_available": cuda_runtime_available,
        "visible_devices": visible_devices,
    });

    // Emit pretty-printed JSON on stdout so it's grep-friendly and
    // round-trippable through `| jq .cuda_feature`.
    println!(
        "{}",
        serde_json::to_string_pretty(&body).expect("build version json")
    );
}

/// G0.5 (#2582): both `apr` bin targets must BE `cli_main`, not copies of it.
#[cfg(test)]
mod entry_point_is_shared {
    /// What a hand-copied prologue re-introduces. Any of these in a bin target
    /// means the entry point is being duplicated again instead of shared.
    const PROLOGUE_TOKENS: [&str; 7] = [
        "Cli::parse",
        "execute_command",
        "emit_version_json",
        "global_allocator",
        "set_override",
        "SIGPIPE",
        "fpcr",
    ];

    /// The source with `//` comments removed, so a doc comment that NAMES a
    /// token (as main.rs's header does) is not read as code.
    fn code_of(rel: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        let src =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        src.lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn violations(code: &str) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = PROLOGUE_TOKENS
            .iter()
            .copied()
            .filter(|t| code.contains(t))
            .collect();
        if !code.contains("apr_cli::cli_main()") {
            v.push("does not call apr_cli::cli_main()");
        }
        v
    }

    #[test]
    fn both_apr_bins_delegate_to_cli_main() {
        for rel in ["src/main.rs", "../../src/bin/apr.rs"] {
            let v = violations(&code_of(rel));
            assert!(v.is_empty(), "{rel}: {v:?}");
        }
    }

    /// Case table: the detector must fire on the pre-#2582 main.rs shape and
    /// stay quiet on a comment that only names the tokens.
    #[test]
    fn detector_case_table() {
        let copied = "use apr_cli::{execute_command, Cli};\nfn main() { let cli = Cli::parse(); }";
        assert!(violations(copied).contains(&"Cli::parse"));
        assert!(violations(copied).contains(&"does not call apr_cli::cli_main()"));
        let alloc = "static ALLOC: dhat::Alloc = dhat::Alloc; #[global_allocator]\nfn main() { apr_cli::cli_main() }";
        assert_eq!(violations(alloc), vec!["global_allocator"]);
        let clean = "fn main() -> std::process::ExitCode {\n    apr_cli::cli_main()\n}";
        assert!(violations(clean).is_empty());
    }
}

/// `cli_main` is the whole `apr` binary; judge its return value in a child
/// process, because `Cli::parse` on a bad command line exits the process.
#[cfg(test)]
mod cli_main_exit {
    /// Child half: only acts when re-executed by the parent test below. The
    /// child's argv is the libtest one, which `Cli` rejects as a usage error, so
    /// `cli_main` must exit 2 itself and never return here.
    #[test]
    fn cli_main_child_entry() {
        if std::env::var_os("APR_CLI_MAIN_CHILD").is_none() {
            return;
        }
        // The real `main` runs on the 8 MiB main-thread stack; a libtest worker thread's
        // 2 MiB is too small for the full `Cli` parse, so give the child the same room.
        let rc = std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(super::cli_main)
            .expect("spawn cli_main thread")
            .join()
            .expect("cli_main thread panicked");
        println!("CLI_MAIN_RETURNED {rc:?}");
        std::process::exit(0);
    }

    #[test]
    fn cli_main_on_a_usage_error_exits_two_and_does_not_return() {
        let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
            .args([
                "--exact",
                "cli_main_exit::cli_main_child_entry",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("APR_CLI_MAIN_CHILD", "1")
            .env("NO_COLOR", "1")
            .output()
            .expect("spawn child test binary");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            !stdout.contains("CLI_MAIN_RETURNED"),
            "cli_main returned on a usage error: {stdout}"
        );
        assert_eq!(out.status.code(), Some(2), "{stdout}");
    }
}
