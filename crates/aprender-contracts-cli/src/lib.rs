//! `pv` -- provable-contracts CLI.
//!
//! The command surface lives here rather than in `main.rs` so that something
//! other than the `pv` binary can reach it: `apr pv <cmd>` and `pv <cmd>` now
//! call the same [`dispatch`].

pub mod cli;
pub mod commands;
pub mod contract_walk;
pub mod json_obj;
pub mod query_args;
pub mod readme_apr;
pub mod readme_cmd;
pub mod yaml;

// `PathBuf` is imported rather than fully qualified because the `#[cfg(test)]`
// include modules below open with `use super::*` and take it from here — as
// they did from `main.rs` before the command surface moved into this library.
use std::path::PathBuf;
use std::str::FromStr;

use clap::Parser;
use cli::Commands;

/// Glance form, printed by `pv -V`. One line, and it names the tool.
///
/// clap renders `{name} {version}`, so this yields
/// `pv 0.70.0 (817d63361) (aprender provable-contracts verifier)`. The bare
/// semver stays the SECOND whitespace field because `scripts/pv_bin.sh` reads it
/// positionally; the sha (G0.1, #4476, from `build.rs`) is what tells two trees
/// at the same workspace version apart.
const SHORT_VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (",
    env!("APR_GIT_SHA"),
    ") (aprender provable-contracts verifier)"
);

/// Full form, printed by `pv --version`.
///
/// Four things claim the name `pv` on a developer box: `pv(1)` the pipe viewer
/// from every distro, the `pv` crate on crates.io (also a pipe viewer, first
/// published 2019), this binary, and — until #2553 — the aprender facade. The
/// operator settled that this tool KEEPS the name (2026-08-21), which makes this
/// string the mitigation the project relies on, so it rules the others out by
/// name rather than merely describing itself. See #2559 and
/// `tests/version_identity.rs`.
const LONG_VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (",
    env!("APR_GIT_SHA"),
    ") (aprender provable-contracts verifier)\n",
    "crate aprender-contracts-cli — ",
    env!("CARGO_PKG_REPOSITORY"),
    "\n",
    "Verifies YAML contracts under contracts/; run `pv --help` for the command surface.\n",
    "This is NOT pv(1), the pipe viewer (distro package `pv`, or the `pv` crate on crates.io)."
);

/// Top-level CLI argument parser for the `pv` command
#[derive(Parser)]
#[command(
    name = "pv",
    about = "provable-contracts — papers to provable Rust kernels",
    version = SHORT_VERSION,
    long_version = LONG_VERSION
)]
pub struct Cli {
    /// The command to run
    #[command(subcommand)]
    pub command: Commands,

    /// Suppress non-essential output
    #[arg(short, long, global = true)]
    pub quiet: bool,

    /// Verbose output
    #[arg(short, long, global = true)]
    pub verbose: bool,
}

/// Dispatch a parsed CLI subcommand to its handler.
///
/// Public so `apr pv` executes the identical code path rather than a copy of
/// it. The `pv` binary keeps shipping under its own name -- that is a decided
/// design, not an oversight -- but the command surface lived in a `main.rs`,
/// importable by nothing, so `apr pv` could not exist.
///
/// # Errors
/// Propagates whatever the selected subcommand returns.
fn dispatch_extract(
    contract_dir: &std::path::Path,
    check: bool,
    gate_graph: bool,
    out: Option<&std::path::Path>,
    cells_out: Option<&std::path::Path>,
    release: &cli::ReleaseArgs,
) -> Result<(), Box<dyn std::error::Error>> {
    if gate_graph {
        if check
            || cells_out.is_some()
            || release
                .subject()
                .map_err(crate::contract_walk::ReleaseArgsRefused)?
                .is_some()
        {
            return Err(crate::contract_walk::ReleaseArgsRefused(
                "--gate-graph cannot be combined with --check, --cells-out, or --release-* flags"
                    .into(),
            )
            .into());
        }
        return commands::extract_rdf::run_gate_graph(contract_dir, out);
    }
    let subject = release
        .subject()
        .map_err(crate::contract_walk::ReleaseArgsRefused)?;
    commands::extract_rdf::run(contract_dir, check, subject.as_ref(), out, cells_out)
}

#[allow(clippy::too_many_lines)]
pub fn dispatch(command: Commands) -> Result<(), Box<dyn std::error::Error>> {
    match command {
        Commands::Explain {
            contract,
            format,
            binding,
        } => commands::explain::run(&contract, binding.as_deref(), &format),
        Commands::Validate {
            contract,
            check_ids,
        } => commands::validate::run(&contract, check_ids),
        Commands::CheckParity { contract } => commands::check_parity::run(&contract),
        Commands::Scaffold {
            contract,
            r#trait,
            output,
        } => commands::scaffold::run(&contract, r#trait, output.as_deref()),
        Commands::ExtractPytorch { target, output } => {
            commands::extract::run(&target, output.as_deref())
        }
        Commands::Codegen {
            contract_dir,
            output,
        } => commands::codegen::run(&contract_dir, output.as_deref()),
        Commands::Kani { contract } => commands::kani::run(&contract),
        Commands::Probar { contract, binding } => {
            commands::probar::run(&contract, binding.as_deref())
        }
        Commands::Status { contract } => commands::status::run(&contract),
        Commands::Audit {
            contract, binding, ..
        } => commands::audit::run(&contract, binding.as_deref()),
        Commands::Diff { old, new } => commands::diff::run(&old, &new),
        Commands::Discharge { action } => commands::discharge::run(action),
        Commands::Challenge { action } => commands::challenge::run(action),
        Commands::Census {
            contract_dir,
            format,
            json,
        } => {
            let as_json = json || matches!(format, cli::CensusFormat::Json);
            commands::census::run(&contract_dir, as_json)
        }
        Commands::Extract {
            contract_dir,
            check,
            gate_graph,
            out,
            cells_out,
            release,
        } => dispatch_extract(
            &contract_dir,
            check,
            gate_graph,
            out.as_deref(),
            cells_out.as_deref(),
            &release,
        ),
        Commands::Ontology { command } => commands::ontology::run(&command),
        Commands::Axioms {
            workspace,
            write,
            check,
            output,
            baseline,
        } => commands::axioms::run(&workspace, write, check, &output, &baseline),
        Commands::PtxAudit { receipt, contracts } => commands::ptx_audit::run(&receipt, &contracts),
        Commands::HwMatrixVerify {
            expected_sha,
            receipt,
        } => commands::hw_matrix::run(&receipt, expected_sha.as_deref()),
        Commands::Shacl { command } => match command {
            cli::ShaclCommand::Validate {
                shapes,
                data,
                format,
                w3c,
                require_focus,
                strict_severity,
                af_infer,
                af_single_pass,
            } => commands::shacl::run_validate(
                &shapes,
                &data,
                format,
                w3c,
                require_focus,
                strict_severity,
                af_infer,
                af_single_pass,
            ),
            cli::ShaclCommand::Infer {
                shapes,
                data,
                single_pass,
                fixpoint: _,
                out,
                combined_out,
                receipt,
                max_steps,
                max_derived,
                max_iterations,
            } => commands::shacl::run_infer(commands::shacl::InferArgs {
                shapes: &shapes,
                data: &data,
                single_pass,
                out: out.as_deref(),
                combined_out: combined_out.as_deref(),
                receipt: receipt.as_deref(),
                max_steps,
                max_derived,
                max_iterations,
            }),
            cli::ShaclCommand::Check { shapes } => commands::shape_check::run(&shapes),
            cli::ShaclCommand::Explain { shapes, data } => {
                commands::shape_explain::run(&shapes, data.as_deref())
            }
            cli::ShaclCommand::Stats { shapes, data } => commands::shape_stats::run(&shapes, &data),
            cli::ShaclCommand::Convert { input, out } => {
                commands::shacl::run_convert(&input, out.as_deref())
            }
        },
        Commands::ShapeValidate {
            data,
            shapes,
            format,
        } => commands::shape_validate::run(&data, &shapes, format),
        Commands::ShapeExplain { shapes, data } => {
            commands::shape_explain::run(&shapes, data.as_deref())
        }
        Commands::ShapeCheck { shapes } => commands::shape_check::run(&shapes),
        Commands::ShapeStats { shapes, data } => commands::shape_stats::run(&shapes, &data),
        Commands::Rdf {
            command: cli::RdfCommand::Nq { files },
        } => commands::rdf_nq::run(&files),
        Commands::Coverage {
            contract_dir,
            binding,
            fuzz,
            reverse,
            enforcement,
        } => commands::coverage::run(
            &contract_dir,
            binding.as_deref(),
            fuzz,
            reverse.as_deref(),
            enforcement.as_deref(),
        ),
        Commands::Generate {
            contract,
            output,
            binding,
            readme,
            ci,
            dry_run,
        } => commands::generate::run(&contract, &output, binding.as_deref(), readme, ci, dry_run),
        Commands::Graph {
            contract_dir,
            format,
        } => match commands::graph::GraphFormat::from_str(&format) {
            Ok(fmt) => commands::graph::run(&contract_dir, fmt),
            Err(e) => Err(e.into()),
        },
        Commands::CheckSymbolic { contract, json } => {
            commands::check_symbolic::run(&contract, json)
        }
        Commands::Equations { contract, format } => {
            match commands::equations::OutputFormat::from_str(&format) {
                Ok(fmt) => commands::equations::run(&contract, fmt),
                Err(e) => Err(e.into()),
            }
        }
        Commands::Lean {
            contract,
            output_dir,
        } => commands::lean::run(&contract, output_dir.as_deref()),
        Commands::LeanStatus { path } => commands::lean_status::run(&path),
        Commands::ProofStatus {
            path,
            binding,
            verify_bindings,
            format,
            table,
            kind,
        } => commands::proof_status::run(
            &path,
            binding.as_deref(),
            verify_bindings.as_deref(),
            &format,
            table,
            kind.as_deref(),
        ),
        Commands::Lint {
            contract_dir,
            min_score,
            binding,
            format,
            severity,
            strict,
            suppress,
            suppress_rule,
            suppress_file,
            rule,
            config,
            diff_ref,
            trend,
            show_trend,
            no_cache,
            cache_stats,
            coverage,
            min_coverage,
            crate_dir,
            min_level,
            explain,
            watch,
            strict_test_binding,
            strict_test_binding_only,
            armed_baseline_ref,
            gate,
            shape,
            data,
            release,
            ..
        } => {
            if let Some(ref rule_id) = explain {
                commands::lint::explain_rule(rule_id);
                return Ok(());
            }
            commands::lint::run(
                &contract_dir,
                binding.as_deref(),
                min_score,
                format.as_deref(),
                severity.as_deref(),
                strict,
                suppress.as_deref(),
                suppress_rule.as_deref(),
                suppress_file.as_deref(),
                &rule,
                config.as_deref(),
                diff_ref.as_deref(),
                trend,
                show_trend,
                no_cache,
                cache_stats,
                coverage,
                min_coverage,
                crate_dir.as_deref(),
                min_level.as_deref(),
                watch,
                strict_test_binding || strict_test_binding_only,
                strict_test_binding_only,
                armed_baseline_ref.as_deref(),
                &gate,
                commands::lint::shapes_options(
                    gate.iter().any(|g| g == "shapes").then_some("shapes"),
                    shape,
                    data.as_deref(),
                    &release,
                )?,
            )
        }
        Commands::Score {
            path,
            binding,
            format,
            min_score,
            summary,
            top_gaps,
            weights,
            pvscore,
            ..
        } => commands::score::run(
            &path,
            binding.as_deref(),
            &format,
            min_score,
            summary,
            top_gaps,
            weights.as_deref(),
            pvscore,
        ),
        Commands::Query(q) => commands::query::run(&commands::query::QueryCliParams {
            contract_dir: &q.contract_dir,
            query_str: &q.query,
            regex: q.regex,
            literal: q.literal,
            case_sensitive: q.case_sensitive,
            limit: q.limit,
            obligation: q.obligation.as_deref(),
            min_score: q.min_score,
            min_level: q.min_level,
            depends_on: q.depends_on.as_deref(),
            depended_by: q.depended_by.as_deref(),
            unproven: q.unproven,
            show_score: q.score,
            show_graph: q.graph,
            show_paper: q.paper,
            show_proof_status: q.proof_status,
            show_binding: q.binding_info,
            binding_gaps: q.binding_gaps,
            show_diff: q.diff,
            show_pagerank: q.pagerank,
            show_call_sites: q.call_sites,
            show_violations: q.violations,
            show_coverage_map: q.coverage_map,
            project_filter: q.project.as_deref(),
            include_project: q.include_project.as_deref(),
            tier: q.tier,
            class: q.class,
            kind: q.kind.as_deref(),
            all_projects: q.all_projects,
            rebuild_index: q.rebuild_index,
            binding: q.binding.as_deref(),
            format: &q.format,
            exit_code: q.exit_code,
        }),
        Commands::Invariants { contract } => commands::invariants::run(&contract),
        Commands::Coq { contract } => commands::coq::run(&contract),
        Commands::Fuzz { contract } => commands::fuzz::run(&contract),
        Commands::Mirai { contract } => commands::mirai::run(&contract),
        Commands::Flux { contract } => commands::flux::run(&contract),
        Commands::Tla { contract_dir } => commands::tla::run(&contract_dir),
        Commands::Book {
            contract_dir,
            output,
            update_summary,
            summary_path,
            dry_run,
        } => commands::book::run(
            &contract_dir,
            &output,
            update_summary,
            summary_path.as_deref(),
            dry_run,
        ),
        Commands::Infer {
            crate_dir,
            binding,
            contract_dir,
            top,
        } => commands::infer::run(&crate_dir, &binding, &contract_dir, top),
        Commands::Obligations { root, gate } => commands::obligations::run(&root, gate),
        Commands::Unlock {
            contract,
            reason,
            dry_run,
        } => commands::unlock::run(&contract, &reason, dry_run),
        Commands::Roofline {
            contract_dir,
            params,
            bits,
            hardware,
            format,
        } => commands::roofline::run(&contract_dir, params, bits, &hardware, &format),
        Commands::Pipeline { pipeline, format } => commands::pipeline::run(&pipeline, &format),
        Commands::Kaizen {
            contract_dir,
            src_root,
            repo,
            dry_run,
            codegen,
            fix,
            json,
            min_score,
        } => {
            let default_root = PathBuf::from("..");
            let root = src_root.as_deref().unwrap_or(&default_root);
            commands::kaizen::run(
                &contract_dir,
                root,
                repo.as_deref(),
                dry_run || !fix, // default to dry-run unless --fix
                codegen || fix,  // --fix implies --codegen
                fix,
                json,
                min_score,
            )
        }
        Commands::VerifyBindings {
            binding,
            output,
            crate_name,
        } => commands::verify_bindings::run(&binding, output.as_deref(), crate_name.as_deref()),
        Commands::Certify {
            contract_dir,
            config,
            output,
        } => commands::certify::run(&contract_dir, config.as_deref(), output.as_deref()),
        Commands::VerifyStructure {
            contract_dir,
            config,
            model,
        } => commands::verify_structure::run(&contract_dir, config.as_deref(), model.as_deref()),
        Commands::VerifyPipeline {
            contract_dir,
            format,
        } => commands::verify_pipeline::run(&contract_dir, &format),
        Commands::Migrate {
            contract_dir,
            dry_run,
        } => commands::migrate::run(&contract_dir, dry_run),
        Commands::Grade(args) => commands::grade::run(&args),
        Commands::Style(args) => commands::style::run(&args),
    }
}

/// Dispatch a parsed CLI subcommand and return its exact numeric process exit
/// code (`0` pass, `1` reject/error, `2` decline), printing `{verdict}: {e}`
/// to stderr identically to standalone `pv`.
///
/// Used by both standalone `pv` ([`run`] / [`run_cli_code`]) and `apr pv` /
/// `apr contract` so stdout, stderr, and exit codes (0 / 1 / 2) never drift.
pub fn dispatch_exit_code(command: Commands) -> i32 {
    if let Err(e) = dispatch(command) {
        // PVL-1 (PMAT-1099): a refused EMPTY corpus is a DECLINE — exit 2 and the
        // `decline:` (exit 2, nothing was measured), `reject:` (exit 1, measured and
        // failed) or `error:` — PVL-001 §0's vocabulary, one definition in
        // contract_walk::verdict_for so the word and the exit code cannot drift.
        let code = contract_walk::exit_code_for(e.as_ref());
        let verdict = contract_walk::verdict_for(e.as_ref());
        eprintln!("{verdict}: {e}");
        return code;
    }
    0
}

/// Parse an explicit argument iterator and run one command, returning its
/// numeric process exit code (`0` pass, `1` reject/error, `2` decline/usage).
pub fn run_cli_code<I, T>(args: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(err) => {
            let code = err.exit_code();
            let _ = err.print();
            return code;
        }
    };
    let _ = (cli.quiet, cli.verbose);
    dispatch_exit_code(cli.command)
}

/// Parse an explicit argument iterator and run one command, returning a
/// [`std::process::ExitCode`].
pub fn run_cli_from<I, T>(args: I) -> std::process::ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let code = run_cli_code(args);
    std::process::ExitCode::from(u8::try_from(code).unwrap_or(1))
}

/// Parse `argv` and run one command, exiting non-zero on failure. This is the
/// whole of the standalone `pv` binary.
pub fn run() {
    let code = run_cli_code(std::env::args_os());
    if code != 0 {
        std::process::exit(code);
    }
}

#[cfg(test)]
#[path = "../tests/includes/version_identity_unit.rs"]
mod version_identity_unit;

#[cfg(test)]
#[path = "../tests/includes/dispatch_tests.rs"]
mod dispatch_tests;

#[cfg(test)]
#[path = "../tests/includes/dispatch_query_tests.rs"]
mod dispatch_query_tests;
