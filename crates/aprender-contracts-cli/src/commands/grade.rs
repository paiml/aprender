//! `pv grade <grading.yaml> <evidence.nt>` and `pv grade selftest <lab_dir>` (#8690).
//!
//! Exit codes: 0 pass, 1 fail (verdict failed, shape violation, orphan clause, or selftest failed),
//! 2 unreadable/malformed input or bad CLI usage, 3 nothing judged (empty evidence, SHA mismatch, unsupported).

use std::io::Write as _;
use std::path::{Path, PathBuf};

use pv_grade::{
    check_grading_contract_against_behaviour, format_verdict, judge_contract_with_options,
    selftest, GradeError, GradeOptions, VerdictFormat,
};

#[derive(clap::Args, Clone, Debug)]
#[command(args_conflicts_with_subcommands = true)]
pub struct GradeArgs {
    #[command(subcommand)]
    pub action: Option<GradeAction>,
    /// Path to the grading contract YAML
    #[arg(long = "contract", value_name = "GRADING_YAML")]
    pub contract_flag: Option<PathBuf>,
    /// Path to the N-Triples evidence graph (DRAFT format: the evidence graph format is a draft and may change)
    #[arg(long = "evidence", value_name = "EVIDENCE_NT")]
    pub evidence_flag: Option<PathBuf>,
    /// Path to the grading contract YAML
    #[arg(value_name = "GRADING_YAML")]
    pub contract_pos: Option<PathBuf>,
    /// Path to the N-Triples evidence graph (DRAFT format: the evidence graph format is a draft and may change)
    #[arg(value_name = "EVIDENCE_NT")]
    pub evidence_pos: Option<PathBuf>,
    /// Optional behaviour contract YAML to check against
    #[arg(long)]
    pub behaviour: Option<PathBuf>,
    /// Output format (`text`, `json`, `coursera`, `edx`)
    #[arg(long, default_value = "text")]
    pub format: String,
    /// Judge only public clauses (PRACTICE mode)
    #[arg(long)]
    pub public_only: bool,
}

#[derive(clap::Subcommand, Clone, Debug)]
pub enum GradeAction {
    /// Run G1-G6 grader self-proof over a lab fixture directory
    Selftest {
        /// Path to the lab fixture directory
        #[arg(value_name = "LAB_DIR")]
        lab_dir: PathBuf,
        /// Output format (`text` or `json`)
        #[arg(long, default_value = "text")]
        format: String,
    },
}

fn die(code: i32, msg: impl std::fmt::Display) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(code);
}

fn die_grade(err: GradeError) -> ! {
    die(err.exit_code(), err);
}

fn unwrap_or_die<T>(res: Result<T, GradeError>) -> T {
    match res {
        Ok(val) => val,
        Err(err) => die_grade(err),
    }
}

fn read_input(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| die(2, format!("{}: {e}", path.display())))
}

fn resolve_path<'a>(
    flag: Option<&'a PathBuf>,
    pos: Option<&'a PathBuf>,
    name: &str,
) -> Option<&'a Path> {
    match (flag, pos) {
        (Some(_), Some(_)) => die(
            2,
            format!("cannot specify both --{name} and positional {name}"),
        ),
        (Some(p), None) | (None, Some(p)) => Some(p.as_path()),
        (None, None) => None,
    }
}

fn emit_and_exit(
    text: &str,
    passed: bool,
    exit_code: i32,
) -> Result<(), Box<dyn std::error::Error>> {
    print!("{text}");
    let _ = std::io::stdout().flush();
    if passed {
        Ok(())
    } else {
        std::process::exit(exit_code);
    }
}

pub fn run(args: &GradeArgs) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(GradeAction::Selftest { lab_dir, format }) = &args.action {
        return run_selftest(lab_dir, format);
    }
    let (contract, evidence) = match (
        args.contract_flag.as_deref(),
        args.evidence_flag.as_deref(),
        args.contract_pos.as_deref(),
        args.evidence_pos.as_deref(),
    ) {
        (Some(c), None, Some(e), None) => (Some(c), Some(e)),
        _ => (
            resolve_path(
                args.contract_flag.as_ref(),
                args.contract_pos.as_ref(),
                "contract",
            ),
            resolve_path(
                args.evidence_flag.as_ref(),
                args.evidence_pos.as_ref(),
                "evidence",
            ),
        ),
    };
    let (Some(contract), Some(evidence)) = (contract, evidence) else {
        die(
            2,
            "expected `<GRADING_YAML> <EVIDENCE_NT>` (or `--contract ... --evidence ...`) or `selftest <LAB_DIR>`",
        );
    };

    let fmt: VerdictFormat = unwrap_or_die(args.format.parse());
    let contract_yaml = read_input(contract);
    let evidence_nt = read_input(evidence);
    if let Some(beh_path) = &args.behaviour {
        let beh_yaml = read_input(beh_path);
        if let Err(e) = check_grading_contract_against_behaviour(&contract_yaml, &beh_yaml) {
            die_grade(e);
        }
    }
    let opts = GradeOptions {
        public_only: args.public_only,
    };
    let verdict = unwrap_or_die(judge_contract_with_options(
        &contract_yaml,
        &evidence_nt,
        opts,
    ));
    let text = unwrap_or_die(format_verdict(&verdict, fmt));
    emit_and_exit(&text, verdict.passed, verdict.exit_code())
}

pub fn run_selftest(lab_dir: &Path, format: &str) -> Result<(), Box<dyn std::error::Error>> {
    let fmt: VerdictFormat = unwrap_or_die(format.parse());
    let receipt = unwrap_or_die(selftest::run_selftest(lab_dir));
    let text = unwrap_or_die(selftest::render_selftest(&receipt, fmt));
    emit_and_exit(&text, receipt.passed, receipt.exit_code())
}
