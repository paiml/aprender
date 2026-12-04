//! `aprender-pr-runner-labels <workflows-dir>`: the Rust judge behind scripts/check-pr-runner-labels.sh.
//! Prints one `PASS` line or one `FAIL` line per violation; exits 1 on any FAIL.
//! `--version` / `-V` prints the version and the commit it was built from; `--help` / `-h` prints usage.
//! Both exit 0. An unknown flag exits 2 with the usage on stderr.

use provable_contracts::pr_runner_labels::judge_dir;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: aprender-pr-runner-labels [--version | --help | <workflows-dir>]\n\
Judges every workflow file in <workflows-dir> (default .github/workflows) for discriminating runner labels.\n\
Exit 0 when every file passes, 1 on any FAIL line, 2 on a usage error.";

fn version_line() -> String {
    format!(
        "aprender-pr-runner-labels {} ({})",
        env!("CARGO_PKG_VERSION"),
        env!("APR_GIT_SHA")
    )
}

fn main() -> ExitCode {
    let arg = std::env::args().nth(1);
    match arg.as_deref() {
        Some("--version" | "-V") => {
            println!("{}", version_line());
            ExitCode::SUCCESS
        }
        Some("--help" | "-h") => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some(flag) if flag.starts_with('-') => {
            eprintln!("unknown option: {flag}\n{USAGE}");
            ExitCode::from(2)
        }
        _ => judge(&arg.unwrap_or_else(|| ".github/workflows".to_string())),
    }
}

fn judge(dir: &str) -> ExitCode {
    match judge_dir(Path::new(dir)) {
        Ok(n) => {
            println!("PASS {n} workflow file(s) judged in {dir}");
            ExitCode::SUCCESS
        }
        Err(lines) => {
            for line in lines {
                println!("{line}");
            }
            ExitCode::FAILURE
        }
    }
}
