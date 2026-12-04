//! `aprender-pr-runner-labels <workflows-dir>`: the Rust judge behind scripts/check-pr-runner-labels.sh.
//! Prints one `PASS` line or one `FAIL` line per violation; exits 1 on any FAIL.

use provable_contracts::pr_runner_labels::judge_dir;
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| ".github/workflows".to_string());
    match judge_dir(Path::new(&dir)) {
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
