//! `pv grade <grading.yaml> <evidence.nt>` (GH-8690): judge an N-Triples
//! evidence graph against a grading contract.
//!
//! Exit codes:
//! - 0: pass (score >= pass_mark and every required clause passed)
//! - 1: fail (verdict failed, shape violation, or orphan clause)
//! - 2: unreadable or malformed input, or unsupported `--format`
//! - 3: nothing judged (empty evidence, contract SHA mismatch, unsupported clause kind)

use std::path::Path;

fn read_input(path: &Path) -> String {
    match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("error: {}: {err}", path.display());
            std::process::exit(2);
        }
    }
}

pub fn run(
    contract: &Path,
    evidence: &Path,
    behaviour: Option<&Path>,
    format: &str,
    public_only: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let fmt: pv_grade::GradeFormat = match format.parse() {
        Ok(f) => f,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(err.exit_code());
        }
    };

    let grading_yaml = read_input(contract);
    let evidence_nt = read_input(evidence);

    if let Some(behaviour_path) = behaviour {
        let behaviour_yaml = read_input(behaviour_path);
        if let Err(err) =
            pv_grade::check_grading_contract_against_behaviour(&grading_yaml, &behaviour_yaml)
        {
            eprintln!("error: {err}");
            std::process::exit(err.exit_code());
        }
    }

    match pv_grade::judge_evidence_with_options(&evidence_nt, &grading_yaml, public_only) {
        Ok((parsed_contract, verdict)) => {
            print!(
                "{}",
                pv_grade::render(&verdict, &parsed_contract, fmt, public_only)
            );
            if verdict.passed {
                Ok(())
            } else {
                std::process::exit(1);
            }
        }
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(err.exit_code());
        }
    }
}
