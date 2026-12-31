//! `apr critic` (`QWEN4-CRITIC-001` Phase 1): pure-Rust neurosymbolic PR critic
//! tooling — wire-envelope parsing & N-Triples emission, seeded surgical AST/SHACL
//! mutation, bounded Bubblewrap dual-worktree verification & ReST-SFT export,
//! zero-weight 3-pass shadow review, and Stage-A orchestration.

pub mod envelope;
pub mod mutator;
pub mod orchestrate;
pub mod review;
pub mod verifier;

#[cfg(test)]
mod tests;

use std::fs;
use std::path::Path;

use crate::error::{CliError, Result};
use crate::CriticCommands;

pub(crate) fn run(command: &CriticCommands, json: bool, quiet: bool) -> Result<()> {
    match command {
        CriticCommands::EmitNt {
            report,
            receipt,
            diff,
            out,
            commit_sha,
            model_digest,
            low_effort,
        } => cmd_emit_nt(
            report.as_deref(),
            receipt.as_deref(),
            diff.as_deref(),
            out,
            commit_sha,
            model_digest,
            !*low_effort,
            json,
            quiet,
        ),
        CriticCommands::Mutate { input, out, seed } => cmd_mutate(input, out, *seed, json, quiet),
        CriticCommands::Verify {
            rollouts,
            out,
            max_workers,
            vendor_dir,
            timeout_secs,
            export_sft,
            min_reward,
        } => cmd_verify(
            rollouts,
            out,
            *max_workers,
            vendor_dir,
            *timeout_secs,
            export_sft.as_deref(),
            *min_reward,
            json,
            quiet,
        ),
        CriticCommands::Review {
            diff,
            endpoint,
            model,
            ledger,
            enforce,
        } => cmd_review(
            diff,
            endpoint,
            model,
            ledger.as_deref(),
            *enforce,
            json,
            quiet,
        ),
        CriticCommands::Orchestrate { config, dry_run } => {
            cmd_orchestrate(config, *dry_run, json, quiet)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_emit_nt(
    report_path: Option<&Path>,
    receipt_path: Option<&Path>,
    diff_path: Option<&Path>,
    out_path: &Path,
    commit_sha: &str,
    model_digest: &str,
    high_effort: bool,
    json: bool,
    quiet: bool,
) -> Result<()> {
    let nt = match (report_path, receipt_path) {
        (Some(rp), None) => {
            let raw = fs::read_to_string(rp)
                .map_err(|e| CliError::ValidationFailed(format!("read {}: {e}", rp.display())))?;
            let (think_tokens, report) = if raw.starts_with("<think>\n") {
                envelope::parse_wire_envelope(&raw, high_effort)
                    .map_err(CliError::ValidationFailed)?
            } else {
                let parsed: envelope::CriticReviewReport = serde_json::from_str(&raw)
                    .map_err(|e| CliError::ValidationFailed(format!("raw JSON error: {e}")))?;
                (1, parsed)
            };
            let diff_map = match diff_path {
                Some(dp) => {
                    let d = fs::read_to_string(dp).map_err(|e| {
                        CliError::ValidationFailed(format!("read diff {}: {e}", dp.display()))
                    })?;
                    Some(envelope::parse_diff_post_image_lines(&d))
                }
                None => None,
            };
            envelope::validate_report_semantics(&report, diff_map.as_ref())
                .map_err(CliError::ValidationFailed)?;
            envelope::emit_report_nt(&report, commit_sha, model_digest, think_tokens)
        }
        (None, Some(rcp)) => {
            let raw = fs::read_to_string(rcp)
                .map_err(|e| CliError::ValidationFailed(format!("read {}: {e}", rcp.display())))?;
            let receipt: envelope::CheckpointReceiptInput = serde_json::from_str(&raw)
                .map_err(|e| CliError::ValidationFailed(format!("receipt JSON error: {e}")))?;
            envelope::emit_receipt_nt(&receipt)
        }
        _ => {
            return Err(CliError::ValidationFailed(
                "specify exactly one of --report <FILE> or --receipt <FILE>".to_string(),
            ));
        }
    };

    fs::write(out_path, &nt)
        .map_err(|e| CliError::ValidationFailed(format!("write {}: {e}", out_path.display())))?;
    if !quiet {
        if json {
            let obj = serde_json::json!({
                "status": "ok",
                "out": out_path.display().to_string(),
                "triples": nt.lines().count(),
            });
            println!("{obj}");
        } else {
            println!(
                "ok: wrote {} triples to {}",
                nt.lines().count(),
                out_path.display()
            );
        }
    }
    Ok(())
}

fn cmd_mutate(input: &Path, out: &Path, seed: u64, json: bool, quiet: bool) -> Result<()> {
    let src = fs::read_to_string(input)
        .map_err(|e| CliError::ValidationFailed(format!("read {}: {e}", input.display())))?;
    let is_ttl = input
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ttl"));
    let lines =
        mutator::generate_mutation_rows(&src, is_ttl, seed).map_err(CliError::ValidationFailed)?;
    let body = if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    };
    fs::write(out, body)
        .map_err(|e| CliError::ValidationFailed(format!("write {}: {e}", out.display())))?;
    if !quiet {
        if json {
            let obj = serde_json::json!({
                "status": "ok",
                "mutants": lines.len(),
                "out": out.display().to_string(),
            });
            println!("{obj}");
        } else {
            println!(
                "ok: emitted {} mutant rows to {}",
                lines.len(),
                out.display()
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_verify(
    rollouts_path: &Path,
    out_path: &Path,
    max_workers: usize,
    vendor_dir: &Path,
    timeout_secs: u64,
    export_sft: Option<&Path>,
    min_reward: f64,
    json: bool,
    quiet: bool,
) -> Result<()> {
    let raw = fs::read_to_string(rollouts_path).map_err(|e| {
        CliError::ValidationFailed(format!("read {}: {e}", rollouts_path.display()))
    })?;
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: verifier::RolloutItem = serde_json::from_str(trimmed).map_err(|e| {
            CliError::ValidationFailed(format!("rollout JSONL line {}: {e}", idx + 1))
        })?;
        items.push(item);
    }

    let raw_scored = verifier::score_batch_bounded(items, vendor_dir, max_workers, timeout_secs);
    let (trainable, dropped) = verifier::normalize_and_filter_groups(raw_scored.clone());

    let mut out_lines = Vec::with_capacity(trainable.len());
    for row in &trainable {
        let s = serde_json::to_string(row)
            .map_err(|e| CliError::ValidationFailed(format!("serialize scored row: {e}")))?;
        out_lines.push(s);
    }
    let body = if out_lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", out_lines.join("\n"))
    };
    fs::write(out_path, body)
        .map_err(|e| CliError::ValidationFailed(format!("write {}: {e}", out_path.display())))?;

    let mut sft_count = 0usize;
    if let Some(sft_path) = export_sft {
        let sft_rows = verifier::export_rest_sft_rows(&raw_scored, min_reward);
        sft_count = sft_rows.len();
        let mut sft_lines = Vec::with_capacity(sft_rows.len());
        for row in &sft_rows {
            let s = serde_json::to_string(row)
                .map_err(|e| CliError::ValidationFailed(format!("serialize sft row: {e}")))?;
            sft_lines.push(s);
        }
        let sft_body = if sft_lines.is_empty() {
            String::new()
        } else {
            format!("{}\n", sft_lines.join("\n"))
        };
        fs::write(sft_path, sft_body).map_err(|e| {
            CliError::ValidationFailed(format!("write {}: {e}", sft_path.display()))
        })?;
    }

    if !quiet {
        if json {
            let obj = serde_json::json!({
                "status": "ok",
                "scored": trainable.len(),
                "zero_signal_groups_dropped": dropped,
                "rest_sft_exported": sft_count,
                "out": out_path.display().to_string(),
            });
            println!("{obj}");
        } else {
            println!(
                "ok: scored={} dropped_groups={} sft_exported={}",
                trainable.len(),
                dropped,
                sft_count
            );
        }
    }
    Ok(())
}

fn cmd_review(
    diff_path: &Path,
    endpoint: &str,
    model: &str,
    ledger_path: Option<&Path>,
    enforce: bool,
    json: bool,
    quiet: bool,
) -> Result<()> {
    let diff_context = fs::read_to_string(diff_path)
        .map_err(|e| CliError::ValidationFailed(format!("read {}: {e}", diff_path.display())))?;
    let outcome = review::run_three_pass_review(endpoint, model, &diff_context, ledger_path)
        .map_err(CliError::ValidationFailed)?;

    if !quiet {
        if json {
            let s = serde_json::to_string(&outcome)
                .map_err(|e| CliError::ValidationFailed(format!("serialize review: {e}")))?;
            println!("{s}");
        } else {
            for p in &outcome.passes {
                println!(
                    "[{}] verdict={} valid={}",
                    p.pass, p.verdict, p.envelope_valid
                );
            }
        }
    }

    if review::should_fail_exit(&outcome, enforce) {
        return Err(CliError::ValidationFailed(
            "critic review emitted validated BLOCK under --enforce".to_string(),
        ));
    }
    Ok(())
}

fn cmd_orchestrate(config_path: &Path, dry_run: bool, json: bool, quiet: bool) -> Result<()> {
    let raw = fs::read_to_string(config_path)
        .map_err(|e| CliError::ValidationFailed(format!("read {}: {e}", config_path.display())))?;
    let cfg: orchestrate::OrchestrateConfig = serde_json::from_str(&raw)
        .map_err(|e| CliError::ValidationFailed(format!("orchestrate config JSON error: {e}")))?;
    let stages = orchestrate::run_orchestrate(&cfg, dry_run).map_err(CliError::ValidationFailed)?;

    if !quiet {
        if json {
            let obj = serde_json::json!({
                "status": "ok",
                "dry_run": dry_run,
                "stages": stages,
            });
            println!("{obj}");
        } else {
            for s in &stages {
                println!("[{}] {}", s.name, s.command.join(" "));
            }
        }
    }
    Ok(())
}
