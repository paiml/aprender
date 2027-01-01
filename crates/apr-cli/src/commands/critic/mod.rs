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

struct OutputMode {
    json: bool,
    quiet: bool,
}

struct EmitNtRequest<'a> {
    report_path: Option<&'a Path>,
    receipt_path: Option<&'a Path>,
    diff_path: Option<&'a Path>,
    out_path: &'a Path,
    commit_sha: &'a str,
    model_digest: &'a str,
    high_effort: bool,
}

struct VerifyRequest<'a> {
    rollouts_path: &'a Path,
    out_path: &'a Path,
    max_workers: usize,
    vendor_dir: &'a Path,
    timeout_secs: u64,
    export_sft: Option<&'a Path>,
    min_reward: f64,
}

pub(crate) fn run(command: &CriticCommands, json: bool, quiet: bool) -> Result<()> {
    let mode = OutputMode { json, quiet };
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
            &EmitNtRequest {
                report_path: report.as_deref(),
                receipt_path: receipt.as_deref(),
                diff_path: diff.as_deref(),
                out_path: out.as_ref(),
                commit_sha: commit_sha.as_ref(),
                model_digest: model_digest.as_ref(),
                high_effort: !*low_effort,
            },
            &mode,
        ),
        CriticCommands::Mutate { input, out, seed } => {
            cmd_mutate(input.as_ref(), out.as_ref(), *seed, &mode)
        }
        CriticCommands::Verify {
            rollouts,
            out,
            max_workers,
            vendor_dir,
            timeout_secs,
            export_sft,
            min_reward,
        } => cmd_verify(
            &VerifyRequest {
                rollouts_path: rollouts.as_ref(),
                out_path: out.as_ref(),
                max_workers: *max_workers,
                vendor_dir: vendor_dir.as_ref(),
                timeout_secs: *timeout_secs,
                export_sft: export_sft.as_deref(),
                min_reward: *min_reward,
            },
            &mode,
        ),
        CriticCommands::Review {
            diff,
            endpoint,
            model,
            ledger,
            enforce,
        } => cmd_review(
            diff.as_ref(),
            endpoint.as_ref(),
            model.as_ref(),
            ledger.as_deref(),
            *enforce,
            &mode,
        ),
        CriticCommands::Orchestrate { config, dry_run } => {
            cmd_orchestrate(config.as_ref(), *dry_run, &mode)
        }
    }
}

fn cmd_emit_nt(req: &EmitNtRequest<'_>, mode: &OutputMode) -> Result<()> {
    let nt = match (req.report_path, req.receipt_path) {
        (Some(rp), None) => {
            let raw = fs::read_to_string(rp)
                .map_err(|e| CliError::ValidationFailed(format!("read {}: {e}", rp.display())))?;
            let (think_tokens, report) = if req.high_effort || raw.starts_with("<think>\n") {
                envelope::parse_wire_envelope(&raw, req.high_effort)
                    .map_err(CliError::ValidationFailed)?
            } else {
                let parsed: envelope::CriticReviewReport = serde_json::from_str(&raw)
                    .map_err(|e| CliError::ValidationFailed(format!("raw JSON error: {e}")))?;
                (0, parsed)
            };
            let diff_map = match req.diff_path {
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
            envelope::emit_report_nt(&report, req.commit_sha, req.model_digest, think_tokens)
                .map_err(CliError::ValidationFailed)?
        }
        (None, Some(rcp)) => {
            let raw = fs::read_to_string(rcp)
                .map_err(|e| CliError::ValidationFailed(format!("read {}: {e}", rcp.display())))?;
            let receipt: envelope::CheckpointReceiptInput = serde_json::from_str(&raw)
                .map_err(|e| CliError::ValidationFailed(format!("receipt JSON error: {e}")))?;
            envelope::emit_receipt_nt(&receipt).map_err(CliError::ValidationFailed)?
        }
        _ => {
            return Err(CliError::ValidationFailed(
                "specify exactly one of --report <FILE> or --receipt <FILE>".to_string(),
            ));
        }
    };

    fs::write(req.out_path, &nt).map_err(|e| {
        CliError::ValidationFailed(format!("write {}: {e}", req.out_path.display()))
    })?;
    if !mode.quiet {
        if mode.json {
            let obj = serde_json::json!({
                "status": "ok",
                "out": req.out_path.display().to_string(),
                "triples": nt.lines().count(),
            });
            println!("{obj}");
        } else {
            println!(
                "ok: wrote {} triples to {}",
                nt.lines().count(),
                req.out_path.display()
            );
        }
    }
    Ok(())
}

fn cmd_mutate(input: &Path, out: &Path, seed: u64, mode: &OutputMode) -> Result<()> {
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
    if !mode.quiet {
        if mode.json {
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

fn cmd_verify(req: &VerifyRequest<'_>, mode: &OutputMode) -> Result<()> {
    let raw = fs::read_to_string(req.rollouts_path).map_err(|e| {
        CliError::ValidationFailed(format!("read {}: {e}", req.rollouts_path.display()))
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

    let raw_scored =
        verifier::score_batch_bounded(items, req.vendor_dir, req.max_workers, req.timeout_secs);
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
    fs::write(req.out_path, body).map_err(|e| {
        CliError::ValidationFailed(format!("write {}: {e}", req.out_path.display()))
    })?;

    let mut sft_count = 0usize;
    if let Some(sft_path) = req.export_sft {
        if !req.min_reward.is_finite() {
            return Err(CliError::ValidationFailed(
                "--min-reward must be a finite number".to_string(),
            ));
        }
        let min_reward_milli = (req.min_reward * 1000.0).round() as i32;
        let sft_rows = verifier::export_rest_sft_rows(&raw_scored, min_reward_milli);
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

    if !mode.quiet {
        if mode.json {
            let obj = serde_json::json!({
                "status": "ok",
                "scored": trainable.len(),
                "zero_signal_groups_dropped": dropped,
                "rest_sft_exported": sft_count,
                "out": req.out_path.display().to_string(),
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
    mode: &OutputMode,
) -> Result<()> {
    let diff_context = fs::read_to_string(diff_path)
        .map_err(|e| CliError::ValidationFailed(format!("read {}: {e}", diff_path.display())))?;
    let outcome =
        review::run_three_pass_review(endpoint, model, &diff_context, ledger_path, enforce)
            .map_err(CliError::ValidationFailed)?;

    if !mode.quiet {
        if mode.json {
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

fn cmd_orchestrate(config_path: &Path, dry_run: bool, mode: &OutputMode) -> Result<()> {
    let raw = fs::read_to_string(config_path)
        .map_err(|e| CliError::ValidationFailed(format!("read {}: {e}", config_path.display())))?;
    let cfg: orchestrate::OrchestrateConfig = serde_json::from_str(&raw)
        .map_err(|e| CliError::ValidationFailed(format!("orchestrate config JSON error: {e}")))?;
    let stages = orchestrate::run_orchestrate(&cfg, dry_run).map_err(CliError::ValidationFailed)?;

    if !mode.quiet {
        if mode.json {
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
