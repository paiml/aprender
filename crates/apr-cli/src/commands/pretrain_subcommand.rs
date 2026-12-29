//! Backwards-compatible `apr pretrain` subcommands for APR-PRETRAIN-001 manifests.
//!
//! Supports `apr pretrain {validate, sweep, run, eval}` without altering any
//! existing `apr pretrain --dataset ... --tokenizer ... --run-dir ...` flags.

use std::path::{Path, PathBuf};

use clap::Subcommand;
use entrenar::pretrain_engine::{verify_step_dir, PretrainManifest};

use crate::error::{CliError, Result};

/// Declarative APR-PRETRAIN-001 subcommands under `apr pretrain`.
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum PretrainSubcommand {
    /// Validate an `apr-pretrain/v1` YAML manifest (schema, vocab, arch, mixture, WSD, Jidoka).
    Validate {
        /// Path to `pretrain.yaml` manifest.
        config: PathBuf,
    },
    /// Validate and plan an IsoFLOP scaling-law sweep from an `apr-pretrain/v1` YAML manifest.
    Sweep {
        /// Path to `sweep.yaml` manifest.
        config: PathBuf,
    },
    /// Run or resume an `apr-pretrain/v1` pre-training manifest with atomic checkpoints.
    Run {
        /// Path to `pretrain.yaml` manifest.
        config: PathBuf,
        /// Optional checkpoint resume policy (`auto` or checkpoint step/path).
        #[arg(long)]
        resume: Option<String>,
    },
    /// Verify and evaluate a committed `.apr` pre-training checkpoint step directory.
    Eval {
        /// Path to committed `step_*` checkpoint directory.
        #[arg(long)]
        ckpt: PathBuf,
    },
}

/// Dispatches either an APR-PRETRAIN-001 subcommand or legacy `apr pretrain` flags.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_pretrain(
    action: Option<&PretrainSubcommand>,
    dataset: Option<&Path>,
    tokenizer: Option<&Path>,
    run_dir: Option<&Path>,
    mode: crate::commands::pretrain::PretrainMode,
    lr: Option<f32>,
    num_steps: usize,
    warmup_steps: Option<usize>,
    batch_size: usize,
    seq_length: usize,
    steps_per_epoch: usize,
    seed: u64,
    target_val_loss: Option<f32>,
    vocab_size: u32,
    synthetic: bool,
    device: &str,
    init: Option<&Path>,
    force_under_provisioned: bool,
    val_shard: Option<&Path>,
    json_output: bool,
) -> Result<()> {
    if let Some(sub) = action {
        let legacy_flags = [
            dataset.is_some(),
            tokenizer.is_some(),
            run_dir.is_some(),
            lr.is_some(),
            warmup_steps.is_some(),
            target_val_loss.is_some(),
            init.is_some(),
            val_shard.is_some(),
            synthetic,
            force_under_provisioned,
        ];
        if legacy_flags.into_iter().any(|set| set) {
            return Err(CliError::ValidationFailed(
                "legacy `apr pretrain` flags cannot be combined with a subcommand".into(),
            ));
        }
        return dispatch_subcommand(sub, json_output);
    }
    let missing = |flag: &str| {
        CliError::ValidationFailed(format!(
            "missing required {flag} (or use `apr pretrain <validate|sweep|run|eval>`)"
        ))
    };
    let ds = dataset.ok_or_else(|| missing("--dataset <PATH>"))?;
    let tok = tokenizer.ok_or_else(|| missing("--tokenizer <DIR>"))?;
    let rd = run_dir.ok_or_else(|| missing("--run-dir <DIR>"))?;
    crate::commands::pretrain::run(
        ds,
        tok,
        rd,
        mode,
        lr,
        num_steps,
        warmup_steps,
        batch_size,
        seq_length,
        steps_per_epoch,
        seed,
        target_val_loss,
        vocab_size,
        synthetic,
        device,
        init,
        force_under_provisioned,
        val_shard,
        json_output,
    )
}

/// Executes an `apr pretrain` APR-PRETRAIN-001 subcommand.
pub(crate) fn dispatch_subcommand(sub: &PretrainSubcommand, json_output: bool) -> Result<()> {
    match sub {
        PretrainSubcommand::Validate { config } => {
            let manifest = PretrainManifest::from_yaml_file(config)
                .map_err(|e| CliError::ValidationFailed(e.to_string()))?;
            let total_tokens = manifest
                .data
                .stages
                .iter()
                .try_fold(0u64, |acc, s| acc.checked_add(s.tokens))
                .ok_or_else(|| {
                    CliError::ValidationFailed("cumulative stage tokens overflow u64".into())
                })?;
            if json_output {
                let payload = serde_json::json!({
                    "status": "valid",
                    "schema": manifest.schema,
                    "run_id": manifest.run_id,
                    "vocab_size_aligned": manifest.tokenizer.vocab_size_aligned,
                    "stages": manifest.data.stages.len(),
                    "total_tokens": total_tokens,
                });
                println!("{payload}");
            } else {
                println!(
                    "VALID {} (run_id={}, vocab_aligned={}, stages={}, tokens={})",
                    config.display(),
                    manifest.run_id,
                    manifest.tokenizer.vocab_size_aligned,
                    manifest.data.stages.len(),
                    total_tokens
                );
            }
            Ok(())
        }
        PretrainSubcommand::Sweep { config } => {
            let manifest = PretrainManifest::from_yaml_file(config)
                .map_err(|e| CliError::ValidationFailed(e.to_string()))?;
            Err(CliError::ValidationFailed(format!(
                "apr pretrain sweep: manifest '{}' is valid, but IsoFLOP sweep runner is not yet implemented in Phase 1",
                manifest.run_id
            )))
        }
        PretrainSubcommand::Run { config, resume } => {
            let manifest = PretrainManifest::from_yaml_file(config)
                .map_err(|e| CliError::ValidationFailed(e.to_string()))?;
            let mode = resume.as_deref().unwrap_or("fresh");
            Err(CliError::ValidationFailed(format!(
                "apr pretrain run: manifest '{}' (resume={mode}) is valid, but declarative runner is not yet implemented in Phase 1",
                manifest.run_id
            )))
        }
        PretrainSubcommand::Eval { ckpt } => {
            let manifest = verify_step_dir(ckpt).map_err(|e| {
                CliError::ValidationFailed(format!("checkpoint verification failed: {e}"))
            })?;
            Err(CliError::ValidationFailed(format!(
                "apr pretrain eval: checkpoint step {} verified (BLAKE3 ok), but evaluation runner is not yet implemented in Phase 1",
                manifest.step
            )))
        }
    }
}

#[cfg(test)]
#[path = "pretrain_subcommand_tests.rs"]
mod tests;
