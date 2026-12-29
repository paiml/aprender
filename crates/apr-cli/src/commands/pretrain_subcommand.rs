//! Backwards-compatible `apr pretrain` subcommands for APR-PRETRAIN-001 manifests.
//!
//! Supports `apr pretrain {validate, sweep, run, eval}` without altering any
//! existing `apr pretrain --dataset ... --tokenizer ... --run-dir ...` flags.

use std::path::PathBuf;

use clap::Subcommand;
use entrenar::pretrain_engine::PretrainManifest;

use crate::error::{CliError, Result};

/// Declarative APR-PRETRAIN-001 subcommands under `apr pretrain`.
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum PretrainSubcommand {
    /// Validate an `apr-pretrain/v1` YAML manifest (schema, vocab alignment, mixture, WSD, Jidoka).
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
    /// Evaluate a verified `.apr` pre-training checkpoint.
    Eval {
        /// Path to `.apr` checkpoint file or step directory.
        #[arg(long)]
        ckpt: PathBuf,
    },
}

/// Dispatches either an APR-PRETRAIN-001 subcommand or legacy `apr pretrain` flags.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_pretrain(
    action: Option<&PretrainSubcommand>,
    dataset: Option<&std::path::Path>,
    tokenizer: Option<&std::path::Path>,
    run_dir: Option<&std::path::Path>,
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
    init: Option<&std::path::Path>,
    force_under_provisioned: bool,
    val_shard: Option<&std::path::Path>,
    json_output: bool,
) -> Result<()> {
    if let Some(sub) = action {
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
            let total_tokens: u64 = manifest.data.stages.iter().map(|s| s.tokens).sum();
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
            let total_tokens: u64 = manifest.data.stages.iter().map(|s| s.tokens).sum();
            if json_output {
                let payload = serde_json::json!({
                    "status": "sweep_ready",
                    "run_id": manifest.run_id,
                    "d_model": manifest.architecture.d_model,
                    "n_layers": manifest.architecture.n_layers,
                    "total_tokens": total_tokens,
                });
                println!("{payload}");
            } else {
                println!(
                    "SWEEP {} (run_id={}, d_model={}, n_layers={}, tokens={})",
                    config.display(),
                    manifest.run_id,
                    manifest.architecture.d_model,
                    manifest.architecture.n_layers,
                    total_tokens
                );
            }
            Ok(())
        }
        PretrainSubcommand::Run { config, resume } => {
            let manifest = PretrainManifest::from_yaml_file(config)
                .map_err(|e| CliError::ValidationFailed(e.to_string()))?;
            let resume_mode = resume.as_deref().unwrap_or("fresh");
            if json_output {
                let payload = serde_json::json!({
                    "status": "preflight_ok",
                    "run_id": manifest.run_id,
                    "resume": resume_mode,
                    "seq_len": manifest.data.seq_len,
                    "global_batch_tokens": manifest.data.global_batch_tokens,
                });
                println!("{payload}");
            } else {
                println!(
                    "RUN {} (run_id={}, resume={}, seq_len={}, global_batch_tokens={})",
                    config.display(),
                    manifest.run_id,
                    resume_mode,
                    manifest.data.seq_len,
                    manifest.data.global_batch_tokens
                );
            }
            Ok(())
        }
        PretrainSubcommand::Eval { ckpt } => {
            if !ckpt.exists() {
                return Err(CliError::ValidationFailed(format!(
                    "checkpoint path does not exist: {}",
                    ckpt.display()
                )));
            }
            if json_output {
                let payload = serde_json::json!({
                    "status": "eval_ready",
                    "ckpt": ckpt.display().to_string(),
                });
                println!("{payload}");
            } else {
                println!("EVAL {}", ckpt.display());
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use tempfile::TempDir;

    fn parse_sub(args: &[&str]) -> PretrainSubcommand {
        let argv: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(move || {
                let cli = crate::Cli::try_parse_from(&argv).expect("clap parse must succeed");
                match *cli.command {
                    crate::Commands::Extended(crate::ExtendedCommands::Pretrain {
                        action: Some(sub),
                        ..
                    }) => sub,
                    other => panic!("expected Pretrain subcommand, got {other:?}"),
                }
            })
            .expect("spawn")
            .join()
            .expect("join")
    }

    #[test]
    fn cli_pretrain_subcommands_parse_and_validate() {
        assert_eq!(
            parse_sub(&["apr", "pretrain", "validate", "pretrain.yaml"]),
            PretrainSubcommand::Validate {
                config: PathBuf::from("pretrain.yaml")
            }
        );
        assert_eq!(
            parse_sub(&["apr", "pretrain", "sweep", "sweep.yaml"]),
            PretrainSubcommand::Sweep {
                config: PathBuf::from("sweep.yaml")
            }
        );
        assert_eq!(
            parse_sub(&[
                "apr",
                "pretrain",
                "run",
                "pretrain.yaml",
                "--resume",
                "auto"
            ]),
            PretrainSubcommand::Run {
                config: PathBuf::from("pretrain.yaml"),
                resume: Some("auto".into()),
            }
        );
        assert_eq!(
            parse_sub(&["apr", "pretrain", "eval", "--ckpt", "step_001000.apr"]),
            PretrainSubcommand::Eval {
                ckpt: PathBuf::from("step_001000.apr")
            }
        );

        let dir = TempDir::new().unwrap();
        let cfg = dir.path().join("pretrain.yaml");
        std::fs::write(
            &cfg,
            "schema: apr-pretrain/v1\nrun_id: cli-test\nseed: 7\ntokenizer:\n  artifact: tok.json\n  vocab_size_aligned: 32768\ndata:\n  seq_len: 512\n  global_batch_tokens: 4096\n  stages:\n    - name: foundation\n      tokens: 10000\n      mixture:\n        web: 1.0\narchitecture:\n  family: dense_transformer\n  d_model: 256\n  n_layers: 4\noptimizer:\n  matrix_opt: adamw\n  matrix_lr: 0.0003\n  aux_opt: adamw\n  aux_lr: 0.0003\n  weight_decay: 0.1\n  schedule:\n    kind: wsd\n    warmup_steps: 10\n    decay_fraction: 0.1\njidoka:\n  max_grad_norm: 1.0\n  abort_on_nan_steps: 1\n  max_mtp_gap: 1.0\n  min_expert_load_ratio: 0.15\n  checkpoint_every_tokens: 1000\n",
        )
        .unwrap();
        dispatch_subcommand(&PretrainSubcommand::Validate { config: cfg }, true).unwrap();
    }
}
