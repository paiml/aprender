use clap::Parser;
use tempfile::TempDir;

use super::*;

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
        parse_sub(&["apr", "pretrain", "eval", "--ckpt", "step_000010"]),
        PretrainSubcommand::Eval {
            ckpt: PathBuf::from("step_000010")
        }
    );

    let dir = TempDir::new().unwrap();
    let cfg = dir.path().join("pretrain.yaml");
    std::fs::write(
        &cfg,
        "schema: apr-pretrain/v1\nrun_id: cli-test\nseed: 7\ntokenizer:\n  artifact: tok.json\n  vocab_size_aligned: 32768\ndata:\n  seq_len: 512\n  global_batch_tokens: 4096\n  stages:\n    - name: foundation\n      tokens: 10000\n      mixture:\n        web: 1.0\narchitecture:\n  family: dense_transformer\n  d_model: 256\n  n_layers: 4\noptimizer:\n  matrix_opt: adamw\n  matrix_lr: 0.0003\n  aux_opt: adamw\n  aux_lr: 0.0003\n  weight_decay: 0.1\n  schedule:\n    kind: wsd\n    warmup_steps: 10\n    decay_fraction: 0.1\njidoka:\n  max_grad_norm: 1.0\n  abort_on_nan_steps: 1\n  max_mtp_gap: 1.0\n  min_expert_load_ratio: 0.15\n  checkpoint_every_tokens: 1000\n",
    )
    .unwrap();
    dispatch_subcommand(
        &PretrainSubcommand::Validate {
            config: cfg.clone(),
        },
        true,
    )
    .unwrap();
    assert!(dispatch_subcommand(
        &PretrainSubcommand::Sweep {
            config: cfg.clone()
        },
        false
    )
    .is_err());
    assert!(dispatch_subcommand(
        &PretrainSubcommand::Run {
            config: cfg,
            resume: None
        },
        false
    )
    .is_err());
    assert!(dispatch_subcommand(
        &PretrainSubcommand::Eval {
            ckpt: dir.path().to_path_buf()
        },
        false
    )
    .is_err());
}
