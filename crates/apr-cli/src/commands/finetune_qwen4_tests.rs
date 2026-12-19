use super::*;
use crate::{Cli, Commands, ModelOpsCommands};
use clap::Parser;

#[test]
fn build_qwen4_qlora_config_defaults_and_rejects_invalid() {
    let cfg = build_qwen4_qlora_config(None, None, None, None, 50).expect("default cfg");
    assert_eq!(cfg.lora_rank(), 16);
    assert!((cfg.lora_alpha() - 32.0).abs() < 1e-6);
    assert!((cfg.lr() - 2e-4).abs() < 1e-9);
    assert_eq!(cfg.batch_tokens(), 64);
    assert_eq!(cfg.steps(), 50);

    assert!(build_qwen4_qlora_config(Some(0), None, None, None, 50).is_err());
    assert!(build_qwen4_qlora_config(None, None, Some(-1e-4), None, 50).is_err());
    assert!(build_qwen4_qlora_config(None, None, None, None, 0).is_err());
    assert!(build_qwen4_qlora_config(None, None, None, Some(70_000), 10).is_err());
    // 2^32 + 64 wraps to 64 under `as u32` (kills u32::try_from -> as u32).
    assert!(build_qwen4_qlora_config(None, None, None, Some(4_294_967_360), 10).is_err());
}

#[test]
fn format_qwen4_qlora_plan_emits_exact_vram_fields() {
    let cfg = build_qwen4_qlora_config(Some(16), Some(32.0), Some(2e-4), Some(64), 50).expect("c");
    let json_str = format_qwen4_qlora_plan(&cfg, true);
    let v: serde_json::Value = serde_json::from_str(&json_str).expect("valid json");
    assert_eq!(v["mode"], "qwen4_qlora_synthetic_plan");
    assert_eq!(v["synthetic_microbenchmark"], true);
    assert_eq!(v["lora_rank"], 16);
    assert_eq!(v["steps"], 50);
    assert_eq!(v["frozen_base_bytes"], 64 * 32 + 64 * 4);
    assert_eq!(v["adapter_bytes"], (16 * 64 + 64 * 16) * 4);
    assert!(v["peak_vram_bytes"].as_u64().unwrap_or(0) > 0);

    let text = format_qwen4_qlora_plan(&cfg, false);
    assert!(
        text.contains("Qwen4 QLoRA synthetic microbenchmark plan: r=16"),
        "{text}"
    );
    assert!(text.contains("steps=50"), "{text}");
}

#[test]
fn format_qwen4_qlora_telemetry_serializes_contract_fields() {
    let t = Qwen4QloraTelemetry {
        backend: "cuda",
        steps_completed: 50,
        elapsed_s: 0.25,
        steps_per_sec: 200.0,
        non_pad_tok_per_sec: 12_800.0,
        loss_initial: 0.9,
        loss_final: 0.1,
        loss_curve: vec![0.9, 0.1],
        peak_vram_bytes: 65_536,
        adapter_bytes: 8_192,
        frozen_base_bit_exact: true,
    };
    let json = format_qwen4_qlora_telemetry(&t, true);
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid telemetry json");
    assert_eq!(parsed["mode"], "qwen4_qlora_synthetic_bench");
    assert_eq!(parsed["backend"], "cuda");
    assert_eq!(parsed["steps_completed"], 50);
    assert!((parsed["steps_per_sec"].as_f64().unwrap() - 200.0).abs() < 1e-6);
    assert!((parsed["non_pad_tok_per_sec"].as_f64().unwrap() - 12_800.0).abs() < 1e-6);
    assert!((parsed["loss_initial"].as_f64().unwrap() - 0.9).abs() < 1e-6);
    assert!((parsed["loss_final"].as_f64().unwrap() - 0.1).abs() < 1e-6);
    assert_eq!(parsed["peak_vram_bytes"], 65_536);
    assert_eq!(parsed["frozen_base_bit_exact"], true);
    let text = format_qwen4_qlora_telemetry(&t, false);
    assert!(
        text.contains("Qwen4 QLoRA synthetic microbenchmark [cuda]: 50 steps"),
        "{text}"
    );
    assert!(text.contains("frozen_base_bit_exact=true"), "{text}");
}

#[test]
fn cli_parses_finetune_qlora_steps_and_dispatches_plan_and_refusal() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let cli = Cli::try_parse_from([
                "apr", "finetune", "--qlora", "--steps", "50", "--plan", "--json",
            ])
            .expect("parse --qlora --steps 50 --plan --json");
            match &*cli.command {
                Commands::ModelOps(ModelOpsCommands::Finetune {
                    qlora, steps, plan, ..
                }) => {
                    assert!(*qlora);
                    assert_eq!(*steps, Some(50));
                    assert!(*plan);
                }
                other => panic!("unexpected command: {other:?}"),
            }
            // End-to-end dispatch of --qlora --steps 50 --plan --json succeeds on CPU-only builds!
            crate::execute_command(&cli).expect("--qlora --steps 50 --plan --json must succeed");

            // --qlora without --steps defaults to 50 steps (kills unwrap_or(50) -> unwrap_or(1)).
            let default_steps_cli =
                Cli::try_parse_from(["apr", "finetune", "--qlora", "--plan", "--json"])
                    .expect("parse --qlora --plan --json");
            let mut plan_out = Vec::new();
            crate::dispatch_finetune_early_to(&default_steps_cli, &mut plan_out)
                .expect("must take early qlora path")
                .expect("--qlora --plan --json must succeed");
            let plan_v: serde_json::Value =
                serde_json::from_slice(&plan_out).expect("valid plan json");
            assert_eq!(plan_v["steps"], 50, "default --qlora steps must be 50");

            // --method qlora --steps 5 disjunct also routes to synthetic microbenchmark cleanly!
            let by_method = Cli::try_parse_from([
                "apr", "finetune", "--method", "qlora", "--steps", "5", "--plan", "--json",
            ])
            .expect("parse --method qlora --steps 5");
            crate::execute_command(&by_method)
                .expect("--method qlora --steps 5 --plan --json must succeed");

            // --method qlora WITHOUT --steps (and without --qlora) must stay on normal finetune::run
            // (kills mutating `&&` -> `||` in `steps.is_some() && method == qlora`, which would refuse --model-size).
            let normal_qlora_plan = Cli::try_parse_from([
                "apr",
                "finetune",
                "--method",
                "qlora",
                "--model-size",
                "7B",
                "--plan",
            ])
            .expect("parse --method qlora --model-size 7B --plan");
            crate::execute_command(&normal_qlora_plan).expect(
                "--method qlora without --steps must NOT route to synthetic microbenchmark",
            );

            // Passing ANY unsupported flag with --qlora fails closed (never silently ignored).
            assert!(validate_qwen4_qlora_flags(&[(false, "--data")]).is_ok());
            for (args, needle) in [
                (
                    vec!["apr", "finetune", "model.gguf", "--qlora", "--plan"],
                    "<model>",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--data", "d.jsonl", "--plan"],
                    "--data",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--output", "out", "--plan"],
                    "--output",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--recipe", "r.yaml", "--plan"],
                    "--recipe",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--gpus", "0", "--plan"],
                    "--gpus",
                ),
                (
                    vec![
                        "apr",
                        "finetune",
                        "--qlora",
                        "--gpu-backend",
                        "wgpu",
                        "--plan",
                    ],
                    "--gpu-backend",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--profile", "--plan"],
                    "--profile",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--vram", "24", "--plan"],
                    "--vram",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--wait-gpu", "10", "--plan"],
                    "--wait-gpu",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--experimental-mps", "--plan"],
                    "--experimental-mps",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--gpu-share", "80", "--plan"],
                    "--gpu-share",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--model-size", "7B", "--plan"],
                    "--model-size",
                ),
                (
                    vec![
                        "apr",
                        "finetune",
                        "--qlora",
                        "--checkpoint-format",
                        "apr",
                        "--plan",
                    ],
                    "--checkpoint-format",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--quantize-nf4", "--plan"],
                    "--quantize-nf4",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--epochs", "5", "--plan"],
                    "--epochs",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--role", "worker", "--plan"],
                    "--role",
                ),
                (
                    vec![
                        "apr",
                        "finetune",
                        "--qlora",
                        "--bind",
                        "0.0.0.0:9000",
                        "--plan",
                    ],
                    "--bind",
                ),
                (
                    vec![
                        "apr",
                        "finetune",
                        "--qlora",
                        "--coordinator",
                        "h:9000",
                        "--plan",
                    ],
                    "--coordinator",
                ),
                (
                    vec![
                        "apr",
                        "finetune",
                        "--qlora",
                        "--expect-workers",
                        "2",
                        "--plan",
                    ],
                    "--expect-workers",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--adapter", "a.bin", "--plan"],
                    "--adapter",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--merge", "--plan"],
                    "--merge",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--task", "classify", "--plan"],
                    "--task",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--num-classes", "3", "--plan"],
                    "--num-classes",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--oversample", "--plan"],
                    "--oversample",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--adapters", "d:c", "--plan"],
                    "--adapters",
                ),
                (
                    vec![
                        "apr",
                        "finetune",
                        "--qlora",
                        "--adapters-config",
                        "a.toml",
                        "--plan",
                    ],
                    "--adapters-config",
                ),
                (
                    vec![
                        "apr",
                        "finetune",
                        "--qlora",
                        "--lora-dropout",
                        "0.1",
                        "--plan",
                    ],
                    "--lora-dropout",
                ),
                (
                    vec![
                        "apr",
                        "finetune",
                        "--qlora",
                        "--target-modules",
                        "q_proj",
                        "--plan",
                    ],
                    "--target-modules",
                ),
                (
                    vec!["apr", "finetune", "--qlora", "--method", "lora", "--plan"],
                    "--method",
                ),
                // --steps without --qlora under --method auto must fail closed (never silently dropped).
                (
                    vec!["apr", "finetune", "--steps", "5", "--plan"],
                    "--steps requires --qlora",
                ),
            ] {
                let bad = Cli::try_parse_from(args).expect("parse bad qlora");
                let err = crate::execute_command(&bad).expect_err("must fail closed");
                assert!(
                    format!("{err}").contains(needle),
                    "expected {needle}, got: {err}"
                );
            }

            // Without --plan on non-CUDA builds, dispatch fails closed with --features cuda error.
            #[cfg(not(feature = "cuda"))]
            {
                let run_cli =
                    Cli::try_parse_from(["apr", "finetune", "--qlora", "--steps", "5", "--json"])
                        .expect("parse run");
                let err = crate::execute_command(&run_cli).expect_err("must refuse without cuda");
                assert!(format!("{err}").contains("--features cuda"), "{err}");
            }
        })
        .expect("spawn")
        .join()
        .expect("join");
}
