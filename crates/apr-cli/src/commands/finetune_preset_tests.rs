//! Falsification tests for verified dense presets & presence-aware deterministic VRAM solver.

use super::*;
use crate::commands::train_recipe::TrainRecipe;
use std::path::Path;

#[test]
fn preset_lookup_accepts_verified_dense_models_and_rejects_unknown() {
    for name in ["qwen3-1.5b", "qwen2.5-coder-7b", "qwen3-7b", "llama3.1-8b"] {
        let spec = lookup_preset(name).expect("verified preset must exist");
        assert_eq!(spec.arch_family, PresetArchFamily::DenseCausalLm);
        assert!(spec.min_vram_gb <= spec.default_vram_gb);
    }
    let err = lookup_preset("nonexistent-moe-999b").expect_err("unknown preset must fail");
    let msg = err.to_string();
    assert!(msg.contains("unknown preset"));
    assert!(msg.contains("qwen2.5-coder-7b"));
}

#[test]
fn preset_solver_is_deterministic_tracks_provenance_and_rejects_oom_overrides() {
    let base = resolve_preset_plan("qwen2.5-coder-7b", &PresetOverrides::default())
        .expect("default 7b preset fits in 24G");
    let base2 = resolve_preset_plan("qwen2.5-coder-7b", &PresetOverrides::default())
        .expect("second call must be identical");
    assert_eq!(base, base2);
    assert_eq!(base.method, "qlora");
    assert!(base.quantize_nf4);
    assert_eq!(base.provenance.rank, FieldSource::Preset);
    assert_eq!(base.provenance.lora_alpha, FieldSource::Preset);

    // Explicit rank override derives solver alpha when alpha is omitted.
    let custom = resolve_preset_plan(
        "qwen2.5-coder-7b",
        &PresetOverrides {
            rank: Some(16),
            ..Default::default()
        },
    )
    .expect("rank override passes");
    assert_eq!(custom.rank, 16);
    assert_eq!(custom.lora_alpha, 32.0);
    assert_eq!(custom.provenance.rank, FieldSource::Explicit);
    assert_eq!(custom.provenance.lora_alpha, FieldSource::Solver);

    // Explicit OOM override (full lora on 7B with 16 GiB VRAM >= 12 GiB min_vram_gb) fails closed.
    let oom = resolve_preset_plan(
        "qwen2.5-coder-7b",
        &PresetOverrides {
            method: Some("lora".to_string()),
            vram_gb: Some(16.0),
            ..Default::default()
        },
    )
    .expect_err("OOM combination must fail closed");
    assert!(oom.to_string().contains("exceeding budget"));

    // Non-finite VRAM and unsupported backend fail closed.
    assert!(resolve_preset_plan(
        "qwen3-1.5b",
        &PresetOverrides {
            vram_gb: Some(f64::NAN),
            ..Default::default()
        }
    )
    .is_err());
    assert!(resolve_preset_plan(
        "qwen3-1.5b",
        &PresetOverrides {
            gpu_backend: Some("rocm".to_string()),
            ..Default::default()
        }
    )
    .is_err());
}

#[test]
fn recipe_yaml_preset_fills_defaults_and_allows_explicit_overrides() {
    let yaml = r#"
recipe: apr-recipe-v1
name: preset-smoke
preset: qwen2.5-coder-7b
base: model.apr
data:
  train: train.jsonl
eval:
  heldout: heldout.jsonl
seed: 7
training:
  rank: 16
"#;
    let parsed = TrainRecipe::parse(yaml, Path::new("."), "preset-smoke.yaml")
        .expect("recipe with valid preset must parse");
    assert_eq!(parsed.model_size.as_deref(), Some("7B"));
    assert_eq!(parsed.method.as_str(), "qlora");
    assert_eq!(parsed.rank, Some(16)); // explicit wins over preset 32
    assert_eq!(parsed.max_seq_len, Some(2048)); // inherited from preset
    assert_eq!(parsed.epochs, Some(3)); // inherited from preset
    assert_eq!(parsed.lora.alpha, Some(32.0)); // solver rank * 2.0 when rank overridden

    let bad_yaml = yaml.replace("qwen2.5-coder-7b", "bogus-preset");
    let err = TrainRecipe::parse(&bad_yaml, Path::new("."), "bad.yaml")
        .expect_err("unknown preset in recipe must fail");
    assert!(err.to_string().contains("field `preset`"));
}

#[test]
fn preset_solver_enforces_min_vram_gb_below_estimate_threshold() {
    // qwen2.5-coder-7b qlora estimates ~9.06 GiB, which fits in 10.0 GiB,
    // but min_vram_gb is 12.0 GiB and must fail closed.
    let err = resolve_preset_plan(
        "qwen2.5-coder-7b",
        &PresetOverrides {
            vram_gb: Some(10.0),
            ..Default::default()
        },
    )
    .expect_err("vram below min_vram_gb must fail closed");
    let msg = err.to_string();
    assert!(msg.contains("min_vram_gb"), "{msg}");
    assert!(msg.contains("12.0"), "{msg}");
    assert!(msg.contains("10.0"), "{msg}");
}

#[test]
fn recipe_yaml_preset_populates_default_alpha_and_rejects_contradictory_method() {
    let default_yaml = r#"
recipe: apr-recipe-v1
name: preset-default-alpha
preset: qwen2.5-coder-7b
base: model.apr
data:
  train: train.jsonl
eval:
  heldout: heldout.jsonl
seed: 7
"#;
    let parsed = TrainRecipe::parse(default_yaml, Path::new("."), "preset-default-alpha.yaml")
        .expect("recipe with preset default rank/alpha must parse");
    assert_eq!(parsed.rank, Some(32));
    assert_eq!(parsed.lora.alpha, Some(64.0));

    let bad_method_yaml = r#"
recipe: apr-recipe-v1
name: preset-bad-method
preset: qwen2.5-coder-7b
method: full
base: model.apr
data:
  train: train.jsonl
eval:
  heldout: heldout.jsonl
seed: 7
"#;
    let err = TrainRecipe::parse(bad_method_yaml, Path::new("."), "preset-bad-method.yaml")
        .expect_err("preset with contradictory method: full must fail closed");
    let msg = err.to_string();
    assert!(msg.contains("field `preset`"), "{msg}");
    assert!(msg.contains("lora or qlora"), "{msg}");
}

#[test]
fn cli_dispatch_preset_honors_explicit_vram_16_and_epochs_3() {
    use crate::{Cli, Commands, ModelOpsCommands};
    use clap::Parser;

    let parse = |args: Vec<&'static str>| {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(move || Cli::try_parse_from(args))
            .expect("spawn thread")
            .join()
            .expect("join thread")
            .expect("CLI must parse")
    };

    // 1. Explicit `--vram 16` with `--method lora` on 7B (estimates 19.2 GiB > 16.0 GiB)
    // must NOT be dropped as a default sentinel; it must fail closed with OOM.
    let oom_cli = parse(vec![
        "apr",
        "finetune",
        "--preset",
        "qwen2.5-coder-7b",
        "--method",
        "lora",
        "--vram",
        "16",
        "--plan",
    ]);
    match &*oom_cli.command {
        Commands::ModelOps(ModelOpsCommands::Finetune { vram, .. }) => {
            assert_eq!(*vram, Some(16.0));
        }
        other => panic!("unexpected command: {other:?}"),
    }
    let err = crate::execute_command(&oom_cli)
        .expect_err("full lora 7B with explicit --vram 16 must fail closed with OOM");
    let msg = err.to_string();
    assert!(msg.contains("exceeding budget"), "{msg}");
    assert!(msg.contains("16.0 GiB"), "{msg}");

    // 2. Explicit `--vram 16` with default qlora on 7B honors 16.0 GiB and succeeds.
    let ok_vram_cli = parse(vec![
        "apr",
        "finetune",
        "--preset",
        "qwen2.5-coder-7b",
        "--vram",
        "16",
        "--plan",
    ]);
    match &*ok_vram_cli.command {
        Commands::ModelOps(ModelOpsCommands::Finetune { vram, .. }) => {
            assert_eq!(*vram, Some(16.0));
        }
        other => panic!("unexpected command: {other:?}"),
    }
    crate::execute_command(&ok_vram_cli)
        .expect("qwen2.5-coder-7b default qlora with --vram 16 must succeed");

    // 3. Explicit `--epochs 3` is presence-aware (`Some(3)`) rather than dropped.
    let epochs_cli = parse(vec![
        "apr",
        "finetune",
        "--preset",
        "qwen2.5-coder-7b",
        "--epochs",
        "3",
        "--plan",
    ]);
    match &*epochs_cli.command {
        Commands::ModelOps(ModelOpsCommands::Finetune { epochs, vram, .. }) => {
            assert_eq!(*epochs, Some(3));
            assert_eq!(*vram, None);
        }
        other => panic!("unexpected command: {other:?}"),
    }
    crate::execute_command(&epochs_cli)
        .expect("qwen2.5-coder-7b with explicit --epochs 3 must succeed");
}
