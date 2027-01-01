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

    // Explicit OOM override (full lora on 7B with 8 GiB VRAM) fails closed.
    let oom = resolve_preset_plan(
        "qwen2.5-coder-7b",
        &PresetOverrides {
            method: Some("lora".to_string()),
            vram_gb: Some(8.0),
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

    let bad_yaml = yaml.replace("qwen2.5-coder-7b", "bogus-preset");
    let err = TrainRecipe::parse(&bad_yaml, Path::new("."), "bad.yaml")
        .expect_err("unknown preset in recipe must fail");
    assert!(err.to_string().contains("field `preset`"));
}
