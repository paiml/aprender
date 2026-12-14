//! Failing-first TDD tests for `#8638` G2:
//! Qwen4 (`qwen4_exp`) `AttentionPlusSharedExpert` adapter preset, exact parameter/byte
//! sizing vs full all-linear, router/routed-expert freezing, and fail-closed target refusal.

use entrenar::config::{
    train_from_yaml, validate_config, DataConfig, LoRASpec, ModelRef, OptimSpec, TrainSpec,
    TrainingParams, ValidationError,
};
use entrenar::finetune::{InstructConfig, InstructPipeline};
use entrenar::lora::{
    qwen4_adapter_size, qwen4_adapter_size_for_config, qwen4_compare_adapter_sizes,
    qwen4_routed_experts_adapter_params, resolve_qwen4_targets, LoRAConfig, Qwen4ModelSpec,
    Qwen4TargetError, Qwen4TargetPreset, Qwen4TargetRefusalKind,
};
use entrenar::train::{TransformerTrainConfig, TransformerTrainer};
use entrenar::transformer::{qwen4_fixture_config, qwen4_fixture_spec, Transformer};
use std::collections::HashMap;
use std::path::Path;

fn rejected_of(err: &Qwen4TargetError) -> &[(String, Qwen4TargetRefusalKind)] {
    if let Qwen4TargetError::RejectedTargets { rejected } = err {
        rejected
    } else {
        &[]
    }
}

const QWEN4_35B_A3B_CONFIG_JSON: &str = r#"{
  "architectures": ["Qwen4ExpForConditionalGeneration"],
  "model_type": "qwen4_exp",
  "text_config": {
    "model_type": "qwen4_exp_text",
    "num_hidden_layers": 40,
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "full_attention_interval": 4,
    "output_gate_type": "sigmoid",
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "num_experts": 256,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512
  }
}"#;

#[test]
fn qwen4_preset_exact_size_on_fixture_and_35b_vs_all_linear() {
    let preset = Qwen4TargetPreset::from_name("AttentionPlusSharedExpert")
        .expect("preset name must resolve");
    assert_eq!(preset, Qwen4TargetPreset::AttentionPlusSharedExpert);
    assert_eq!(Qwen4TargetPreset::from_name("qwen4-attn-shared").expect("canonical name"), preset);

    // 1. Compact Jetson qwen4_fixture (4L, H=64, 2H/1KV, d=32, 8 experts) at rank=8.
    let fix_cfg = qwen4_fixture_config();
    let fix_spec = qwen4_fixture_spec();
    assert_eq!(fix_spec.num_hidden_layers, fix_cfg.num_hidden_layers);
    assert_eq!(fix_spec.hidden_size, fix_cfg.hidden_size);
    let fix_cmp = qwen4_compare_adapter_sizes(&fix_spec, 8).expect("fixture size");
    assert_eq!(fix_cmp.preset.attention_params, 18_112);
    assert_eq!(fix_cmp.preset.shared_expert_params, 12_288);
    assert_eq!(fix_cmp.preset.trainable_params, 30_400);
    assert_eq!(fix_cmp.preset.bytes, 60_800);
    assert_eq!(fix_cmp.preset.trainable_params * 4, 121_600);
    assert_eq!(fix_cmp.preset.router_params_touched, 0);
    assert_eq!(fix_cmp.preset.routed_expert_params_touched, 0);
    assert_eq!(fix_cmp.routed_expert_params, 98_304);
    assert_eq!(fix_cmp.router_params, 2_304);
    assert_eq!(fix_cmp.all_linear_params, 131_008);
    assert_eq!(fix_cmp.all_linear_bytes_bf16, 262_016);
    assert_eq!(fix_cmp.all_linear_bytes_f32, 524_032);
    assert!(fix_cmp.all_linear_params as f64 / fix_cmp.preset.trainable_params as f64 > 4.0);

    // 2. Real Qwen4-35B-A3B config dims parsed from config.json at rank=16.
    let a3b_from_json = Qwen4ModelSpec::from_hf_config_json(QWEN4_35B_A3B_CONFIG_JSON)
        .expect("35B-A3B config json must parse");
    assert_eq!(a3b_from_json, Qwen4ModelSpec::a3b_35b());
    let a3b_cmp = qwen4_compare_adapter_sizes(&a3b_from_json, 16).expect("35B size");
    assert_eq!(a3b_cmp.preset.attention_params, 16_250_880);
    assert_eq!(a3b_cmp.preset.shared_expert_params, 4_915_200);
    assert_eq!(a3b_cmp.preset.trainable_params, 21_166_080);
    assert_eq!(a3b_cmp.preset.bytes, 42_332_160);
    assert_eq!(a3b_cmp.preset.trainable_params * 4, 84_664_320);
    assert_eq!(a3b_cmp.preset.router_params_touched, 0);
    assert_eq!(a3b_cmp.preset.routed_expert_params_touched, 0);
    assert_eq!(
        a3b_cmp.routed_expert_params,
        qwen4_routed_experts_adapter_params(&a3b_from_json, 16)
    );
    assert_eq!(a3b_cmp.routed_expert_params, 1_258_291_200);
    assert_eq!(a3b_cmp.router_params, 1_474_560);
    assert_eq!(a3b_cmp.all_linear_params, 1_280_931_840);
    assert_eq!(a3b_cmp.all_linear_bytes_bf16, 2_561_863_680);
    assert_eq!(a3b_cmp.all_linear_bytes_f32, 5_123_727_360);
    assert!(a3b_cmp.all_linear_params as f64 / a3b_cmp.preset.trainable_params as f64 > 60.0);

    // Cross-check qwen4_adapter_size agrees with preset measure_adapter_size.
    let direct_bf16 = qwen4_adapter_size(&a3b_from_json, 16, 2).expect("direct bf16");
    let direct_f32 = qwen4_adapter_size(&a3b_from_json, 16, 4).expect("direct f32");
    assert_eq!(direct_bf16.bytes, a3b_cmp.preset.bytes);
    assert_eq!(direct_f32.bytes, a3b_cmp.preset.trainable_params * 4);

    // 3. Checked-in 180B preview config.json fixture matches flash_next_preview().
    let preview_cfg_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../aprender-serve/tests/fixtures/qwen4_exp/config.json");
    let preview_json =
        std::fs::read_to_string(&preview_cfg_path).expect("read preview config.json");
    let preview_spec =
        Qwen4ModelSpec::from_hf_config_json(&preview_json).expect("preview config.json must parse");
    assert_eq!(preview_spec, Qwen4ModelSpec::flash_next_preview());
    let preview_size = qwen4_adapter_size(&preview_spec, 16, 2).expect("preview size");
    assert_eq!(preview_size.trainable_params, 33_478_656);
    assert_eq!(preview_size.bytes, 66_957_312);
    assert_eq!(preview_size.trainable_params * 4, 133_914_624);
}

#[test]
fn qwen4_refuses_unsupported_and_routed_expert_and_router_targets_by_name() {
    let cases = [
        ("gate_up_proj", Qwen4TargetRefusalKind::RoutedExpertFrozen),
        ("routed_expert", Qwen4TargetRefusalKind::RoutedExpertFrozen),
        ("mlp.experts", Qwen4TargetRefusalKind::RoutedExpertFrozen),
        ("router", Qwen4TargetRefusalKind::RouterFrozen),
        ("unknown_mod", Qwen4TargetRefusalKind::UnsupportedModule),
        ("mlp.gate", Qwen4TargetRefusalKind::RouterFrozen),
        ("blk.0.ffn_gate_inp.weight", Qwen4TargetRefusalKind::RouterFrozen),
        (
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            Qwen4TargetRefusalKind::RoutedExpertFrozen,
        ),
        (
            "model.language_model.layers.0.mlp.experts.0.gate_proj",
            Qwen4TargetRefusalKind::RoutedExpertFrozen,
        ),
        ("all_linear", Qwen4TargetRefusalKind::UnsupportedModule),
        ("ple", Qwen4TargetRefusalKind::FrozenModule),
        ("mtp", Qwen4TargetRefusalKind::FrozenModule),
        ("shared_expert_gate", Qwen4TargetRefusalKind::FrozenModule),
    ];

    for (target, expected_kind) in cases {
        let err = resolve_qwen4_targets(&["q_proj", target]).expect_err("target must be refused");
        let msg = err.to_string();
        assert!(msg.contains(target), "error must name '{target}': {msg}");
        assert!(
            rejected_of(&err).iter().any(|(t, k)| t == target && *k == expected_kind),
            "expected kind {expected_kind:?} for '{target}', got {err:?}"
        );

        let resolved: Vec<String> = resolve_qwen4_targets(&["q_proj"]).expect("q_proj");
        assert_eq!(resolved, vec!["q_proj"]);
    }

    assert_eq!(
        resolve_qwen4_targets(&[]).expect_err("empty must fail"),
        Qwen4TargetError::EmptyTargets
    );
    assert_eq!(
        resolve_qwen4_targets(&["   "]).expect_err("blank must fail"),
        Qwen4TargetError::EmptyTargets
    );
    assert_eq!(
        Qwen4TargetPreset::from_name("bogus_preset").expect_err("unknown preset"),
        Qwen4TargetError::UnknownPreset { name: "bogus_preset".to_string() }
    );

    let all_lin = LoRAConfig::new(16, 32.0).all_linear_layers();
    let all_lin_err =
        all_lin.validate_qwen4_targets().expect_err("all_linear must be refused for Qwen4");
    assert!(all_lin_err.to_string().contains("all_linear"));
}

const TARGET_SUFFIXES: [&str; 12] = [
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.in_proj_a.weight",
    ".linear_attn.in_proj_b.weight",
    ".linear_attn.out_proj.weight",
    ".mlp.shared_expert.gate_proj.weight",
    ".mlp.shared_expert.up_proj.weight",
    ".mlp.shared_expert.down_proj.weight",
];

fn is_expected_qwen4_lora_target(name: &str) -> bool {
    name.starts_with("model.language_model.layers.")
        && TARGET_SUFFIXES.iter().any(|suffix| name.ends_with(suffix))
}

#[test]
fn qwen4_preset_keeps_router_and_routed_experts_frozen_across_checkpoint_index() {
    let cfg = Qwen4TargetPreset::AttentionPlusSharedExpert.to_lora_config(16, 32.0);
    assert!(cfg.validate_qwen4_targets().is_ok());
    assert!(!cfg.is_all_linear());

    let index_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../aprender-serve/tests/fixtures/qwen4_exp/model.safetensors.index.json");
    let raw = std::fs::read_to_string(&index_path).expect("read model.safetensors.index.json");
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("parse index json");
    let weight_map = parsed["weight_map"].as_object().expect("weight_map object");
    assert!(!weight_map.is_empty());

    let mut targeted = 0usize;
    let mut frozen_router_or_expert = 0usize;
    for name in weight_map.keys() {
        let should_target = is_expected_qwen4_lora_target(name);
        let applied = cfg.should_apply(name, None);
        assert_eq!(applied, should_target, "mismatch for tensor '{name}'");
        assert!(!(name.starts_with("mtp.") && applied), "MTP '{name}' must remain frozen");
        targeted += usize::from(should_target);
        if name.contains(".mlp.gate.") || name.contains(".mlp.experts.") {
            assert!(!applied, "router/routed expert tensor '{name}' must remain frozen");
            frozen_router_or_expert += 1;
        }
    }
    assert!(targeted > 0, "must match attention and shared_expert tensors");
    assert!(
        frozen_router_or_expert > 0,
        "must verify router and routed expert tensors stay frozen"
    );

    // Layer-scoped preset still keeps router/routed experts frozen and respects layer indices.
    let layer3 = cfg.target_layers(&[3]);
    assert!(layer3.should_apply("model.language_model.layers.3.self_attn.q_proj.weight", None));
    assert!(
        !layer3.should_apply("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", None)
    );
    assert!(!layer3.should_apply("model.language_model.layers.3.mlp.gate.weight", None));
    assert!(!layer3.should_apply("model.language_model.layers.3.mlp.experts.gate_up_proj", None));
}

#[test]
fn qwen4_adapter_size_for_config_tracks_router_and_routed_experts_dynamically() {
    let spec = qwen4_fixture_spec();
    let r = 8;
    let preset_cfg = Qwen4TargetPreset::AttentionPlusSharedExpert.to_lora_config(r, 16.0);
    let preset = qwen4_adapter_size_for_config(&spec, &preset_cfg, 2).expect("preset");
    assert_eq!(preset, qwen4_adapter_size(&spec, r, 2).expect("qwen4_adapter_size"));
    assert_eq!((preset.router_params_touched, preset.routed_expert_params_touched), (0, 0));

    let router_cfg = LoRAConfig::new(r, 16.0).target_modules(&["mlp.gate"]);
    let router = qwen4_adapter_size_for_config(&spec, &router_cfg, 2).expect("router");
    let expected_router = spec.num_hidden_layers * r * (spec.hidden_size + spec.num_experts);
    assert_eq!(router.router_params_touched, expected_router);
    assert_eq!(router.routed_expert_params_touched, 0);
    assert_eq!(router.trainable_params, expected_router);

    let full_routed = qwen4_routed_experts_adapter_params(&spec, r);
    let one_proj = LoRAConfig::new(r, 16.0).target_modules(&["mlp.experts.0.gate_proj"]);
    let sz_one = qwen4_adapter_size_for_config(&spec, &one_proj, 2).expect("one routed proj");
    assert_eq!(sz_one.router_params_touched, 0);
    assert_eq!(sz_one.routed_expert_params_touched, full_routed / 3);

    let gate_up = LoRAConfig::new(r, 16.0).target_modules(&["mlp.experts.gate_up_proj"]);
    let sz_gu = qwen4_adapter_size_for_config(&spec, &gate_up, 2).expect("gate_up_proj");
    assert_eq!(sz_gu.routed_expert_params_touched, (full_routed / 3) * 2);

    let all_routed = LoRAConfig::new(r, 16.0).target_modules(&["routed_experts"]);
    let sz_rx = qwen4_adapter_size_for_config(&spec, &all_routed, 2).expect("routed_experts");
    assert_eq!(sz_rx.routed_expert_params_touched, full_routed);

    let all_lin =
        qwen4_adapter_size_for_config(&spec, &LoRAConfig::new(r, 16.0).all_linear_layers(), 2)
            .expect("all_linear");
    assert_eq!(all_lin.router_params_touched, expected_router);
    assert_eq!(all_lin.routed_expert_params_touched, full_routed);
    assert_eq!(all_lin.trainable_params, preset.trainable_params + expected_router + full_routed);
}

#[test]
fn qwen4_from_hf_config_json_rejects_zero_dimensions() {
    let keys = [
        ("head_dim", "256"),
        ("num_attention_heads", "16"),
        ("num_key_value_heads", "2"),
        ("linear_num_key_heads", "16"),
        ("linear_num_value_heads", "32"),
        ("linear_key_head_dim", "128"),
        ("linear_value_head_dim", "128"),
        ("num_experts", "256"),
        ("moe_intermediate_size", "512"),
        ("shared_expert_intermediate_size", "512"),
        ("hidden_size", "2048"),
        ("num_hidden_layers", "40"),
        ("full_attention_interval", "4"),
    ];
    for (key, val) in keys {
        let needle = format!("\"{key}\": {val}");
        let replacement = format!("\"{key}\": 0");
        assert!(QWEN4_35B_A3B_CONFIG_JSON.contains(&needle), "missing {needle}");
        let mutated = QWEN4_35B_A3B_CONFIG_JSON.replacen(&needle, &replacement, 1);
        let err = Qwen4ModelSpec::from_hf_config_json(&mutated)
            .expect_err("zero dimension must be rejected");
        assert!(matches!(err, Qwen4TargetError::InvalidSizeSpec { .. }), "key={key}: {err:?}");
    }
}

#[test]
fn qwen4_ple_token_matching_and_gate_suffix_classification() {
    for unsupported in ["simple_proj", "example_proj", "sample_proj"] {
        let err = resolve_qwen4_targets(&["q_proj", unsupported]).expect_err("must refuse");
        assert_eq!(
            rejected_of(&err),
            &[(unsupported.to_string(), Qwen4TargetRefusalKind::UnsupportedModule)],
            "{unsupported} must be UnsupportedModule, not FrozenModule"
        );
    }
    for frozen_ple in ["embed_tokens_per_layer", "per_layer_embed", "mlp.ple_proj", "ple.weight"] {
        let err = resolve_qwen4_targets(&["q_proj", frozen_ple]).expect_err("must refuse");
        assert_eq!(
            rejected_of(&err),
            &[(frozen_ple.to_string(), Qwen4TargetRefusalKind::FrozenModule)],
            "{frozen_ple} must be FrozenModule"
        );
    }
    for router in ["gate", "model.layers.0.mlp.gate", "model.layers.0.mlp.gate.weight"] {
        let err = resolve_qwen4_targets(&["q_proj", router]).expect_err("must refuse");
        assert_eq!(
            rejected_of(&err),
            &[(router.to_string(), Qwen4TargetRefusalKind::RouterFrozen)],
            "{router} must be RouterFrozen"
        );
    }
    let exp_err = resolve_qwen4_targets(&["q_proj", "experts"]).expect_err("must refuse");
    assert_eq!(
        rejected_of(&exp_err),
        &[("experts".to_string(), Qwen4TargetRefusalKind::RoutedExpertFrozen)]
    );
}

#[test]
fn qwen4_production_callers_enforce_target_validation() {
    let fix_cfg = qwen4_fixture_config();
    let pipeline = InstructPipeline::new(&fix_cfg, InstructConfig::default());
    assert!(pipeline.is_ok(), "InstructPipeline::new must pass valid default Qwen4 targets");

    let dir = tempfile::tempdir().expect("tempdir");
    let cfg_path = dir.path().join("config.json");
    let data_path = dir.path().join("train.json");
    let out_dir = dir.path().join("out");
    let flat_qwen4_cfg = r#"{
  "architectures": ["Qwen4ExpForConditionalGeneration"],
  "model_type": "qwen4_exp",
  "hidden_size": 64,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "num_hidden_layers": 4,
  "vocab_size": 256,
  "intermediate_size": 128
}"#;
    std::fs::write(&cfg_path, flat_qwen4_cfg).expect("write config.json");
    std::fs::write(&data_path, r#"{"examples": [{"input_ids": [1, 2, 3]}]}"#).expect("write data");

    for (bad_mod, expected_kind) in
        [("router", "RouterFrozen"), ("mlp.experts.gate_up_proj", "RoutedExpertFrozen")]
    {
        let yaml_path = dir.path().join(format!("bad_{bad_mod}.yaml").replace('.', "_"));
        let yaml = format!(
            "model:\n  path: {mp}\n  config: {cp}\n  mode: transformer\ndata:\n  train: {dp}\n  batch_size: 1\noptimizer:\n  name: adamw\n  lr: 0.0001\ntraining:\n  epochs: 1\n  output_dir: {op}\nlora:\n  rank: 8\n  alpha: 16.0\n  target_modules: [{bad_mod}]\n",
            mp = dir.path().display(),
            cp = cfg_path.display(),
            dp = data_path.display(),
            op = out_dir.display(),
        );
        std::fs::write(&yaml_path, yaml).expect("write yaml");
        let err = train_from_yaml(&yaml_path)
            .expect_err("train_from_yaml must reject frozen Qwen4 LoRA target");
        let msg = err.to_string();
        assert!(
            msg.contains(bad_mod) && msg.contains(expected_kind),
            "expected '{bad_mod}' and '{expected_kind}' in error: {msg}"
        );
    }
}

#[test]
fn qwen4_adapter_size_rejects_arithmetic_overflow_without_panic() {
    let huge_hidden = Qwen4ModelSpec { hidden_size: usize::MAX, ..Qwen4ModelSpec::a3b_35b() };
    let err_hidden = qwen4_adapter_size(&huge_hidden, 16, 2)
        .expect_err("usize::MAX hidden_size must return Err instead of panicking");
    assert!(matches!(err_hidden, Qwen4TargetError::InvalidSizeSpec { .. }));

    let huge_k_head = Qwen4ModelSpec {
        linear_num_key_heads: 1,
        linear_key_head_dim: usize::MAX / 2 + 1,
        ..Qwen4ModelSpec::a3b_35b()
    };
    let err_kd = qwen4_adapter_size(&huge_k_head, 16, 2)
        .expect_err("overflowing 2 * kd in qkv must return Err instead of panicking");
    assert!(matches!(err_kd, Qwen4TargetError::InvalidSizeSpec { .. }));

    let overflow_json = QWEN4_35B_A3B_CONFIG_JSON.replacen(
        "\"hidden_size\": 2048",
        "\"hidden_size\": 18446744073709551615",
        1,
    );
    let err_json = Qwen4ModelSpec::from_hf_config_json(&overflow_json)
        .expect_err("from_hf_config_json must reject overflowing hidden_size");
    assert!(matches!(err_json, Qwen4TargetError::InvalidSizeSpec { .. }));
}

#[test]
fn qwen4_adapter_size_for_config_counts_fused_gguf_routed_and_shorthand_targets() {
    let spec = qwen4_fixture_spec();
    let r = 8;
    let full_routed = qwen4_routed_experts_adapter_params(&spec, r);

    // 1. Unindexed HF fused routed-expert down_proj tensor
    let fused_down = LoRAConfig::new(r, 16.0)
        .target_modules(&["model.language_model.layers.0.mlp.experts.down_proj"]);
    let sz_down = qwen4_adapter_size_for_config(&spec, &fused_down, 2).expect("fused down_proj");
    assert_eq!(sz_down.routed_expert_params_touched, full_routed / 3);
    assert_eq!(sz_down.trainable_params, full_routed / 3);

    // 2. GGUF routed-expert tensor names (gate/up/down_exps)
    for gguf_exp in
        ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"]
    {
        let cfg = LoRAConfig::new(r, 16.0).target_modules(&[gguf_exp]);
        let sz = qwen4_adapter_size_for_config(&spec, &cfg, 2).expect("gguf routed expert");
        assert_eq!(sz.routed_expert_params_touched, full_routed / 3, "target={gguf_exp}");
        assert_eq!(sz.trainable_params, full_routed / 3, "target={gguf_exp}");
    }

    // 3. Shorthand preset name in target_modules expands before measuring
    let shorthand_preset = LoRAConfig::new(r, 16.0).target_modules(&["qwen4-attn-shared"]);
    let sz_preset = qwen4_adapter_size_for_config(&spec, &shorthand_preset, 2)
        .expect("qwen4-attn-shared shorthand");
    assert_eq!(sz_preset, qwen4_adapter_size(&spec, r, 2).expect("direct preset"));
    assert_eq!(sz_preset.trainable_params, 30_400);
    assert_eq!((sz_preset.router_params_touched, sz_preset.routed_expert_params_touched), (0, 0));

    // 4. Shorthand "all_linear" in target_modules expands to all_linear mode
    let shorthand_all = LoRAConfig::new(r, 16.0).target_modules(&["all_linear"]);
    let sz_all =
        qwen4_adapter_size_for_config(&spec, &shorthand_all, 2).expect("all_linear shorthand");
    assert_eq!(sz_all.trainable_params, 131_008);
    assert!(sz_all.router_params_touched > 0 && sz_all.routed_expert_params_touched == full_routed);
}

#[test]
fn qwen4_transformer_trainer_refuses_all_linear_and_nonfinite_alpha() {
    let valid_cfg = TransformerTrainConfig::new(qwen4_fixture_config())
        .with_use_cuda(false)
        .with_lora(4, 8.0, vec!["qwen4-attn-shared".into()]);
    let _ok = TransformerTrainer::new(valid_cfg);

    let panic_msg = |res: Result<TransformerTrainer, Box<dyn std::any::Any + Send>>| -> String {
        let err = res.err().expect("expected TransformerTrainer construction to panic");
        err.downcast_ref::<String>()
            .cloned()
            .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default()
    };

    let all_lin_cfg = TransformerTrainConfig::new(qwen4_fixture_config())
        .with_use_cuda(false)
        .with_lora(4, 8.0, vec!["all_linear".into()]);
    let msg_new = panic_msg(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        TransformerTrainer::new(all_lin_cfg)
    })));
    assert!(msg_new.contains("all_linear"), "expected 'all_linear' in panic: {msg_new}");

    let model = Transformer::new(&qwen4_fixture_config());
    let router_cfg = TransformerTrainConfig::new(qwen4_fixture_config())
        .with_use_cuda(false)
        .with_lora(4, 8.0, vec!["router".into()]);
    let msg_with = panic_msg(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        TransformerTrainer::with_model(model, router_cfg)
    })));
    assert!(msg_with.contains("router"), "expected 'router' in panic: {msg_with}");

    for bad_alpha in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -4.0] {
        let bad_cfg = TransformerTrainConfig::new(qwen4_fixture_config())
            .with_use_cuda(false)
            .with_lora(4, bad_alpha, vec!["q_proj".into()]);
        let msg_alpha = panic_msg(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            TransformerTrainer::new(bad_cfg)
        })));
        assert!(
            msg_alpha.contains("alpha"),
            "expected 'alpha' in panic for {bad_alpha}: {msg_alpha}"
        );
    }
}

#[test]
fn train_from_yaml_and_validate_config_reject_nan_and_inf_lora_alpha_and_dropout() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cfg_path = dir.path().join("config.json");
    let data_path = dir.path().join("train.json");
    let out_dir = dir.path().join("out");
    std::fs::write(
        &cfg_path,
        r#"{"architectures":["Qwen4ExpForConditionalGeneration"],"model_type":"qwen4_exp","hidden_size":64,"num_attention_heads":2,"num_key_value_heads":1,"num_hidden_layers":4,"vocab_size":256,"intermediate_size":128}"#,
    )
    .expect("write config.json");
    std::fs::write(&data_path, r#"{"examples": [{"input_ids": [1, 2, 3]}]}"#).expect("write data");

    let base_spec = || TrainSpec {
        model: ModelRef { path: dir.path().to_path_buf(), ..Default::default() },
        data: DataConfig { train: data_path.clone(), batch_size: 8, ..Default::default() },
        optimizer: OptimSpec { name: "adamw".to_string(), lr: 0.001, params: HashMap::new() },
        lora: Some(LoRASpec {
            rank: 8,
            alpha: 16.0,
            target_modules: vec!["q_proj".to_string()],
            dropout: 0.0,
            lora_plus_ratio: 1.0,
            double_quantize: false,
            quantize_base: false,
        }),
        quantize: None,
        merge: None,
        training: TrainingParams::default(),
        publish: None,
    };

    for bad_alpha in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0] {
        let mut spec = base_spec();
        spec.lora.as_mut().expect("lora").alpha = bad_alpha;
        let err = validate_config(&spec).expect_err("invalid alpha must fail");
        assert!(matches!(err, ValidationError::InvalidLoRAAlpha(_)), "got {err:?}");
    }

    for bad_dropout in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.0] {
        let mut spec = base_spec();
        spec.lora.as_mut().expect("lora").dropout = bad_dropout;
        let err = validate_config(&spec).expect_err("invalid dropout must fail");
        assert!(matches!(err, ValidationError::InvalidLoRADropout(_)), "got {err:?}");
    }

    for (idx, (field, yaml_val, expected_word)) in [
        ("alpha", ".nan", "NaN"),
        ("alpha", ".inf", "inf"),
        ("dropout", ".nan", "NaN"),
        ("dropout", ".inf", "inf"),
    ]
    .into_iter()
    .enumerate()
    {
        let (alpha_val, dropout_val) =
            if field == "alpha" { (yaml_val, "0.0") } else { ("16.0", yaml_val) };
        let yaml_path = dir.path().join(format!("nonfinite_{idx}.yaml"));
        let yaml = format!(
            "model:\n  path: {mp}\n  config: {cp}\n  mode: transformer\ndata:\n  train: {dp}\n  batch_size: 1\noptimizer:\n  name: adamw\n  lr: 0.0001\ntraining:\n  epochs: 1\n  output_dir: {op}\nlora:\n  rank: 8\n  alpha: {alpha_val}\n  dropout: {dropout_val}\n  target_modules: [q_proj]\n",
            mp = dir.path().display(),
            cp = cfg_path.display(),
            dp = data_path.display(),
            op = out_dir.display(),
        );
        std::fs::write(&yaml_path, yaml).expect("write yaml");
        let err = train_from_yaml(&yaml_path)
            .expect_err("train_from_yaml must reject non-finite LoRA hyperparameter");
        let msg = err.to_string();
        assert!(
            msg.contains(field) && msg.contains(expected_word),
            "expected '{field}' and '{expected_word}' in error: {msg}"
        );
    }
}

#[test]
fn qwen4_classify_rejected_target_labels_bare_gate_and_layer_experts() {
    for router in ["gate.weight", "mlp.gate.bias"] {
        let err = resolve_qwen4_targets(&["q_proj", router]).expect_err("must refuse router");
        assert_eq!(
            rejected_of(&err),
            &[(router.to_string(), Qwen4TargetRefusalKind::RouterFrozen)],
            "{router} must classify as RouterFrozen"
        );
    }
    for exp in ["blk.0.experts", "layers.0.experts"] {
        let err = resolve_qwen4_targets(&["q_proj", exp]).expect_err("must refuse experts");
        assert_eq!(
            rejected_of(&err),
            &[(exp.to_string(), Qwen4TargetRefusalKind::RoutedExpertFrozen)],
            "{exp} must classify as RoutedExpertFrozen"
        );
    }
}

#[test]
fn qwen4_multi_element_shorthand_and_layers_and_compare_overflow() {
    let multi_q4 =
        LoRAConfig::expand_shorthand(&["q_proj".to_string(), "qwen4-attn-shared".to_string()]);
    assert_eq!(multi_q4.len(), 12);
    assert_eq!(multi_q4[0], "q_proj");

    let multi_std = LoRAConfig::expand_shorthand(&[
        "attention".to_string(),
        "mlp".to_string(),
        "q_proj".to_string(),
    ]);
    assert_eq!(
        multi_std,
        vec!["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    );

    let spec = qwen4_fixture_spec();
    let r = 8;
    let mixed_preset = LoRAConfig::new(r, 16.0).target_modules(&["q_proj", "qwen4-attn-shared"]);
    assert_eq!(mixed_preset.validate_qwen4_targets().expect("valid").len(), 12);
    let sz_mixed = qwen4_adapter_size_for_config(&spec, &mixed_preset, 2).expect("mixed preset");
    assert_eq!(sz_mixed.trainable_params, 30_400);
    assert_eq!((sz_mixed.router_params_touched, sz_mixed.routed_expert_params_touched), (0, 0));

    for all_tok in ["all_linear", " all_linear "] {
        let mixed_all = LoRAConfig::new(r, 16.0).target_modules(&["q_proj", all_tok]);
        let sz_all = qwen4_adapter_size_for_config(&spec, &mixed_all, 2).expect("mixed all_linear");
        assert_eq!(sz_all.trainable_params, 131_008);
        assert_eq!(sz_all.router_params_touched, 2_304);
        assert_eq!(sz_all.routed_expert_params_touched, 98_304);
    }

    // Layer-scoped sizing respects cfg.layers, deduplicates, handles empty, and rejects >= L.
    let layer3 = mixed_preset.clone().target_layers(&[3]);
    let sz_l3 = qwen4_adapter_size_for_config(&spec, &layer3, 2).expect("layer 3");
    assert_eq!((sz_l3.attention_params, sz_l3.shared_expert_params), (4_096, 3_072));
    assert_eq!(sz_l3.trainable_params, 7_168);
    assert_eq!(
        qwen4_adapter_size_for_config(&spec, &mixed_preset.clone().target_layers(&[3, 3]), 2)
            .expect("dedup layers"),
        sz_l3
    );

    let layer0 = mixed_preset.clone().target_layers(&[0]);
    let sz_l0 = qwen4_adapter_size_for_config(&spec, &layer0, 2).expect("layer 0");
    assert_eq!(sz_l0.attention_params, (18_112 - 4_096) / 3);
    assert_eq!(sz_l0.shared_expert_params, 3_072);

    let all_layers = mixed_preset.clone().target_layers(&[0, 1, 2, 3]);
    assert_eq!(qwen4_adapter_size_for_config(&spec, &all_layers, 2).expect("all layers"), sz_mixed);

    let empty_layers = mixed_preset.clone().target_layers(&[]);
    let sz_empty = qwen4_adapter_size_for_config(&spec, &empty_layers, 2).expect("empty layers");
    assert_eq!((sz_empty.trainable_params, sz_empty.bytes), (0, 0));

    let oob_layers = mixed_preset.target_layers(&[4]);
    assert!(matches!(
        qwen4_adapter_size_for_config(&spec, &oob_layers, 2).expect_err("oob layer"),
        Qwen4TargetError::InvalidSizeSpec { .. }
    ));

    // qwen4_compare_adapter_sizes refuses all_linear_params * 4 overflow instead of saturating.
    let overflow_cmp_spec = Qwen4ModelSpec {
        num_hidden_layers: 4,
        hidden_size: 1,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        head_dim: 1,
        full_attention_interval: 4,
        q_gate_mult: 1,
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_key_head_dim: 1,
        linear_value_head_dim: 1,
        num_experts: 1,
        moe_intermediate_size: usize::MAX / 36,
        shared_expert_intermediate_size: 1,
    };
    let err_cmp = qwen4_compare_adapter_sizes(&overflow_cmp_spec, 1)
        .expect_err("checked_mul(4) overflow must fail");
    assert_eq!(err_cmp, Qwen4TargetError::InvalidSizeSpec { reason: "qwen4 overflow".into() });
}

#[test]
fn qwen4_transformer_trainer_canonicalizes_multi_targets_and_refuses_rank0_and_zero_adapters() {
    let lora_param_sum = |t: &TransformerTrainer| -> usize {
        t.lora_layers()
            .expect("lora active")
            .iter()
            .map(|l| l.rank() * (l.d_in() + l.d_out()))
            .sum()
    };

    let multi_cfg = TransformerTrainConfig::new(qwen4_fixture_config())
        .with_use_cuda(false)
        .with_lora(4, 8.0, vec!["q_proj".into(), "qwen4-attn-shared".into()]);
    let t_multi = TransformerTrainer::new(multi_cfg);
    assert!(t_multi.is_lora());
    assert_eq!(t_multi.lora_layers().expect("lora").len(), 16);
    assert_eq!(lora_param_sum(&t_multi), 7_168);

    let alias_cfg = TransformerTrainConfig::new(qwen4_fixture_config())
        .with_use_cuda(false)
        .with_lora(4, 8.0, vec!["attn_q".into(), "attn_v".into()]);
    let t_alias = TransformerTrainer::new(alias_cfg);
    assert_eq!(t_alias.lora_layers().expect("lora").len(), 8);
    assert_eq!(lora_param_sum(&t_alias), 3_584);

    for single_q in ["model.language_model.layers.0.self_attn.q_proj", " q_proj "] {
        let cfg = TransformerTrainConfig::new(qwen4_fixture_config())
            .with_use_cuda(false)
            .with_lora(4, 8.0, vec![single_q.into()]);
        let t = TransformerTrainer::new(cfg);
        assert_eq!(t.lora_layers().expect("lora").len(), 4, "target={single_q}");
        assert_eq!(lora_param_sum(&t), 2_048, "target={single_q}");
    }

    let panic_msg = |res: Result<TransformerTrainer, Box<dyn std::any::Any + Send>>| -> String {
        let err = res.err().expect("expected panic");
        err.downcast_ref::<String>()
            .cloned()
            .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default()
    };

    for bad_rank_target in ["attn_q", "shared_expert.gate_proj"] {
        let cfg = TransformerTrainConfig::new(qwen4_fixture_config())
            .with_use_cuda(false)
            .with_lora(0, 8.0, vec![bad_rank_target.into()]);
        let msg = panic_msg(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            TransformerTrainer::new(cfg)
        })));
        assert!(msg.contains("rank"), "expected rank error for {bad_rank_target}: {msg}");
    }

    let zero_adapter_cfg = TransformerTrainConfig::new(qwen4_fixture_config())
        .with_use_cuda(false)
        .with_lora(4, 8.0, vec!["shared_expert.gate_proj".into()]);
    let msg_zero = panic_msg(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        TransformerTrainer::new(zero_adapter_cfg)
    })));
    assert!(msg_zero.contains("0 LoRA"), "expected 0-adapter refusal: {msg_zero}");
}
