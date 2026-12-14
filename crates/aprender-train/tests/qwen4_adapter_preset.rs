//! Failing-first TDD tests for `#8638` G2:
//! Qwen4 (`qwen4_exp`) `AttentionPlusSharedExpert` adapter preset, exact parameter/byte
//! sizing vs full all-linear, router/routed-expert freezing, and fail-closed target refusal.

use entrenar::lora::{
    qwen4_adapter_size, qwen4_compare_adapter_sizes, qwen4_routed_experts_adapter_params,
    resolve_qwen4_targets, LoRAConfig, Qwen4ModelSpec, Qwen4TargetError, Qwen4TargetPreset,
    Qwen4TargetRefusalKind,
};
use entrenar::transformer::{qwen4_fixture_config, qwen4_fixture_spec};
use std::path::Path;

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
    assert_eq!(fix_cmp.preset.param_count(), 30_400);
    assert_eq!(fix_cmp.preset.bytes_bf16(), 60_800);
    assert_eq!(fix_cmp.preset.bytes_f32(), 121_600);
    assert_eq!(fix_cmp.preset.router_params_touched, 0);
    assert_eq!(fix_cmp.preset.routed_expert_params_touched, 0);
    assert_eq!(fix_cmp.routed_expert_params, 98_304);
    assert_eq!(fix_cmp.router_params, 2_304);
    assert_eq!(fix_cmp.all_linear_params, 131_008);
    assert_eq!(fix_cmp.all_linear_bytes_bf16, 262_016);
    assert_eq!(fix_cmp.all_linear_bytes_f32, 524_032);
    assert!(fix_cmp.reduction_ratio() > 4.0);

    // 2. Real Qwen4-35B-A3B config dims parsed from config.json at rank=16.
    let a3b_from_json = Qwen4ModelSpec::from_hf_config_json(QWEN4_35B_A3B_CONFIG_JSON)
        .expect("35B-A3B config json must parse");
    assert_eq!(a3b_from_json, Qwen4ModelSpec::a3b_35b());
    let a3b_cmp = qwen4_compare_adapter_sizes(&a3b_from_json, 16).expect("35B size");
    assert_eq!(a3b_cmp.preset.attention_params, 16_250_880);
    assert_eq!(a3b_cmp.preset.shared_expert_params, 4_915_200);
    assert_eq!(a3b_cmp.preset.param_count(), 21_166_080);
    assert_eq!(a3b_cmp.preset.bytes_bf16(), 42_332_160);
    assert_eq!(a3b_cmp.preset.bytes_f32(), 84_664_320);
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
    assert!(a3b_cmp.reduction_ratio() > 60.0);

    // Cross-check qwen4_adapter_size agrees with preset measure_adapter_size.
    let direct_bf16 = qwen4_adapter_size(&a3b_from_json, 16, 2).expect("direct bf16");
    let direct_f32 = qwen4_adapter_size(&a3b_from_json, 16, 4).expect("direct f32");
    assert_eq!(direct_bf16.bytes, a3b_cmp.preset.bytes_bf16());
    assert_eq!(direct_f32.bytes, a3b_cmp.preset.bytes_f32());

    // 3. Checked-in 180B preview config.json fixture matches flash_next_preview().
    let preview_cfg_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../aprender-serve/tests/fixtures/qwen4_exp/config.json");
    let preview_json =
        std::fs::read_to_string(&preview_cfg_path).expect("read preview config.json");
    let preview_spec =
        Qwen4ModelSpec::from_hf_config_json(&preview_json).expect("preview config.json must parse");
    assert_eq!(preview_spec, Qwen4ModelSpec::flash_next_preview());
    let preview_size = qwen4_adapter_size(&preview_spec, 16, 2).expect("preview size");
    assert_eq!(preview_size.param_count(), 33_478_656);
    assert_eq!(preview_size.bytes_bf16(), 66_957_312);
    assert_eq!(preview_size.bytes_f32(), 133_914_624);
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
            err.rejected().iter().any(|(t, k)| t == target && *k == expected_kind),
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
