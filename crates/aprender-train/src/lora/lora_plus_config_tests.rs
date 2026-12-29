use super::*;

#[test]
fn test_default_config_is_valid_with_ratio_16() {
    let cfg = LoRaPlusConfig::default();
    assert!(cfg.validate().is_ok());
    assert!((cfg.lr_ratio - 16.0).abs() < f32::EPSILON);
    assert!((cfg.base_lr - DEFAULT_BASE_LR).abs() < f32::EPSILON);
    assert!((cfg.weight_decay - 0.0).abs() < f32::EPSILON);
}

#[test]
fn test_effective_lr_exact_ratio() {
    let cfg = LoRaPlusConfig::new(2e-4, 16.0);
    let lr_a = cfg.effective_lr(LoRaPlusParamGroup::MatrixA);
    let lr_b = cfg.effective_lr(LoRaPlusParamGroup::MatrixB);
    let lr_base = cfg.effective_lr(LoRaPlusParamGroup::Base);

    assert!((lr_a - 2e-4).abs() < 1e-10);
    assert!((lr_base - lr_a).abs() < 1e-10);
    assert!((lr_b / lr_a - cfg.lr_ratio).abs() < 1e-6);
}

#[test]
fn test_config_validation_rejects_invalid_and_decay_inversion() {
    let invalid_cases = [
        LoRaPlusConfig { base_lr: 0.0, lr_ratio: 16.0, weight_decay: 0.0 },
        LoRaPlusConfig { base_lr: -1e-4, lr_ratio: 16.0, weight_decay: 0.0 },
        LoRaPlusConfig { base_lr: f32::NAN, lr_ratio: 16.0, weight_decay: 0.0 },
        LoRaPlusConfig { base_lr: f32::INFINITY, lr_ratio: 16.0, weight_decay: 0.0 },
        LoRaPlusConfig { base_lr: 1e-4, lr_ratio: 0.0, weight_decay: 0.0 },
        LoRaPlusConfig { base_lr: 1e-4, lr_ratio: -4.0, weight_decay: 0.0 },
        LoRaPlusConfig { base_lr: 1e-4, lr_ratio: f32::NAN, weight_decay: 0.0 },
        LoRaPlusConfig { base_lr: 1e-4, lr_ratio: 16.0, weight_decay: -0.01 },
        LoRaPlusConfig { base_lr: 1e-4, lr_ratio: 16.0, weight_decay: f32::INFINITY },
        LoRaPlusConfig { base_lr: f32::MAX, lr_ratio: 2.0, weight_decay: 0.0 },
        // lr_b * weight_decay >= 1.0 (sign inversion / zeroing)
        LoRaPlusConfig { base_lr: 0.1, lr_ratio: 16.0, weight_decay: 0.7 },
        LoRaPlusConfig { base_lr: 0.1, lr_ratio: 10.0, weight_decay: 1.0 },
        // lr_a * weight_decay >= 1.0 when lr_ratio < 1.0
        LoRaPlusConfig { base_lr: 1.0, lr_ratio: 0.1, weight_decay: 1.0 },
        // lr_b * weight_decay overflow
        LoRaPlusConfig { base_lr: 1e20, lr_ratio: 16.0, weight_decay: 1e20 },
    ];
    for cfg in invalid_cases {
        assert!(cfg.validate().is_err(), "expected validation failure for {cfg:?}");
    }
}

#[test]
fn test_config_deserialization_enforces_validation() {
    let valid_json = r#"{"base_lr":0.0001,"lr_ratio":16.0,"weight_decay":0.01}"#;
    assert!(serde_json::from_str::<LoRaPlusConfig>(valid_json).is_ok());

    let bad_decay_json = r#"{"base_lr":0.1,"lr_ratio":16.0,"weight_decay":1.0}"#;
    assert!(serde_json::from_str::<LoRaPlusConfig>(bad_decay_json).is_err());

    let neg_lr_json = r#"{"base_lr":-0.001,"lr_ratio":16.0,"weight_decay":0.0}"#;
    assert!(serde_json::from_str::<LoRaPlusConfig>(neg_lr_json).is_err());
}

#[test]
fn test_classify_lora_param_strict_routing() {
    let matrix_a_names = [
        "model.layers.0.self_attn.q_proj.lora_a.weight",
        "model.layers.0.self_attn.q_proj.lora_A.default.weight",
        "embed.lora_embedding_A.adapter1.weight",
        "layers.3.v_proj.lora_a",
        "q_proj_lora_a",
        "q_proj_lora_a.weight",
        "lora_a",
    ];
    for name in matrix_a_names {
        assert_eq!(
            classify_lora_param(name),
            LoRaPlusParamGroup::MatrixA,
            "expected MatrixA for {name}"
        );
    }

    let matrix_b_names = [
        "model.layers.0.self_attn.q_proj.lora_b.weight",
        "model.layers.0.self_attn.q_proj.lora_B.default.weight",
        "embed.lora_embedding_B.adapter1.weight",
        "layers.3.v_proj.lora_b",
        "q_proj_lora_b",
        "q_proj_lora_b.weight",
        "lora_b",
    ];
    for name in matrix_b_names {
        assert_eq!(
            classify_lora_param(name),
            LoRaPlusParamGroup::MatrixB,
            "expected MatrixB for {name}"
        );
    }

    // Must NEVER misclassify non-LoRA base weights ending in _a or _b
    let base_names = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
        "layers.0.input_layernorm.weight",
        "proj_b.weight",
        "ln_b.weight",
        "norm_b.bias",
        "gate_b.weight",
        "conv_b.weight",
        "head_a.weight",
        "foo_b.weight.default",
        "",
    ];
    for name in base_names {
        assert_eq!(classify_lora_param(name), LoRaPlusParamGroup::Base, "expected Base for {name}");
    }
}
