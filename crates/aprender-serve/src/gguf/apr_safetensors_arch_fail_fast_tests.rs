use super::{GGUFConfig, NormType, ValidatedModelConfig};
use crate::apr::MappedAprModel;
use crate::error::RealizarError;
use crate::SafetensorsConfig;

fn build_minimal_apr_model(arch: &str) -> (tempfile::NamedTempFile, MappedAprModel) {
    let meta = serde_json::json!({
        "architecture": arch,
        "hidden_size": 64,
        "num_layers": 1,
        "num_heads": 2,
        "num_kv_heads": 2,
        "intermediate_size": 128,
        "max_position_embeddings": 128,
    })
    .to_string();
    let meta_bytes = meta.as_bytes();
    let meta_offset = 64u64;
    let meta_size = meta_bytes.len() as u32;
    let tail_offset = meta_offset + u64::from(meta_size);

    let mut header = [0u8; 64];
    header[0..4].copy_from_slice(b"APR\0");
    header[4] = 2; // major
    header[5] = 0; // minor
    header[12..20].copy_from_slice(&meta_offset.to_le_bytes());
    header[20..24].copy_from_slice(&meta_size.to_le_bytes());
    header[24..32].copy_from_slice(&tail_offset.to_le_bytes());
    header[32..40].copy_from_slice(&tail_offset.to_le_bytes());

    let mut bytes = Vec::with_capacity(64 + meta_bytes.len());
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(meta_bytes);

    let file = tempfile::NamedTempFile::new().expect("temp apr file");
    std::fs::write(file.path(), &bytes).expect("write minimal apr");
    let mapped = MappedAprModel::from_path(file.path()).expect("map minimal apr");
    (file, mapped)
}

fn minimal_safetensors_config(
    model_type: Option<&str>,
    architectures: Option<Vec<&str>>,
) -> SafetensorsConfig {
    SafetensorsConfig {
        hidden_size: Some(64),
        num_hidden_layers: Some(1),
        num_attention_heads: Some(2),
        num_key_value_heads: Some(2),
        vocab_size: Some(128),
        intermediate_size: Some(128),
        max_position_embeddings: Some(128),
        rms_norm_eps: None,
        rope_theta: None,
        architectures: architectures.map(|v| v.into_iter().map(str::to_string).collect()),
        model_type: model_type.map(str::to_string),
        bos_token_id: None,
        eos_token_id: None,
        tie_word_embeddings: None,
        ..Default::default()
    }
}

#[test]
fn f_ccg_101c_from_apr_unknown_architecture_fails_closed() {
    for unknown in [
        "unknown_frontier_v99",
        "",
        "LLAMA",
        " llama",
        "llama ",
        "\tllama",
        "\nllama",
    ] {
        let (_tmp, apr) = build_minimal_apr_model(unknown);
        let expected_reason = format!(
            "Unsupported APR architecture '{unknown}': not registered in contracts/arch-constraints-v1.yaml"
        );

        let raw_err = GGUFConfig::from_apr(&apr, 128)
            .expect_err("GGUFConfig::from_apr must refuse unknown architecture");
        match raw_err {
            RealizarError::UnsupportedOperation { operation, reason } => {
                assert_eq!(operation, "load_apr_architecture", "{unknown:?}");
                assert_eq!(reason, expected_reason, "{unknown:?}");
            },
            other => panic!("expected UnsupportedOperation for {unknown:?}, got {other:?}"),
        }

        let val_err = ValidatedModelConfig::from_apr(&apr, 128)
            .expect_err("ValidatedModelConfig::from_apr must refuse unknown architecture");
        match val_err {
            RealizarError::UnsupportedOperation { operation, reason } => {
                assert_eq!(operation, "load_apr_architecture", "{unknown:?}");
                assert_eq!(reason, expected_reason, "{unknown:?}");
            },
            other => panic!("expected UnsupportedOperation for {unknown:?}, got {other:?}"),
        }
    }
}

#[test]
fn f_ccg_101c_from_apr_known_architectures_resolve_contract_constraints() {
    let (_t1, llama_apr) = build_minimal_apr_model("llama");
    let llama = ValidatedModelConfig::from_apr(&llama_apr, 128).expect("llama apr");
    assert_eq!(llama.architecture(), "llama");
    assert_eq!(llama.config().constraints.norm_type, NormType::RmsNorm);
    assert!(!llama.config().constraints.has_bias);
    assert_eq!(llama.config().eps.to_bits(), 1e-5_f32.to_bits());

    let (_t2, q2_apr) = build_minimal_apr_model("qwen2");
    let q2 = ValidatedModelConfig::from_apr(&q2_apr, 128).expect("qwen2 apr");
    assert!(q2.config().constraints.has_bias);
    assert_eq!(q2.config().eps.to_bits(), 1e-6_f32.to_bits());

    let (_t3, q4_apr) = build_minimal_apr_model("qwen4");
    let q4 = ValidatedModelConfig::from_apr(&q4_apr, 128).expect("qwen4 apr");
    assert!(q4.config().constraints.has_qk_norm);
    assert!(!q4.config().constraints.is_moe);
    assert_eq!(q4.config().eps.to_bits(), 1e-6_f32.to_bits());

    let (_t4, q4e_apr) = build_minimal_apr_model("qwen4exp");
    let q4e = ValidatedModelConfig::from_apr(&q4e_apr, 128).expect("qwen4exp apr");
    assert!(q4e.config().constraints.has_qk_norm);
    assert!(q4e.config().constraints.is_moe);
    assert_eq!(q4e.config().eps.to_bits(), 1e-6_f32.to_bits());

    let (_t5, gpt2_apr) = build_minimal_apr_model("gpt2");
    let gpt2 = ValidatedModelConfig::from_apr(&gpt2_apr, 128).expect("gpt2 apr");
    assert_eq!(gpt2.config().constraints.norm_type, NormType::LayerNorm);
    assert!(gpt2.config().constraints.has_bias);
    assert_eq!(gpt2.config().eps.to_bits(), 1e-5_f32.to_bits());
}

#[test]
fn f_ccg_101c_from_safetensors_config_unknown_architecture_fails_closed() {
    let cases: &[(Option<&str>, Option<Vec<&str>>, &str)] = &[
        (Some("unknown_frontier_v99"), None, "unknown_frontier_v99"),
        (
            Some("unknown_frontier_v99"),
            Some(vec!["LlamaForCausalLM"]),
            "unknown_frontier_v99",
        ),
        (None, None, "unknown"),
        (
            Some(""),
            Some(vec!["UnknownForCausalLM"]),
            "UnknownForCausalLM",
        ),
        (None, Some(vec![" Qwen2ForCausalLM"]), " Qwen2ForCausalLM"),
        (Some("LLAMA"), None, "LLAMA"),
        (Some(" qwen2"), None, " qwen2"),
        (Some("\tqwen2"), None, "\tqwen2"),
    ];

    for (model_type, archs, expected_arch) in cases {
        let cfg = minimal_safetensors_config(*model_type, archs.clone());
        let expected_reason = format!(
            "Unsupported SafeTensors architecture '{expected_arch}': not registered in contracts/arch-constraints-v1.yaml"
        );
        let err = ValidatedModelConfig::from_safetensors_config(&cfg)
            .expect_err("from_safetensors_config must refuse unknown architecture");
        match err {
            RealizarError::UnsupportedOperation { operation, reason } => {
                assert_eq!(
                    operation, "load_safetensors_architecture",
                    "{expected_arch}"
                );
                assert_eq!(reason, expected_reason, "{expected_arch}");
            },
            other => panic!("expected UnsupportedOperation for {expected_arch}, got {other:?}"),
        }
    }
}

#[test]
fn f_ccg_101c_from_safetensors_config_known_architectures_resolve_contract_constraints() {
    // Prefer canonical model_type slug even when HF architectures[] holds class name.
    let q2 = ValidatedModelConfig::from_safetensors_config(&minimal_safetensors_config(
        Some("qwen2"),
        Some(vec!["Qwen2ForCausalLM"]),
    ))
    .expect("qwen2 safetensors");
    assert_eq!(q2.architecture(), "qwen2");
    assert!(q2.config().constraints.has_bias);
    assert_eq!(q2.config().eps.to_bits(), 1e-6_f32.to_bits());
    assert_eq!(q2.config().rope_theta.to_bits(), 1_000_000.0_f32.to_bits());

    // HF Gemma3 config.json uses model_type="gemma3_text" with architectures=["Gemma3ForCausalLM"].
    let gemma3 = ValidatedModelConfig::from_safetensors_config(&minimal_safetensors_config(
        Some("gemma3_text"),
        Some(vec!["Gemma3ForCausalLM"]),
    ))
    .expect("gemma3_text safetensors");
    assert_eq!(gemma3.architecture(), "gemma3");
    assert_eq!(gemma3.config().constraints.norm_type, NormType::RmsNorm);
    assert_eq!(gemma3.config().eps.to_bits(), 1e-6_f32.to_bits());

    // Empty model_type falls back to HF *ForCausalLM class name.
    let llama_cls = ValidatedModelConfig::from_safetensors_config(&minimal_safetensors_config(
        Some(""),
        Some(vec!["LlamaForCausalLM"]),
    ))
    .expect("LlamaForCausalLM via empty model_type");
    assert_eq!(llama_cls.architecture(), "llama");
    assert!(!llama_cls.config().constraints.has_bias);
    assert_eq!(llama_cls.config().eps.to_bits(), 1e-5_f32.to_bits());

    // None model_type falls back to HF *ForCausalLM class name.
    let q2_cls = ValidatedModelConfig::from_safetensors_config(&minimal_safetensors_config(
        None,
        Some(vec!["Qwen2ForCausalLM"]),
    ))
    .expect("Qwen2ForCausalLM via None model_type");
    assert_eq!(q2_cls.architecture(), "qwen2");
    assert!(q2_cls.config().constraints.has_bias);
    assert_eq!(q2_cls.config().eps.to_bits(), 1e-6_f32.to_bits());
    assert_eq!(
        q2_cls.config().rope_theta.to_bits(),
        1_000_000.0_f32.to_bits()
    );

    // Fallback to architectures[0] when model_type is None and architectures[0] is registered.
    let q2_arch_only = ValidatedModelConfig::from_safetensors_config(&minimal_safetensors_config(
        None,
        Some(vec!["qwen2"]),
    ))
    .expect("qwen2 via architectures[0]");
    assert_eq!(q2_arch_only.architecture(), "qwen2");
    assert!(q2_arch_only.config().constraints.has_bias);

    // Explicit rms_norm_eps overrides contract default_eps.
    let mut custom_eps_cfg = minimal_safetensors_config(Some("llama"), None);
    custom_eps_cfg.rms_norm_eps = Some(1e-4);
    let custom_eps =
        ValidatedModelConfig::from_safetensors_config(&custom_eps_cfg).expect("custom eps");
    assert_eq!(custom_eps.config().eps.to_bits(), 1e-4_f32.to_bits());

    // llama must inherit 1e-5 from contract default_eps when rms_norm_eps is None (not hardcoded 1e-6).
    let llama = ValidatedModelConfig::from_safetensors_config(&minimal_safetensors_config(
        Some("llama"),
        Some(vec!["LlamaForCausalLM"]),
    ))
    .expect("llama safetensors");
    assert_eq!(llama.architecture(), "llama");
    assert!(!llama.config().constraints.has_bias);
    assert_eq!(llama.config().eps.to_bits(), 1e-5_f32.to_bits());

    let q4 = ValidatedModelConfig::from_safetensors_config(&minimal_safetensors_config(
        Some("qwen4"),
        None,
    ))
    .expect("qwen4 safetensors");
    assert!(q4.config().constraints.has_qk_norm);
    assert!(!q4.config().constraints.is_moe);
    assert_eq!(q4.config().eps.to_bits(), 1e-6_f32.to_bits());

    let q4e = ValidatedModelConfig::from_safetensors_config(&minimal_safetensors_config(
        Some("qwen4exp"),
        None,
    ))
    .expect("qwen4exp safetensors");
    assert!(q4e.config().constraints.has_qk_norm);
    assert!(q4e.config().constraints.is_moe);
    assert_eq!(q4e.config().eps.to_bits(), 1e-6_f32.to_bits());
}

#[test]
fn f_ccg_101c_safetensors_converter_propagates_unknown_architecture_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let st_path = dir.path().join("model.safetensors");
    let cfg_path = dir.path().join("config.json");

    // Minimal valid SafeTensors header: 8-byte header len + "{}" (0 tensors).
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&2u64.to_le_bytes());
    st_bytes.extend_from_slice(b"{}");
    std::fs::write(&st_path, st_bytes).expect("write model.safetensors");

    let cfg_json = serde_json::json!({
        "model_type": "unknown_frontier_v99",
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": 128,
        "intermediate_size": 128,
        "max_position_embeddings": 128
    });
    std::fs::write(&cfg_path, cfg_json.to_string()).expect("write config.json");

    let err = crate::safetensors_infer::SafetensorsToAprConverter::convert(&st_path)
        .expect_err("SafetensorsToAprConverter::convert must fail closed on unknown_frontier_v99");
    match err {
        RealizarError::UnsupportedOperation { operation, reason } => {
            assert_eq!(operation, "load_safetensors_architecture");
            assert_eq!(
                reason,
                "Unsupported SafeTensors architecture 'unknown_frontier_v99': not registered in contracts/arch-constraints-v1.yaml"
            );
        },
        other => panic!("expected UnsupportedOperation from converter, got {other:?}"),
    }
}
