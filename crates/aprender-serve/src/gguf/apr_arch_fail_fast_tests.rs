use super::{ArchConstraints, GGUFConfig, NormType, ValidatedModelConfig};
use crate::apr::MappedAprModel;
use crate::error::RealizarError;
use crate::gguf::arch_registry::KNOWN_GGUF_ARCHS;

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

#[test]
fn f_ccg_101c_from_apr_unknown_and_unsupported_architectures_fail_closed() {
    for unknown in [
        "unknown_frontier_v99",
        "gpt_neox",
        "deepseek_v2",
        "DeepseekV2ForCausalLM",
        "qwen2moe",
        "mixtral",
        "qwen3-moe",
        "unknown",
        "auto",
        "",
        "ForCausalLM",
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

    // PMAT-807 parity: gemma3 is refused identically by from_apr and contract_gate
    for gemma3 in ["gemma3", "Gemma3ForCausalLM", "gemma3_text"] {
        let (_tmp, apr) = build_minimal_apr_model(gemma3);
        let err = GGUFConfig::from_apr(&apr, 128)
            .expect_err("from_apr must refuse unsupported gemma3 (PMAT-807)");
        match err {
            RealizarError::UnsupportedOperation { operation, reason } => {
                assert_eq!(operation, "load_apr_architecture", "{gemma3:?}");
                assert!(reason.contains("Gemma3"), "{gemma3:?}: {reason}");
            },
            other => panic!("expected UnsupportedOperation for {gemma3:?}, got {other:?}"),
        }
    }
}

#[test]
fn f_ccg_101c_from_apr_all_supported_registry_architectures_load() {
    assert_eq!(
        KNOWN_GGUF_ARCHS.len(),
        61,
        "registry length must stay pinned to contracts/arch-constraints-v1.yaml"
    );
    for &arch in KNOWN_GGUF_ARCHS {
        let (_tmp, apr) = build_minimal_apr_model(arch);
        if arch == "gemma3" {
            // PMAT-807: gemma3 is registered in YAML but refused until forward path lands
            assert!(GGUFConfig::from_apr(&apr, 128).is_err());
            continue;
        }
        let cfg = GGUFConfig::from_apr(&apr, 128)
            .unwrap_or_else(|e| panic!("registered APR architecture {arch:?} must load: {e}"));
        let expected = ArchConstraints::from_architecture(arch);
        assert_eq!(cfg.architecture, arch);
        assert_eq!(cfg.constraints, expected, "{arch}");
        assert_eq!(
            cfg.eps.to_bits(),
            expected.default_eps.to_bits(),
            "{arch} default_eps"
        );
        if expected.default_eps >= 1e-10 {
            let validated = ValidatedModelConfig::from_apr(&apr, 128)
                .unwrap_or_else(|e| panic!("validated APR architecture {arch:?} must load: {e}"));
            assert_eq!(validated.architecture(), arch);
            assert_eq!(validated.config().constraints, expected, "{arch}");
        }
    }
}

#[test]
fn f_ccg_101c_from_apr_normalizes_case_and_hf_class_names() {
    let cases = [
        (
            "LLaMA",
            "llama",
            NormType::RmsNorm,
            false,
            1e-5_f32,
            10_000.0_f32,
        ),
        (
            "Qwen2",
            "qwen2",
            NormType::RmsNorm,
            true,
            1e-6_f32,
            1_000_000.0_f32,
        ),
        (
            "LlamaForCausalLM",
            "llama",
            NormType::RmsNorm,
            false,
            1e-5_f32,
            10_000.0_f32,
        ),
        (
            "LLAMAFORCAUSALLM",
            "llama",
            NormType::RmsNorm,
            false,
            1e-5_f32,
            10_000.0_f32,
        ),
        (
            "Qwen2ForCausalLM",
            "qwen2",
            NormType::RmsNorm,
            true,
            1e-6_f32,
            1_000_000.0_f32,
        ),
        (
            "Gemma2ForCausalLM",
            "gemma2",
            NormType::RmsNorm,
            false,
            1e-6_f32,
            10_000.0_f32,
        ),
        (
            "T5ForConditionalGeneration",
            "t5",
            NormType::LayerNorm,
            false,
            1e-6_f32,
            10_000.0_f32,
        ),
        (
            "GPT2LMHeadModel",
            "gpt2",
            NormType::LayerNorm,
            true,
            1e-5_f32,
            10_000.0_f32,
        ),
        (
            "BertForMaskedLM",
            "bert",
            NormType::LayerNorm,
            true,
            1e-12_f32,
            10_000.0_f32,
        ),
        // Unicode Kelvin sign U+212A lowercases to 'k' via to_lowercase(), matching embedding.rs
        (
            "deepsee\u{212A}2",
            "deepseek2",
            NormType::RmsNorm,
            false,
            1e-6_f32,
            10_000.0_f32,
        ),
    ];

    for (raw, canonical, norm, has_bias, eps, rope_theta) in cases {
        let (_tmp, apr) = build_minimal_apr_model(raw);
        let cfg = GGUFConfig::from_apr(&apr, 128)
            .unwrap_or_else(|e| panic!("APR architecture {raw:?} must load: {e}"));
        assert_eq!(cfg.architecture, canonical, "{raw} stored architecture");
        assert_eq!(
            cfg.constraints,
            ArchConstraints::from_architecture(canonical),
            "{raw}"
        );
        assert_eq!(cfg.constraints.norm_type, norm, "{raw}");
        assert_eq!(cfg.constraints.has_bias, has_bias, "{raw}");
        assert_eq!(cfg.eps.to_bits(), eps.to_bits(), "{raw} eps");
        assert_eq!(
            cfg.rope_theta.to_bits(),
            rope_theta.to_bits(),
            "{raw} rope_theta"
        );
        if eps >= 1e-10 {
            let validated = ValidatedModelConfig::from_apr(&apr, 128)
                .unwrap_or_else(|e| panic!("validated APR architecture {raw:?} must load: {e}"));
            assert_eq!(validated.architecture(), canonical, "{raw}");
            assert_eq!(validated.config().constraints, cfg.constraints, "{raw}");
        }
    }
}

#[test]
fn f_ccg_101c_from_apr_resolves_model_type_and_hf_architecture_fallbacks() {
    let build_from_meta = |meta: serde_json::Value| -> (tempfile::NamedTempFile, MappedAprModel) {
        let meta_str = meta.to_string();
        let meta_bytes = meta_str.as_bytes();
        let meta_offset = 64u64;
        let meta_size = meta_bytes.len() as u32;
        let tail_offset = meta_offset + u64::from(meta_size);
        let mut header = [0u8; 64];
        header[0..4].copy_from_slice(b"APR\0");
        header[4] = 2;
        header[12..20].copy_from_slice(&meta_offset.to_le_bytes());
        header[20..24].copy_from_slice(&meta_size.to_le_bytes());
        header[24..32].copy_from_slice(&tail_offset.to_le_bytes());
        header[32..40].copy_from_slice(&tail_offset.to_le_bytes());
        let mut bytes = Vec::with_capacity(64 + meta_bytes.len());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(meta_bytes);
        let file = tempfile::NamedTempFile::new().expect("temp apr file");
        std::fs::write(file.path(), &bytes).expect("write apr");
        let mapped = MappedAprModel::from_path(file.path()).expect("map apr");
        (file, mapped)
    };

    // model_type-only APR file (no architecture key)
    let (_t1, apr_mt) = build_from_meta(serde_json::json!({
        "model_type": "qwen2",
        "hidden_size": 64,
        "num_layers": 1,
        "num_heads": 2,
        "num_kv_heads": 2,
        "intermediate_size": 128,
        "max_position_embeddings": 128,
    }));
    let cfg_mt =
        ValidatedModelConfig::from_apr(&apr_mt, 128).expect("model_type-only APR must load");
    assert_eq!(cfg_mt.architecture(), "qwen2");
    assert_eq!(cfg_mt.config().eps.to_bits(), 1e-6_f32.to_bits());

    // architecture="auto" + top-level hf_architecture fallback (matches embedding.rs:71-84)
    let (_t2, apr_hf) = build_from_meta(serde_json::json!({
        "architecture": "auto",
        "hf_architecture": "LlamaForCausalLM",
        "hidden_size": 64,
        "num_layers": 1,
        "num_heads": 2,
        "num_kv_heads": 2,
        "intermediate_size": 128,
        "max_position_embeddings": 128,
    }));
    let cfg_hf =
        ValidatedModelConfig::from_apr(&apr_hf, 128).expect("auto + hf_architecture APR must load");
    assert_eq!(cfg_hf.architecture(), "llama");
    assert_eq!(cfg_hf.config().eps.to_bits(), 1e-5_f32.to_bits());

    // architecture="auto" + nested model_config JSON string hf_architecture (ALB-106)
    let (_t2b, apr_mc) = build_from_meta(serde_json::json!({
        "architecture": "auto",
        "model_config": "{\"hf_architecture\": \"Qwen2ForCausalLM\"}",
        "hidden_size": 64,
        "num_layers": 1,
        "num_heads": 2,
        "num_kv_heads": 2,
        "intermediate_size": 128,
        "max_position_embeddings": 128,
    }));
    let cfg_mc =
        ValidatedModelConfig::from_apr(&apr_mc, 128).expect("auto + model_config APR must load");
    assert_eq!(cfg_mc.architecture(), "qwen2");
    assert_eq!(cfg_mc.config().eps.to_bits(), 1e-6_f32.to_bits());

    // Direct contract_gate reader-path Unicode Kelvin-sign test
    crate::contract_gate::validate_model_load_basic("deepsee\u{212A}2", 1, 64, 2, 2, 128, 128)
        .expect("contract_gate must accept Unicode Kelvin-sign lowercase match");

    // model_type-only with unknown arch still fails closed
    let (_t3, apr_bad) = build_from_meta(serde_json::json!({
        "model_type": "unknown_frontier_v99",
        "hidden_size": 64,
        "num_layers": 1,
        "num_heads": 2,
        "num_kv_heads": 2,
        "intermediate_size": 128,
        "max_position_embeddings": 128,
    }));
    let err = GGUFConfig::from_apr(&apr_bad, 128).expect_err("unknown model_type must fail closed");
    match err {
        RealizarError::UnsupportedOperation { operation, reason } => {
            assert_eq!(operation, "load_apr_architecture");
            assert_eq!(
                reason,
                "Unsupported APR architecture 'unknown_frontier_v99': not registered in contracts/arch-constraints-v1.yaml"
            );
        },
        other => panic!("expected UnsupportedOperation, got {other:?}"),
    }
}
