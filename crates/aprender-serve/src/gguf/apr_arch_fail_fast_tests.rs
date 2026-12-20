use super::{ArchConstraints, GGUFConfig, NormType, ValidatedModelConfig};
use crate::apr::MappedAprModel;
use crate::contract_gate::{extract_apr_architecture, validate_model_load_basic};
use crate::error::RealizarError;
use crate::gguf::arch_registry::KNOWN_GGUF_ARCHS;

fn build_apr_from_meta(meta: serde_json::Value) -> (tempfile::NamedTempFile, MappedAprModel) {
    let meta_str = meta.to_string();
    let meta_bytes = meta_str.as_bytes();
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

fn build_minimal_apr_model(arch: &str) -> (tempfile::NamedTempFile, MappedAprModel) {
    build_apr_from_meta(serde_json::json!({
        "architecture": arch,
        "hidden_size": 64,
        "num_layers": 1,
        "num_heads": 2,
        "num_kv_heads": 2,
        "intermediate_size": 128,
        "max_position_embeddings": 128,
    }))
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
        let expected_display = if unknown.is_empty() || unknown.eq_ignore_ascii_case("auto") {
            unknown.to_string()
        } else {
            unknown.to_lowercase()
        };
        let expected_reason = format!(
            "Unsupported APR architecture '{expected_display}': not registered in contracts/arch-constraints-v1.yaml"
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
            match GGUFConfig::from_apr(&apr, 128)
                .expect_err("gemma3 must be refused by PMAT-807 gate")
            {
                RealizarError::UnsupportedOperation { operation, reason } => {
                    assert_eq!(operation, "load_apr_architecture");
                    assert!(reason.contains("Gemma3"), "unexpected reason: {reason}");
                },
                other => panic!("expected UnsupportedOperation for gemma3, got {other:?}"),
            }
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
fn f_ccg_101c_from_apr_normalizes_case_hf_and_shared_fallback_chain() {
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
        assert_eq!(cfg.architecture, canonical, "{raw}");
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
    }

    // Shared extract_apr_architecture Unicode Kelvin-sign check (direct reader path)
    let kelvin_meta = serde_json::json!({ "architecture": "deepsee\u{212A}2" });
    assert_eq!(
        extract_apr_architecture(&kelvin_meta).as_deref(),
        Some("deepseek2")
    );
    validate_model_load_basic("deepsee\u{212A}2", 1, 64, 2, 2, 128, 128)
        .expect("contract_gate must accept Kelvin-sign lowercase match");

    // 1. model_type-only APR file
    let meta_mt = serde_json::json!({
        "model_type": "qwen2",
        "hidden_size": 64, "num_layers": 1, "num_heads": 2, "num_kv_heads": 2,
        "intermediate_size": 128, "max_position_embeddings": 128,
    });
    assert_eq!(extract_apr_architecture(&meta_mt).as_deref(), Some("qwen2"));
    let (_t1, apr_mt) = build_apr_from_meta(meta_mt);
    assert_eq!(
        ValidatedModelConfig::from_apr(&apr_mt, 128)
            .unwrap()
            .architecture(),
        "qwen2"
    );

    // 1b. architecture takes precedence over model_type (pins apr/weight.rs:542 parity)
    let meta_both = serde_json::json!({
        "architecture": "qwen2",
        "model_type": "llama",
        "hidden_size": 64, "num_layers": 1, "num_heads": 2, "num_kv_heads": 2,
        "intermediate_size": 128, "max_position_embeddings": 128,
    });
    assert_eq!(
        extract_apr_architecture(&meta_both).as_deref(),
        Some("qwen2")
    );
    let (_t1b, apr_both) = build_apr_from_meta(meta_both);
    assert_eq!(
        crate::contract_gate::extract_apr_metadata_architecture(&apr_both.metadata).as_deref(),
        Some("qwen2")
    );
    assert_eq!(
        ValidatedModelConfig::from_apr(&apr_both, 128)
            .unwrap()
            .architecture(),
        "qwen2"
    );

    // 2. JSON null, empty, "auto", or non-string architecture falls back to model_type identically
    for bad_arch in [
        serde_json::Value::Null,
        serde_json::json!(""),
        serde_json::json!("auto"),
        serde_json::json!(123),
    ] {
        let meta_fb = serde_json::json!({
            "architecture": bad_arch,
            "model_type": "llama",
            "hidden_size": 64, "num_layers": 1, "num_heads": 2, "num_kv_heads": 2,
            "intermediate_size": 128, "max_position_embeddings": 128,
        });
        assert_eq!(
            extract_apr_architecture(&meta_fb).as_deref(),
            Some("llama"),
            "fallback to model_type for architecture={bad_arch:?}"
        );
        if bad_arch.is_number() {
            // mapped_apr_model.rs:123 resets typed AprMetadata on non-string architecture -> C-01
            let (_t, apr_fb) = build_apr_from_meta(meta_fb);
            match GGUFConfig::from_apr(&apr_fb, 128)
                .expect_err("non-string architecture resets typed AprMetadata -> C-01")
            {
                RealizarError::InvalidConfiguration(msg) => {
                    assert_eq!(
                        msg,
                        "C-01: APR model missing 'architecture' metadata — cannot infer model type"
                    );
                },
                other => panic!("expected InvalidConfiguration, got {other:?}"),
            }
        } else {
            let (_t, apr_fb) = build_apr_from_meta(meta_fb);
            assert_eq!(
                ValidatedModelConfig::from_apr(&apr_fb, 128)
                    .unwrap()
                    .architecture(),
                "llama",
                "from_apr fallback to model_type for architecture={bad_arch:?}"
            );
        }
    }

    // 2b. Top-level architecture takes precedence over text_config.hf_architecture
    // (kills swapping tier order in extract_apr_architecture)
    let meta_top_over_tc = serde_json::json!({
        "architecture": "qwen2",
        "text_config": { "hf_architecture": "LlamaForCausalLM" },
        "hidden_size": 64, "num_layers": 1, "num_heads": 2, "num_kv_heads": 2,
        "intermediate_size": 128, "max_position_embeddings": 128,
    });
    assert_eq!(
        extract_apr_architecture(&meta_top_over_tc).as_deref(),
        Some("qwen2")
    );
    let (_t2b, apr_top_over_tc) = build_apr_from_meta(meta_top_over_tc);
    assert_eq!(
        ValidatedModelConfig::from_apr(&apr_top_over_tc, 128)
            .unwrap()
            .architecture(),
        "qwen2"
    );

    // 2c. Whitespace-only architecture (" ") does NOT fall back to model_type; fails closed
    let meta_ws = serde_json::json!({
        "architecture": " ",
        "model_type": "llama",
        "hidden_size": 64, "num_layers": 1, "num_heads": 2, "num_kv_heads": 2,
        "intermediate_size": 128, "max_position_embeddings": 128,
    });
    assert_eq!(extract_apr_architecture(&meta_ws).as_deref(), Some(" "));
    let (_t2c, apr_ws) = build_apr_from_meta(meta_ws);
    match GGUFConfig::from_apr(&apr_ws, 128)
        .expect_err("whitespace-only architecture must fail closed, not fall back to model_type")
    {
        RealizarError::UnsupportedOperation { operation, reason } => {
            assert_eq!(operation, "load_apr_architecture");
            assert_eq!(
                reason,
                "Unsupported APR architecture ' ': not registered in contracts/arch-constraints-v1.yaml"
            );
        },
        other => panic!("expected UnsupportedOperation, got {other:?}"),
    }

    // 3. model_type="auto" + text_config with BOTH hf_architecture and architecture (precedence pin)
    let meta_tc = serde_json::json!({
        "model_type": "auto",
        "text_config": { "hf_architecture": "LlamaForCausalLM", "architecture": "qwen2" },
        "hidden_size": 64, "num_layers": 1, "num_heads": 2, "num_kv_heads": 2,
        "intermediate_size": 128, "max_position_embeddings": 128,
    });
    assert_eq!(
        extract_apr_architecture(&meta_tc).as_deref(),
        Some("llamaforcausallm")
    );
    let (_t3, apr_tc) = build_apr_from_meta(meta_tc);
    assert_eq!(
        ValidatedModelConfig::from_apr(&apr_tc, 128)
            .unwrap()
            .architecture(),
        "llama"
    );

    // 3b. text_config.hf_architecture="auto" must be skipped so text_config.architecture wins
    // (kills removing `.filter(|s| valid(s))` in contract_gate::extract_apr_architecture)
    let meta_tc_auto = serde_json::json!({
        "architecture": "auto",
        "text_config": { "hf_architecture": "auto", "architecture": "LlamaForCausalLM" },
        "hidden_size": 64, "num_layers": 1, "num_heads": 2, "num_kv_heads": 2,
        "intermediate_size": 128, "max_position_embeddings": 128,
    });
    assert_eq!(
        extract_apr_architecture(&meta_tc_auto).as_deref(),
        Some("llamaforcausallm")
    );
    let (_t3b, apr_tc_auto) = build_apr_from_meta(meta_tc_auto);
    assert_eq!(
        ValidatedModelConfig::from_apr(&apr_tc_auto, 128)
            .unwrap()
            .architecture(),
        "llama"
    );

    // 4. architecture="auto" + nested model_config JSON string text_config.hf_architecture (ALB-106)
    // Also pin text_config.hf_architecture=null falling through to model_config!
    let meta_mc_null_tc = serde_json::json!({
        "architecture": "auto",
        "text_config": { "hf_architecture": null },
        "model_config": "{\"hf_architecture\": \"LlamaForCausalLM\"}",
        "hidden_size": 64, "num_layers": 1, "num_heads": 2, "num_kv_heads": 2,
        "intermediate_size": 128, "max_position_embeddings": 128,
    });
    assert_eq!(
        extract_apr_architecture(&meta_mc_null_tc).as_deref(),
        Some("llamaforcausallm")
    );
    let (_t4a, apr_mc_null_tc) = build_apr_from_meta(meta_mc_null_tc);
    assert_eq!(
        ValidatedModelConfig::from_apr(&apr_mc_null_tc, 128)
            .unwrap()
            .architecture(),
        "llama"
    );
    let meta_mc = serde_json::json!({
        "architecture": "auto",
        "model_config": "{\"text_config\": {\"hf_architecture\": \"Qwen2ForCausalLM\"}}",
        "hidden_size": 64, "num_layers": 1, "num_heads": 2, "num_kv_heads": 2,
        "intermediate_size": 128, "max_position_embeddings": 128,
    });
    assert_eq!(
        extract_apr_architecture(&meta_mc).as_deref(),
        Some("qwen2forcausallm")
    );
    let (_t4, apr_mc) = build_apr_from_meta(meta_mc);
    assert_eq!(
        ValidatedModelConfig::from_apr(&apr_mc, 128)
            .unwrap()
            .architecture(),
        "qwen2"
    );

    // 5. Top-level hf_architecture and object-valued model_config are NOT read by either path
    let meta_top_hf = serde_json::json!({
        "hf_architecture": "LlamaForCausalLM",
        "hidden_size": 64, "num_layers": 1, "num_heads": 2, "num_kv_heads": 2,
        "intermediate_size": 128, "max_position_embeddings": 128,
    });
    assert_eq!(extract_apr_architecture(&meta_top_hf), None);
    let (_t5, apr_top_hf) = build_apr_from_meta(meta_top_hf);
    match GGUFConfig::from_apr(&apr_top_hf, 128)
        .expect_err("top-level hf_architecture must not satisfy C-01")
    {
        RealizarError::InvalidConfiguration(msg) => {
            assert_eq!(
                msg,
                "C-01: APR model missing 'architecture' metadata — cannot infer model type"
            );
        },
        other => panic!("expected InvalidConfiguration, got {other:?}"),
    }

    let meta_obj_mc = serde_json::json!({
        "model_config": { "hf_architecture": "LlamaForCausalLM" },
        "hidden_size": 64, "num_layers": 1, "num_heads": 2, "num_kv_heads": 2,
        "intermediate_size": 128, "max_position_embeddings": 128,
    });
    assert_eq!(extract_apr_architecture(&meta_obj_mc), None);
    let (_t6, apr_obj_mc) = build_apr_from_meta(meta_obj_mc);
    match GGUFConfig::from_apr(&apr_obj_mc, 128)
        .expect_err("object-valued model_config must not satisfy C-01")
    {
        RealizarError::InvalidConfiguration(msg) => {
            assert_eq!(
                msg,
                "C-01: APR model missing 'architecture' metadata — cannot infer model type"
            );
        },
        other => panic!("expected InvalidConfiguration, got {other:?}"),
    }

    // 6. Unregistered HF class name FalconH1ForCausalLM -> falconh1 fails closed
    let (_t7, apr_fh1) = build_minimal_apr_model("FalconH1ForCausalLM");
    match GGUFConfig::from_apr(&apr_fh1, 128)
        .expect_err("FalconH1ForCausalLM -> falconh1 is unregistered and must fail closed")
    {
        RealizarError::UnsupportedOperation { operation, reason } => {
            assert_eq!(operation, "load_apr_architecture");
            assert_eq!(
                reason,
                "Unsupported APR architecture 'falconh1forcausallm': not registered in contracts/arch-constraints-v1.yaml"
            );
        },
        other => panic!("expected UnsupportedOperation, got {other:?}"),
    }
}
