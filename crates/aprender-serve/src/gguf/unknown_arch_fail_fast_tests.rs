use super::{Activation, ArchConstraints, GGUFConfig, MlpType, NormType, PositionalEncoding};
use crate::error::RealizarError;
use crate::gguf::{GGUFHeader, GGUFModel, GGUFTransformer, GGUFValue};
use std::collections::{BTreeSet, HashMap};

fn synthetic_model(arch: &str) -> GGUFModel {
    let mut metadata = HashMap::new();
    metadata.insert(
        "general.architecture".to_string(),
        GGUFValue::String(arch.to_string()),
    );
    metadata.insert(format!("{arch}.embedding_length"), GGUFValue::UInt32(64));
    metadata.insert(format!("{arch}.block_count"), GGUFValue::UInt32(1));
    metadata.insert(format!("{arch}.attention.head_count"), GGUFValue::UInt32(2));
    metadata.insert(
        format!("{arch}.attention.head_count_kv"),
        GGUFValue::UInt32(2),
    );
    metadata.insert(format!("{arch}.context_length"), GGUFValue::UInt32(128));
    GGUFModel {
        header: GGUFHeader {
            magic: 0x4655_4747,
            version: 3,
            tensor_count: 0,
            metadata_count: metadata.len() as u64,
        },
        metadata,
        tensors: Vec::new(),
        tensor_data_start: 0,
    }
}

#[test]
fn f_ccg_101_unknown_architecture_fails_closed_in_config_and_transformer_loader() {
    for unknown in [
        "unknown_frontier_v99",
        "",
        "llama99",
        "qwen99",
        "LLAMA",
        "Qwen2",
        "QWEN3_MOE",
        " llama",
        "llama ",
        " qwen3",
        "qwen2.5 ",
    ] {
        assert!(
            ArchConstraints::try_from_architecture(unknown).is_none(),
            "try_from_architecture must return None for {unknown:?}"
        );
        let model = synthetic_model(unknown);
        let expected_reason = format!(
            "Unsupported GGUF general.architecture '{unknown}': not registered in contracts/arch-constraints-v1.yaml"
        );

        let cfg_err = GGUFConfig::from_gguf(&model)
            .expect_err("GGUFConfig::from_gguf must refuse unknown architecture");
        match cfg_err {
            RealizarError::UnsupportedOperation { operation, reason } => {
                assert_eq!(operation, "load_gguf_architecture", "{unknown:?}");
                assert_eq!(reason, expected_reason, "{unknown:?}");
            },
            other => panic!("expected UnsupportedOperation for {unknown:?}, got {other:?}"),
        }

        let tr_err = match GGUFTransformer::from_gguf(&model, &[]) {
            Err(e) => e,
            Ok(_) => {
                panic!("GGUFTransformer::from_gguf must refuse unknown architecture {unknown:?}")
            },
        };
        match tr_err {
            RealizarError::UnsupportedOperation { operation, reason } => {
                assert_eq!(operation, "load_gguf_architecture", "{unknown:?}");
                assert_eq!(reason, expected_reason, "{unknown:?}");
            },
            other => panic!("expected UnsupportedOperation for {unknown:?}, got {other:?}"),
        }
    }
}

#[test]
fn known_architectures_and_aliases_resolve_contract_constraints() {
    // Pin absolute literal constraint values on every major family & alias group
    // (never compare try_from_architecture to itself).
    let llama_cfg = GGUFConfig::from_gguf(&synthetic_model("llama")).expect("llama");
    assert_eq!(llama_cfg.architecture, "llama");
    assert_eq!(llama_cfg.constraints.norm_type, NormType::RmsNorm);
    assert_eq!(llama_cfg.constraints.activation, Activation::Silu);
    assert_eq!(
        llama_cfg.constraints.positional_encoding,
        PositionalEncoding::Rope
    );
    assert_eq!(llama_cfg.constraints.mlp_type, MlpType::SwiGlu);
    assert!(!llama_cfg.constraints.has_bias);
    assert!(!llama_cfg.constraints.has_qk_norm);
    assert!((llama_cfg.eps - 1e-5).abs() < 1e-12);

    for arch in ["qwen", "qwen2", "qwen2.5"] {
        let cfg = GGUFConfig::from_gguf(&synthetic_model(arch)).expect(arch);
        assert_eq!(cfg.architecture, arch);
        assert!(cfg.constraints.has_bias, "{arch} must have QKV bias");
        assert!((cfg.eps - 1e-6).abs() < 1e-12, "{arch} eps");
    }

    for arch in ["qwen3_moe", "qwen3moe", "qwen3_5moe"] {
        let cfg = GGUFConfig::from_gguf(&synthetic_model(arch)).expect(arch);
        assert!(cfg.constraints.has_qk_norm, "{arch} must have QK norm");
        assert!(cfg.constraints.is_moe, "{arch} must be MoE");
        assert!((cfg.eps - 1e-6).abs() < 1e-12, "{arch} eps");
    }

    for arch in ["qwen35", "qwen3_5"] {
        let cfg = GGUFConfig::from_gguf(&synthetic_model(arch)).expect(arch);
        assert_eq!(cfg.constraints.norm_type, NormType::RmsNorm);
        assert!(!cfg.constraints.has_bias);
        assert!((cfg.eps - 1e-6).abs() < 1e-12, "{arch} eps");
    }

    for arch in ["deepseek", "deepseek2"] {
        let cfg = GGUFConfig::from_gguf(&synthetic_model(arch)).expect(arch);
        assert_eq!(cfg.constraints.norm_type, NormType::RmsNorm);
        assert!((cfg.eps - 1e-6).abs() < 1e-12, "{arch} eps");
    }

    let falcon = GGUFConfig::from_gguf(&synthetic_model("falcon")).expect("falcon");
    assert_eq!(falcon.constraints.norm_type, NormType::LayerNorm);
    assert_eq!(
        falcon.constraints.positional_encoding,
        PositionalEncoding::Alibi
    );
    assert!(falcon.constraints.has_bias);

    let falcon7b = GGUFConfig::from_gguf(&synthetic_model("falcon-7b")).expect("falcon-7b");
    assert_eq!(falcon7b.constraints.norm_type, NormType::LayerNorm);
    assert_eq!(falcon7b.constraints.activation, Activation::Gelu);
    assert_eq!(falcon7b.constraints.mlp_type, MlpType::GeluMlp);
    assert!(falcon7b.constraints.has_bias);

    let stable = GGUFConfig::from_gguf(&synthetic_model("stable-lm")).expect("stable-lm");
    assert_eq!(stable.constraints.norm_type, NormType::LayerNorm);
    assert_eq!(stable.constraints.activation, Activation::Silu);
    assert_eq!(stable.constraints.mlp_type, MlpType::SwiGlu);
    assert!(stable.constraints.has_bias);

    let rwkv = GGUFConfig::from_gguf(&synthetic_model("rwkv")).expect("rwkv");
    assert_eq!(rwkv.constraints.norm_type, NormType::LayerNorm);
    assert_eq!(
        rwkv.constraints.positional_encoding,
        PositionalEncoding::None
    );
    assert!(!rwkv.constraints.has_bias);

    let gpt2 = GGUFConfig::from_gguf(&synthetic_model("gpt2")).expect("gpt2");
    assert_eq!(gpt2.constraints.norm_type, NormType::LayerNorm);
    assert!(gpt2.constraints.has_bias);
}

fn yaml_arch_section(text: &str) -> Vec<&str> {
    text.lines()
        .skip_while(|l| *l != "architectures:")
        .skip(1)
        .take_while(|l| l.starts_with(' ') || l.is_empty())
        .collect()
}

fn extract_yaml_arch_names(text: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut in_aliases = false;
    for line in yaml_arch_section(text) {
        if let Some(name) = line
            .strip_prefix("  ")
            .filter(|r| !r.starts_with(' '))
            .and_then(|r| r.strip_suffix(':'))
        {
            in_aliases = false;
            names.push(name.to_string());
        } else if line.trim() == "aliases:" {
            in_aliases = true;
        } else if in_aliases {
            match line.trim().strip_prefix("- ") {
                Some(a) => names.push(a.trim().trim_matches(['\'', '"']).to_string()),
                None => in_aliases = false,
            }
        }
    }
    names
}

#[test]
fn arch_registry_matches_arch_constraints_yaml_bidirectionally() {
    let yaml_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/arch-constraints-v1.yaml");
    assert!(
        yaml_path.exists(),
        "contracts/arch-constraints-v1.yaml must exist at {}",
        yaml_path.display()
    );
    let text = std::fs::read_to_string(&yaml_path).expect("read arch-constraints-v1.yaml");
    let yaml_names = extract_yaml_arch_names(&text);
    assert!(
        yaml_names.len() >= 28,
        "expected >= 28 architectures+aliases, got {}",
        yaml_names.len()
    );

    let yaml_count = yaml_names.len();
    let expected: BTreeSet<String> = yaml_names.into_iter().collect();
    assert_eq!(
        expected.len(),
        yaml_count,
        "contracts/arch-constraints-v1.yaml must not contain duplicate names/aliases"
    );
    let reg = crate::gguf::arch_registry::KNOWN_GGUF_ARCHS;
    let actual: BTreeSet<String> = reg.iter().map(|s| (*s).to_string()).collect();
    assert_eq!(
        actual.len(),
        reg.len(),
        "KNOWN_GGUF_ARCHS must not contain duplicate entries"
    );
    assert_eq!(
        actual, expected,
        "KNOWN_GGUF_ARCHS must strictly mirror contracts/arch-constraints-v1.yaml"
    );
}
