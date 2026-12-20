use super::{ArchConstraints, GGUFConfig};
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
        "UNKNOWN_FRONTIER_V99",
        "",
        "llama99",
        "qwen99",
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
fn known_architectures_including_qwen4_and_qwen4exp_are_accepted() {
    for known in [
        "llama",
        "LLAMA",
        "qwen2",
        "QWEN2",
        "qwen2moe",
        "qwen3",
        "qwen35",
        "qwen4",
        "qwen4exp",
        "qwen4_exp",
        "mistral",
        "gemma2",
        "deepseek2",
    ] {
        assert!(
            ArchConstraints::try_from_architecture(known).is_some(),
            "known architecture {known:?} must be accepted"
        );
        let model = synthetic_model(known);
        let cfg = GGUFConfig::from_gguf(&model)
            .unwrap_or_else(|e| panic!("known architecture {known:?} failed: {e}"));
        assert_eq!(cfg.architecture, known);
    }
    // Pin case-insensitive constraint lookup (kills passing un-lowercased arch to from_architecture).
    let upper_qwen2 = ArchConstraints::try_from_architecture("QWEN2").expect("QWEN2");
    assert!(
        upper_qwen2.has_bias,
        "QWEN2 must resolve to qwen2 constraints"
    );
    assert!((upper_qwen2.default_eps - 1e-6).abs() < 1e-12);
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

/// Architectures registered in `KNOWN_GGUF_ARCHS` beyond `contracts/arch-constraints-v1.yaml`
/// on `main` (e.g., pending `CCG-1.0` entries or GGUF export aliases like `qwen2moe`).
const EXTRA_REGISTERED_ARCHS: &[&str] = &[
    "bloom",
    "command-r",
    "gemma4",
    "qwen2moe",
    "qwen4",
    "qwen4_exp",
    "qwen4exp",
    "starcoder2",
];

#[test]
fn arch_registry_matches_arch_constraints_yaml_bidirectionally() {
    let yaml_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/arch-constraints-v1.yaml");
    if !yaml_path.exists() {
        return;
    }
    let text = std::fs::read_to_string(&yaml_path).expect("read arch-constraints-v1.yaml");
    let yaml_names = extract_yaml_arch_names(&text);
    assert!(
        yaml_names.len() >= 28,
        "expected >= 28 architectures+aliases, got {}",
        yaml_names.len()
    );

    let mut expected: BTreeSet<String> = yaml_names.into_iter().collect();
    for extra in EXTRA_REGISTERED_ARCHS {
        expected.insert((*extra).to_string());
    }

    let reg = crate::gguf::arch_registry::KNOWN_GGUF_ARCHS;
    let actual: BTreeSet<String> = reg.iter().map(|s| (*s).to_string()).collect();
    assert_eq!(
        actual.len(),
        reg.len(),
        "KNOWN_GGUF_ARCHS must not contain duplicate entries"
    );
    assert_eq!(
        actual, expected,
        "KNOWN_GGUF_ARCHS must match contracts/arch-constraints-v1.yaml + EXTRA_REGISTERED_ARCHS"
    );
}
