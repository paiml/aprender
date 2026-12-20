use super::{
    Activation, ArchConstraints, GGUFConfig, MlpType, NormType, PositionalEncoding, WeightLayout,
};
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
        "\tllama",
        "llama\t",
        "\nllama",
        "llama\n",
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

fn assert_family(
    arch: &str,
    norm: NormType,
    act: Activation,
    pos: PositionalEncoding,
    mlp: MlpType,
    has_bias: bool,
    eps: f32,
) -> GGUFConfig {
    let cfg = GGUFConfig::from_gguf(&synthetic_model(arch)).expect(arch);
    assert_eq!(cfg.architecture, arch);
    assert_eq!(cfg.constraints.norm_type, norm, "{arch} norm_type");
    assert_eq!(cfg.constraints.activation, act, "{arch} activation");
    assert_eq!(cfg.constraints.positional_encoding, pos, "{arch} pos_enc");
    assert_eq!(cfg.constraints.mlp_type, mlp, "{arch} mlp_type");
    assert_eq!(cfg.constraints.has_bias, has_bias, "{arch} has_bias");
    assert_eq!(
        cfg.eps.to_bits(),
        eps.to_bits(),
        "{arch} eps={} expected {eps}",
        cfg.eps
    );
    cfg
}

#[test]
fn known_architectures_and_aliases_resolve_contract_constraints() {
    // Pin absolute literal constraint values (norm, activation, pos_enc, mlp, has_bias, eps)
    // across every major family & alias group from contracts/arch-constraints-v1.yaml.
    for arch in [
        "llama",
        "mistral",
        "yi",
        "yi-coder",
        "granite",
        "granite-code",
        "olmo",
        "olmo2",
    ] {
        let cfg = assert_family(
            arch,
            NormType::RmsNorm,
            Activation::Silu,
            PositionalEncoding::Rope,
            MlpType::SwiGlu,
            false,
            1e-5,
        );
        assert!(!cfg.constraints.has_qk_norm, "{arch} has_qk_norm");
    }

    for arch in ["gemma", "gemma2"] {
        assert_family(
            arch,
            NormType::RmsNorm,
            Activation::Gelu,
            PositionalEncoding::Rope,
            MlpType::GatedMlp,
            false,
            1e-6,
        );
    }

    for arch in ["qwen", "qwen2", "qwen2.5"] {
        assert_family(
            arch,
            NormType::RmsNorm,
            Activation::Silu,
            PositionalEncoding::Rope,
            MlpType::SwiGlu,
            true,
            1e-6,
        );
    }

    for arch in ["qwen3_moe", "qwen3moe", "qwen3_5moe"] {
        let cfg = assert_family(
            arch,
            NormType::RmsNorm,
            Activation::Silu,
            PositionalEncoding::Rope,
            MlpType::SwiGlu,
            false,
            1e-6,
        );
        assert!(cfg.constraints.has_qk_norm, "{arch} must have QK norm");
        assert!(cfg.constraints.is_moe, "{arch} must be MoE");
    }

    for arch in ["qwen35", "qwen3_5", "deepseek", "deepseek2"] {
        assert_family(
            arch,
            NormType::RmsNorm,
            Activation::Silu,
            PositionalEncoding::Rope,
            MlpType::SwiGlu,
            false,
            1e-6,
        );
    }

    assert_family(
        "falcon",
        NormType::LayerNorm,
        Activation::Gelu,
        PositionalEncoding::Alibi,
        MlpType::GeluMlp,
        true,
        1e-5,
    );
    assert_family(
        "falcon-7b",
        NormType::LayerNorm,
        Activation::Gelu,
        PositionalEncoding::Rope,
        MlpType::GeluMlp,
        true,
        1e-5,
    );
    assert_family(
        "stable-lm",
        NormType::LayerNorm,
        Activation::Silu,
        PositionalEncoding::Rope,
        MlpType::SwiGlu,
        true,
        1e-5,
    );
    assert_family(
        "rwkv",
        NormType::LayerNorm,
        Activation::Gelu,
        PositionalEncoding::None,
        MlpType::GeluMlp,
        false,
        1e-5,
    );
    assert_family(
        "gpt2",
        NormType::LayerNorm,
        Activation::Gelu,
        PositionalEncoding::Absolute,
        MlpType::GeluMlp,
        true,
        1e-5,
    );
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

fn parse_norm(s: &str) -> NormType {
    match s {
        "LayerNorm" => NormType::LayerNorm,
        "RmsNorm" => NormType::RmsNorm,
        other => panic!("unknown norm_type in YAML: {other:?}"),
    }
}

fn parse_act(s: &str) -> Activation {
    match s {
        "Gelu" => Activation::Gelu,
        "Silu" => Activation::Silu,
        other => panic!("unknown activation in YAML: {other:?}"),
    }
}

fn parse_pos(s: &str) -> PositionalEncoding {
    match s {
        "Absolute" => PositionalEncoding::Absolute,
        "Rope" => PositionalEncoding::Rope,
        "Alibi" => PositionalEncoding::Alibi,
        "None" => PositionalEncoding::None,
        "Relative" => PositionalEncoding::Relative,
        other => panic!("unknown positional_encoding in YAML: {other:?}"),
    }
}

fn parse_mlp(s: &str) -> MlpType {
    match s {
        "GeluMlp" => MlpType::GeluMlp,
        "SwiGlu" => MlpType::SwiGlu,
        "GatedMlp" => MlpType::GatedMlp,
        other => panic!("unknown mlp_type in YAML: {other:?}"),
    }
}

fn parse_layout(s: &str) -> WeightLayout {
    match s {
        "Linear" => WeightLayout::Linear,
        "Conv1D" => WeightLayout::Conv1D,
        other => panic!("unknown weight_layout in YAML: {other:?}"),
    }
}

struct YamlArchRow {
    names: Vec<String>,
    fields: HashMap<String, String>,
}

fn apply_yaml_row_line(rows: &mut Vec<YamlArchRow>, in_aliases: &mut bool, line: &str) {
    if let Some(name) = line
        .strip_prefix("  ")
        .filter(|r| !r.starts_with(' '))
        .and_then(|r| r.strip_suffix(':'))
    {
        *in_aliases = false;
        rows.push(YamlArchRow {
            names: vec![name.to_string()],
            fields: HashMap::new(),
        });
        return;
    }
    let Some(cur) = rows.last_mut() else {
        return;
    };
    let trimmed = line.trim();
    if trimmed == "aliases:" {
        *in_aliases = true;
    } else if *in_aliases && trimmed.starts_with("- ") {
        let alias = trimmed[2..].trim().trim_matches(['\'', '"']).to_string();
        cur.names.push(alias);
    } else if let Some((k, v)) = trimmed.split_once(':') {
        *in_aliases = false;
        cur.fields
            .insert(k.trim().to_string(), v.trim().to_string());
    }
}

fn parse_yaml_arch_rows(text: &str) -> Vec<YamlArchRow> {
    let mut rows = Vec::new();
    let mut in_aliases = false;
    for line in yaml_arch_section(text) {
        apply_yaml_row_line(&mut rows, &mut in_aliases, line);
    }
    rows
}

fn assert_row_matches(name: &str, f: &HashMap<String, String>) {
    let c = ArchConstraints::try_from_architecture(name)
        .unwrap_or_else(|| panic!("KNOWN_GGUF_ARCHS entry {name:?} returned None"));
    let cfg = GGUFConfig::from_gguf(&synthetic_model(name))
        .unwrap_or_else(|e| panic!("from_gguf failed for {name:?}: {e}"));
    assert_eq!(cfg.architecture, name);
    assert_eq!(c.norm_type, parse_norm(&f["norm_type"]), "{name} norm");
    assert_eq!(c.activation, parse_act(&f["activation"]), "{name} act");
    assert_eq!(
        c.positional_encoding,
        parse_pos(&f["positional_encoding"]),
        "{name} pos"
    );
    assert_eq!(c.mlp_type, parse_mlp(&f["mlp_type"]), "{name} mlp");
    assert_eq!(
        c.weight_layout,
        parse_layout(&f["weight_layout"]),
        "{name} layout"
    );
    assert_eq!(c.has_bias, f["has_bias"] == "true", "{name} has_bias");
    assert_eq!(
        c.tied_embeddings,
        f["tied_embeddings"] == "true",
        "{name} tied_embeddings"
    );
    assert_eq!(
        c.has_qk_norm,
        f["has_qk_norm"] == "true",
        "{name} has_qk_norm"
    );
    let expect_moe = f.get("is_moe").is_some_and(|v| v == "true");
    assert_eq!(c.is_moe, expect_moe, "{name} is_moe");
    let expect_eps: f32 = f["default_eps"].parse().expect("parse default_eps");
    assert_eq!(
        c.default_eps.to_bits(),
        expect_eps.to_bits(),
        "{name} default_eps"
    );
    assert_eq!(cfg.eps.to_bits(), expect_eps.to_bits(), "{name} cfg.eps");
}

#[test]
fn every_registered_arch_and_alias_matches_all_ten_yaml_constraint_fields() {
    let yaml_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/arch-constraints-v1.yaml");
    assert!(yaml_path.exists(), "missing {}", yaml_path.display());
    let text = std::fs::read_to_string(&yaml_path).expect("read arch-constraints-v1.yaml");
    let rows = parse_yaml_arch_rows(&text);
    let mut checked = 0usize;
    for row in &rows {
        for name in &row.names {
            assert_row_matches(name, &row.fields);
            checked += 1;
        }
    }
    assert_eq!(
        checked,
        crate::gguf::arch_registry::KNOWN_GGUF_ARCHS.len(),
        "every KNOWN_GGUF_ARCHS entry must be verified against YAML"
    );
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
