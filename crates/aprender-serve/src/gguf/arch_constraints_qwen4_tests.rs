use super::{Activation, ArchConstraints, MlpType, NormType, PositionalEncoding, WeightLayout};

mod fallback {
    use super::{Activation, ArchConstraints, MlpType, NormType, PositionalEncoding, WeightLayout};
    include!("arch_constraints_fallback.rs");

    pub(super) fn lookup(arch: &str) -> ArchConstraints {
        from_architecture_generated(arch)
    }
}

fn assert_constraints_eq(label: &str, lhs: ArchConstraints, rhs: ArchConstraints) {
    assert_eq!(lhs.norm_type, rhs.norm_type, "{label}: norm_type");
    assert_eq!(lhs.activation, rhs.activation, "{label}: activation");
    assert_eq!(
        lhs.positional_encoding, rhs.positional_encoding,
        "{label}: positional_encoding"
    );
    assert_eq!(lhs.mlp_type, rhs.mlp_type, "{label}: mlp_type");
    assert_eq!(
        lhs.weight_layout, rhs.weight_layout,
        "{label}: weight_layout"
    );
    assert_eq!(lhs.has_bias, rhs.has_bias, "{label}: has_bias");
    assert_eq!(
        lhs.tied_embeddings, rhs.tied_embeddings,
        "{label}: tied_embeddings"
    );
    assert_eq!(lhs.has_qk_norm, rhs.has_qk_norm, "{label}: has_qk_norm");
    assert_eq!(lhs.is_moe, rhs.is_moe, "{label}: is_moe");
    assert!(
        (lhs.default_eps - rhs.default_eps).abs() < 1e-12,
        "{label}: default_eps ({} vs {})",
        lhs.default_eps,
        rhs.default_eps
    );
}

fn yaml_arch_block(yaml: &str, name: &str) -> String {
    let header = format!("  {name}:");
    let mut in_arch_section = false;
    let mut in_block = false;
    let mut block = String::new();
    for line in yaml.lines() {
        if line == "architectures:" {
            in_arch_section = true;
            continue;
        }
        if !in_arch_section {
            continue;
        }
        if !line.starts_with(' ') && !line.is_empty() {
            break;
        }
        if line == header {
            in_block = true;
            continue;
        }
        if in_block {
            if line.starts_with("  ") && !line.starts_with("    ") {
                break;
            }
            block.push_str(line.trim());
            block.push('\n');
        }
    }
    block
}

fn yaml_field<'a>(block: &'a str, key: &str) -> Option<&'a str> {
    let prefix = format!("{key}:");
    block
        .lines()
        .find_map(|line| line.strip_prefix(&prefix).map(str::trim))
}

#[test]
fn qwen4_and_qwen4exp_arch_constraints_match_contract() {
    let q4 = ArchConstraints::from_architecture("qwen4");
    assert_eq!(q4.norm_type, NormType::RmsNorm);
    assert_eq!(q4.activation, Activation::Silu);
    assert_eq!(q4.positional_encoding, PositionalEncoding::Rope);
    assert_eq!(q4.mlp_type, MlpType::SwiGlu);
    assert_eq!(q4.weight_layout, WeightLayout::Linear);
    assert!(!q4.has_bias);
    assert!(!q4.tied_embeddings);
    assert!(q4.has_qk_norm);
    assert!(!q4.is_moe);
    assert!((q4.default_eps - 1e-6).abs() < 1e-12);

    for arch in ["qwen4exp", "qwen4_exp"] {
        let c = ArchConstraints::from_architecture(arch);
        assert_eq!(c.norm_type, NormType::RmsNorm, "{arch}");
        assert_eq!(c.activation, Activation::Silu, "{arch}");
        assert_eq!(c.positional_encoding, PositionalEncoding::Rope, "{arch}");
        assert_eq!(c.mlp_type, MlpType::SwiGlu, "{arch}");
        assert_eq!(c.weight_layout, WeightLayout::Linear, "{arch}");
        assert!(!c.has_bias, "{arch}");
        assert!(!c.tied_embeddings, "{arch}");
        assert!(c.has_qk_norm, "{arch}");
        assert!(c.is_moe, "{arch}");
        assert!((c.default_eps - 1e-6).abs() < 1e-12, "{arch}");
    }

    // Regression guard: existing architectures (e.g. deepseek2 eps=1e-6, llama eps=1e-5) unchanged.
    assert!((ArchConstraints::from_architecture("deepseek2").default_eps - 1e-6).abs() < 1e-12);
    assert!((ArchConstraints::from_architecture("llama").default_eps - 1e-5).abs() < 1e-12);
}

#[test]
fn qwen4_and_qwen4exp_yaml_agrees_with_fallback() {
    let yaml_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/arch-constraints-v1.yaml");
    let yaml = std::fs::read_to_string(&yaml_path).expect("read arch-constraints-v1.yaml");

    for (arch, yaml_key, expect_moe) in [
        ("qwen4", "qwen4", false),
        ("qwen4exp", "qwen4exp", true),
        ("qwen4_exp", "qwen4exp", true),
    ] {
        let generated = ArchConstraints::from_architecture(arch);
        let fb = fallback::lookup(arch);
        assert_constraints_eq(arch, generated, fb);

        let block = yaml_arch_block(&yaml, yaml_key);
        assert!(!block.is_empty(), "missing YAML block for {yaml_key}");
        assert_eq!(yaml_field(&block, "norm_type"), Some("RmsNorm"), "{arch}");
        assert_eq!(yaml_field(&block, "activation"), Some("Silu"), "{arch}");
        assert_eq!(
            yaml_field(&block, "positional_encoding"),
            Some("Rope"),
            "{arch}"
        );
        assert_eq!(yaml_field(&block, "mlp_type"), Some("SwiGlu"), "{arch}");
        assert_eq!(
            yaml_field(&block, "weight_layout"),
            Some("Linear"),
            "{arch}"
        );
        assert_eq!(yaml_field(&block, "has_bias"), Some("false"), "{arch}");
        assert_eq!(
            yaml_field(&block, "tied_embeddings"),
            Some("false"),
            "{arch}"
        );
        assert_eq!(yaml_field(&block, "has_qk_norm"), Some("true"), "{arch}");
        let yaml_moe = yaml_field(&block, "is_moe") == Some("true");
        assert_eq!(yaml_moe, expect_moe, "{arch}: yaml is_moe");
        assert_eq!(fb.is_moe, yaml_moe, "{arch}: fallback vs yaml is_moe");
        let yaml_eps: f32 = yaml_field(&block, "default_eps")
            .expect("default_eps")
            .parse()
            .expect("parse default_eps");
        assert!(
            (fb.default_eps - yaml_eps).abs() < 1e-12,
            "{arch}: fallback vs yaml default_eps"
        );
    }
}
