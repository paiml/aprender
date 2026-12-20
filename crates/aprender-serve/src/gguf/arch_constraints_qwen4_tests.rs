use super::{Activation, ArchConstraints, MlpType, NormType, PositionalEncoding, WeightLayout};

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
