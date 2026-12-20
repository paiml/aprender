use super::{GGUFConfig, NormType, ValidatedModelConfig};
use crate::apr::MappedAprModel;
use crate::error::RealizarError;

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
    assert_eq!(q2.config().rope_theta.to_bits(), 1_000_000.0_f32.to_bits());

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
