use super::super::import::load_model_config_from_json;

// ============================================================================
// should_skip_quantization tests (GH-237)
// ============================================================================

#[test]
fn test_should_skip_quantization_embedding_gh219() {
    // GH-88: Embeddings are NO LONGER skipped. GGUF files quantize them,
    // and realizar's GPU kernel requires Q4K weight tensors.
    assert!(!should_skip_quantization("model.embed_tokens.weight", 100_000));
    assert!(!should_skip_quantization("token_embd.weight", 100_000));
    assert!(!should_skip_quantization("wte.weight", 100_000));
    assert!(!should_skip_quantization("wpe.weight", 100_000));
    assert!(!should_skip_quantization("word_embeddings.weight", 100_000));
    assert!(!should_skip_quantization("position_embedding.weight", 100_000));
}

#[test]
fn test_should_skip_quantization_lm_head_gh219() {
    // GH-88: lm_head is NO LONGER skipped — same rationale as embeddings.
    assert!(!should_skip_quantization("lm_head.weight", 100_000));
    assert!(!should_skip_quantization("output.weight", 100_000));
}

#[test]
fn test_should_skip_quantization_bias_gh219() {
    assert!(should_skip_quantization("model.layers.0.self_attn.q_proj.bias", 4096));
    assert!(should_skip_quantization("model.layers.0.mlp.gate_proj.bias", 4096));
}

#[test]
fn test_should_skip_quantization_norm_gh219() {
    assert!(should_skip_quantization("model.layers.0.input_layernorm.weight", 4096));
    assert!(should_skip_quantization("model.layers.0.post_attention_layernorm.weight", 4096));
    assert!(should_skip_quantization("blk.0.attn_norm.weight", 4096));
    assert!(should_skip_quantization("layer_norm.weight", 4096));
    assert!(should_skip_quantization("model.norm.weight", 4096));
}

#[test]
fn test_should_skip_quantization_small_tensor_gh219() {
    // Tensors with <1024 elements should be skipped
    assert!(should_skip_quantization("model.layers.0.self_attn.q_proj.weight", 1023));
    assert!(should_skip_quantization("some_weight", 100));
    assert!(should_skip_quantization("small_tensor", 0));
}

#[test]
fn test_should_skip_quantization_normal_weight_gh219() {
    // Normal weight tensors >= 1024 elements should NOT be skipped
    assert!(!should_skip_quantization(
        "model.layers.0.self_attn.q_proj.weight",
        4096 * 4096
    ));
    assert!(!should_skip_quantization(
        "model.layers.0.mlp.gate_proj.weight",
        4096 * 11008
    ));
    assert!(!should_skip_quantization(
        "model.layers.0.self_attn.o_proj.weight",
        1024
    ));
}

// ============================================================================
// AprConverter builder pattern tests
// ============================================================================

#[test]
fn test_apr_converter_new_defaults_gh219() {
    let converter = AprConverter::new();
    let debug = format!("{:?}", converter);
    assert!(debug.contains("Auto"));
    assert!(debug.contains("Strict"));
}

#[test]
fn test_apr_converter_default_gh219() {
    let converter = AprConverter::default();
    let debug = format!("{:?}", converter);
    assert!(debug.contains("Auto"));
}

#[test]
fn test_apr_converter_architecture_gh219() {
    let converter = AprConverter::new().architecture(Architecture::Llama);
    let debug = format!("{:?}", converter);
    assert!(debug.contains("Llama"));
}

#[test]
fn test_apr_converter_validate_gh219() {
    let converter = AprConverter::new().validate(ValidationConfig::Basic);
    let debug = format!("{:?}", converter);
    assert!(debug.contains("Basic"));
}

#[test]
fn test_apr_converter_quantize_gh219() {
    let converter = AprConverter::new().quantize(QuantizationType::Int8);
    let debug = format!("{:?}", converter);
    assert!(debug.contains("Int8"));
}

#[test]
fn test_apr_converter_compress_gh219() {
    let converter = AprConverter::new().compress(Compression::Lz4);
    let debug = format!("{:?}", converter);
    assert!(debug.contains("Lz4"));
}

#[test]
fn test_apr_converter_source_local_gh219() {
    let converter = AprConverter::new().source("/tmp/model.safetensors");
    assert!(converter.is_ok());
}

#[test]
fn test_apr_converter_source_hf_gh219() {
    let converter = AprConverter::new().source("hf://Qwen/Qwen2-0.5B");
    assert!(converter.is_ok());
}

#[test]
fn test_apr_converter_convert_no_source_gh219() {
    let result = AprConverter::new().convert();
    assert!(result.is_err());
    let err = result.unwrap_err().to_string();
    assert!(err.contains("No source specified"));
}

#[test]
fn test_apr_converter_convert_local_not_implemented_gh219() {
    let result = AprConverter::new()
        .source("/tmp/nonexistent.safetensors")
        .unwrap()
        .convert();
    assert!(result.is_err());
    let err = result.unwrap_err().to_string();
    assert!(err.contains("GH-80"));
}

#[test]
fn test_apr_converter_full_builder_chain_gh219() {
    let result = AprConverter::new()
        .architecture(Architecture::Qwen2)
        .validate(ValidationConfig::None)
        .quantize(QuantizationType::Q4K)
        .compress(Compression::ZstdDefault)
        .source("/tmp/model.safetensors")
        .unwrap()
        .convert();
    assert!(result.is_err()); // Not yet implemented
}

// ============================================================================
// ConvertOptions tests
// ============================================================================

#[test]
fn test_convert_options_partial_eq_gh219() {
    let opts1 = ConvertOptions {
        quantize: Some(QuantizationType::Int8),
        compress: None,
        validate: true,
    };
    let opts2 = opts1.clone();
    assert_eq!(opts1.quantize, opts2.quantize);
    assert_eq!(opts1.validate, opts2.validate);
}

// ============================================================================
// sanitize_hf_json tests (GH-268)
// ============================================================================

#[test]
fn test_sanitize_hf_json_infinity_gh268() {
    let input = r#"{"time_step_limit": [0.0, Infinity]}"#;
    let sanitized = sanitize_hf_json(input);
    assert_eq!(sanitized, r#"{"time_step_limit": [0.0, 1e308]}"#);
    // Verify it parses as valid JSON
    let parsed: serde_json::Value = serde_json::from_str(&sanitized).expect("should parse");
    assert_eq!(parsed["time_step_limit"][1].as_f64().expect("f64"), 1e308);
}

#[test]
fn test_sanitize_hf_json_negative_infinity_gh268() {
    let input = r#"{"min_value": -Infinity}"#;
    let sanitized = sanitize_hf_json(input);
    assert_eq!(sanitized, r#"{"min_value": -1e308}"#);
    let parsed: serde_json::Value = serde_json::from_str(&sanitized).expect("should parse");
    assert!(parsed["min_value"].as_f64().expect("f64") < -1e307);
}

#[test]
fn test_sanitize_hf_json_nan_gh268() {
    let input = r#"{"default_value": NaN}"#;
    let sanitized = sanitize_hf_json(input);
    assert_eq!(sanitized, r#"{"default_value": null}"#);
    let parsed: serde_json::Value = serde_json::from_str(&sanitized).expect("should parse");
    assert!(parsed["default_value"].is_null());
}

#[test]
fn test_sanitize_hf_json_multiple_values_gh268() {
    let input = r#"{"a": Infinity, "b": -Infinity, "c": NaN, "d": 42}"#;
    let sanitized = sanitize_hf_json(input);
    let parsed: serde_json::Value = serde_json::from_str(&sanitized).expect("should parse");
    assert_eq!(parsed["a"].as_f64().expect("f64"), 1e308);
    assert!(parsed["b"].as_f64().expect("f64") < -1e307);
    assert!(parsed["c"].is_null());
    assert_eq!(parsed["d"].as_i64().expect("i64"), 42);
}

#[test]
fn test_sanitize_hf_json_no_special_values_gh268() {
    let input = r#"{"hidden_size": 768, "num_layers": 12}"#;
    let sanitized = sanitize_hf_json(input);
    assert_eq!(sanitized, input); // No changes needed
}

#[test]
fn test_sanitize_hf_json_mamba2_config_gh268() {
    // Realistic Mamba2 config.json snippet
    let input = r#"{
  "model_type": "mamba2",
  "hidden_size": 768,
  "time_step_limit": [0.0, Infinity],
  "num_heads": 24
}"#;
    let sanitized = sanitize_hf_json(input);
    let parsed: serde_json::Value = serde_json::from_str(&sanitized).expect("should parse");
    assert_eq!(parsed["model_type"].as_str().expect("str"), "mamba2");
    assert_eq!(parsed["hidden_size"].as_u64().expect("u64"), 768);
    assert_eq!(parsed["time_step_limit"][1].as_f64().expect("f64"), 1e308);
    assert_eq!(parsed["num_heads"].as_u64().expect("u64"), 24);
}

// ============================================================================
// GH-265: Config.json key aliasing for legacy architectures
// ============================================================================


include!("pure_functions_config_gpt2.rs");
