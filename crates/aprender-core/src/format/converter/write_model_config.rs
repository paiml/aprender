/// Synthesize a HuggingFace class name (e.g., "Qwen2ForCausalLM") from a
/// GGUF/family slug (e.g., "qwen2"). PMAT-690 P0-K: GGUF source has no
/// `architectures[0]`, but downstream `apr export`/llama-cli expects one.
/// Uses the standard HF naming convention: capitalize-family + "ForCausalLM".
fn synthesize_hf_architecture_from_family(family: &str) -> String {
    // Special-case a handful of families whose HF class name diverges from
    // simple capitalize-family + "ForCausalLM". Add entries here as we
    // encounter divergences.
    let class_root = match family {
        "qwen2" | "qwen2.5" | "qwen" => "Qwen2",
        "qwen3" | "qwen3_5" | "qwen3.5" => "Qwen3",
        "llama" => "Llama",
        "mistral" => "Mistral",
        "phi" => "Phi",
        "phi3" => "Phi3",
        "phi4" => "Phi4",
        "gemma" => "Gemma",
        "gemma2" => "Gemma2",
        _ => {
            // Default: capitalize first letter
            return format!(
                "{}{}ForCausalLM",
                family
                    .chars()
                    .next()
                    .map(|c| c.to_uppercase().to_string())
                    .unwrap_or_default(),
                &family[family.chars().next().map(|c| c.len_utf8()).unwrap_or(0)..]
            );
        }
    };
    format!("{class_root}ForCausalLM")
}

#[cfg(test)]
mod synthesize_arch_tests {
    use super::synthesize_hf_architecture_from_family;

    #[test]
    fn known_families_map_to_canonical_class_names() {
        // PMAT-690 P0-K invariant: GGUF families round-trip to the canonical
        // HF class names that llama.cpp / transformers / our exporters expect.
        assert_eq!(
            synthesize_hf_architecture_from_family("qwen2"),
            "Qwen2ForCausalLM"
        );
        assert_eq!(
            synthesize_hf_architecture_from_family("qwen2.5"),
            "Qwen2ForCausalLM"
        );
        assert_eq!(
            synthesize_hf_architecture_from_family("llama"),
            "LlamaForCausalLM"
        );
        assert_eq!(
            synthesize_hf_architecture_from_family("mistral"),
            "MistralForCausalLM"
        );
        assert_eq!(
            synthesize_hf_architecture_from_family("gemma2"),
            "Gemma2ForCausalLM"
        );
    }

    #[test]
    fn unknown_family_capitalizes_first_letter() {
        assert_eq!(
            synthesize_hf_architecture_from_family("falcon"),
            "FalconForCausalLM"
        );
    }
}

/// Insert a usize metadata field if present.
fn insert_usize_meta(
    custom: &mut std::collections::HashMap<String, serde_json::Value>,
    key: &str,
    value: Option<usize>,
) {
    if let Some(v) = value {
        custom.insert(
            key.to_string(),
            serde_json::Value::Number(serde_json::Number::from(v)),
        );
    }
}

/// Insert model config metadata into the custom metadata map.
pub(super) fn insert_model_config_metadata(
    cfg: &GgufModelConfig,
    custom: &mut std::collections::HashMap<String, serde_json::Value>,
) {
    if let Some(arch) = &cfg.architecture {
        custom.insert(
            "model.architecture".to_string(),
            serde_json::Value::String(arch.clone()),
        );
    }
    insert_usize_meta(custom, "model.hidden_size", cfg.hidden_size);
    insert_usize_meta(custom, "model.num_layers", cfg.num_layers);
    insert_usize_meta(custom, "model.num_heads", cfg.num_heads);
    insert_usize_meta(custom, "model.num_kv_heads", cfg.num_kv_heads);
    insert_usize_meta(custom, "model.vocab_size", cfg.vocab_size);
    insert_usize_meta(custom, "model.intermediate_size", cfg.intermediate_size);
    insert_usize_meta(
        custom,
        "model.max_position_embeddings",
        cfg.max_position_embeddings,
    );
    if let Some(rope_theta) = cfg.rope_theta {
        custom.insert(
            "model.rope_theta".to_string(),
            serde_json::Value::Number(
                serde_json::Number::from_f64(f64::from(rope_theta))
                    .unwrap_or_else(|| serde_json::Number::from(10000u64)),
            ),
        );
    }
    if let Some(rms_eps) = cfg.rms_norm_eps {
        custom.insert(
            "model.rms_norm_eps".to_string(),
            serde_json::Value::Number(
                serde_json::Number::from_f64(f64::from(rms_eps))
                    .unwrap_or_else(|| serde_json::Number::from(0u64)),
            ),
        );
    }
    // PMAT-114: Write rope_type for correct RoPE style
    insert_usize_meta(custom, "model.rope_type", cfg.rope_type.map(|v| v as usize));
}

/// Map GGUF dtype code to APR `TensorDType`, or return an error for unsupported formats.
///
/// Supported passthrough: F32 (0), F16 (1), Q4_K (12), Q6_K (14), BF16 (30).
/// All other dtypes fail with a clear error directing users to `apr convert`.
fn map_gguf_dtype(dtype: u32, tensor_name: &str) -> Result<TensorDType> {
    match dtype {
        0 => Ok(TensorDType::F32),
        1 => Ok(TensorDType::F16),
        // APR-EMBED-001 EG-6: elementwise like F16, so the bytes pass through.
        30 => Ok(TensorDType::BF16),
        12 => Ok(TensorDType::Q4K),
        14 => Ok(TensorDType::Q6K),
        2 | 3 | 6 | 8 | 13 => {
            // GH-439 (poka-yoke): Explicit variant matching — no inner wildcard.
            let (dtype_name, suggestion) = match dtype {
                2 => ("Q4_0", "q4_k"),
                3 => ("Q4_1", "q4_k"),
                6 => ("Q5_0", "q6_k"),
                8 => ("Q8_0", "q6_k"),
                13 => ("Q5_K", "q6_k"),
                _ => unreachable!("outer arm guarantees dtype is 2|3|6|8|13"),
            };
            Err(AprenderError::FormatError {
                message: format!(
                    "GGUF tensor '{tensor_name}' uses {dtype_name} quantization which APR cannot \
                     represent exactly. Import requires exact format preservation. \
                     Use `apr convert --quantize {suggestion}` to convert to a supported format."
                ),
            })
        }
        7 | 9 => Err(AprenderError::FormatError {
            message: format!(
                "GGUF dtype {dtype} (Q5_1/Q8_1) for tensor '{tensor_name}' not yet supported. \
                 Cannot store raw bytes - would violate LAYOUT-002 mandate."
            ),
        }),
        _ => Err(AprenderError::FormatError {
            message: format!(
                "Unsupported GGUF dtype {dtype} for tensor '{tensor_name}'. \
                 Cannot store raw bytes - would violate LAYOUT-002 mandate."
            ),
        }),
    }
}

/// Write APR file from raw quantized GGUF tensors (preserves Q4_K/Q6_K exactly)
///
/// PMAT-103: This function preserves the original GGUF quantization format,
/// ensuring format parity with Ollama/llama.cpp. No dequantization occurs.
///
/// CONTRACT: apr_tokenizer_embedding (model-format-conversion-v1.yaml)
///   - APR files MUST embed tokenizer when tokenizer is available
///   - Metadata MUST include architecture config when model_config is available
///
/// CONTRACT: architecture_config_invariants (apr-architecture-schema-v1.yaml)
///   - hidden_size, num_layers, num_heads, vocab_size must be present
// CONTRACT L5: apr_tokenizer_embedding (model-format-conversion-v1.yaml, PMAT-154 P0)
// CONTRACT L5: architecture_config_invariants (apr-architecture-schema-v1.yaml, PMAT-490)
#[provable_contracts_macros::requires(!tensors.is_empty())]
#[provable_contracts_macros::requires(tokenizer.is_some())]
#[provable_contracts_macros::requires(
    model_config.map_or(false, |c| c.hidden_size.is_some() && c.num_layers.is_some() && c.num_heads.is_some() && c.vocab_size.is_some())
)]
pub(crate) fn write_apr_file_raw(
    tensors: &BTreeMap<String, GgufRawTensor>,
    output: &Path,
    _options: &ImportOptions,
    tokenizer: Option<&GgufTokenizer>,
    model_config: Option<&GgufModelConfig>,
    gguf_kv: Option<&BTreeMap<String, crate::format::gguf::GgufValue>>,
) -> Result<()> {
    // GH-202: Handle tied embeddings (common in Qwen2.5, LLaMA, etc.).
    // APR-EMBED-001 EG-6b: a file recorded for verbatim GGUF export keeps
    // exactly the source tensors, so no lm_head is synthesized.
    let (tensors, has_tied_embeddings) = match gguf_kv {
        Some(_) => (std::borrow::Cow::Borrowed(tensors), false),
        None => resolve_tied_embeddings(tensors),
    };

    // Calculate total parameter count (approximate - based on shapes)
    let param_count: u64 = tensors
        .values()
        .map(|t| t.shape.iter().product::<usize>() as u64)
        .sum();

    // Build tensor_shapes map for metadata
    // GH-351 FIX: Shapes are already in APR [rows, cols] format after
    // enforce_import_contract() — do NOT reverse again (was double-reversing).
    let tensor_shapes: serde_json::Map<String, serde_json::Value> = tensors
        .iter()
        .map(|(name, tensor)| {
            let shape_array: Vec<serde_json::Value> = tensor
                .shape
                .iter()
                .map(|&dim| serde_json::Value::Number(serde_json::Number::from(dim as u64)))
                .collect();
            (name.clone(), serde_json::Value::Array(shape_array))
        })
        .collect();

    // Create metadata
    let mut custom = std::collections::HashMap::new();
    custom.insert(
        "tensor_shapes".to_string(),
        serde_json::Value::Object(tensor_shapes),
    );

    // Add tokenizer data if available (PMAT-171)
    if let Some(tok) = tokenizer {
        insert_tokenizer_metadata(tok, &mut custom);
    }

    // Add model config if available
    if let Some(cfg) = model_config {
        insert_model_config_metadata(cfg, &mut custom);
    }

    // APR-EMBED-001 EG-6b: the typed source header, for verbatim GGUF export
    if let Some(kv) = gguf_kv {
        crate::format::converter::export::insert_gguf_kv_metadata(kv, &mut custom);
    }

    // ROSETTA-003: Record tied embeddings for round-trip export fidelity
    if has_tied_embeddings {
        custom.insert("tied_embeddings".to_string(), serde_json::Value::Bool(true));
    }

    // Build metadata using correct AprV2Metadata structure
    let arch = model_config
        .and_then(|c| c.architecture.as_deref())
        .and_then(crate::format::gguf::GgufReader::valid_architecture)
        .ok_or_else(|| AprenderError::FormatError {
            message: "Missing or invalid general.architecture in GGUF model config: refusing silent fallback to 'qwen2'".to_string(),
        })?;
    let metadata = AprV2Metadata {
        model_type: arch.to_string(),
        name: model_config.and_then(|c| c.architecture.clone()),
        description: Some("GGUF Q4_K model imported with native quantization".to_string()),
        author: None,
        license: None,
        data_source: None,
        data_license: None,
        version: Some("1.0.0".to_string()),
        source: None,
        original_format: Some("gguf".to_string()),
        created_at: None,
        total_size: 0, // Will be calculated from tensor data
        param_count,
        quantization: None, // Q4_K stored as raw dtype, not quantization metadata
        sharding: None,
        // GH-253: Propagate chat_template from tokenizer for GGUF round-trip
        chat_template: tokenizer.and_then(|t| t.chat_template.clone()),
        chat_format: None,
        special_tokens: None,
        architecture: model_config.and_then(|c| c.architecture.clone()),
        // PMAT-690 P0-K: GGUF→APR (raw Q4K) path. GGUF source has no
        // `architectures[0]`, but downstream tools expect a class name to
        // round-trip — synthesize from the family slug via the standard
        // HF naming convention (qwen2 → Qwen2ForCausalLM, llama → LlamaForCausalLM).
        hf_architecture: model_config
            .and_then(|c| c.architecture.clone())
            .map(|family| synthesize_hf_architecture_from_family(&family)),
        hf_model_type: model_config.and_then(|c| c.architecture.clone()),
        hidden_size: model_config.and_then(|c| c.hidden_size),
        num_layers: model_config.and_then(|c| c.num_layers),
        num_heads: model_config.and_then(|c| c.num_heads),
        num_kv_heads: model_config.and_then(|c| c.num_kv_heads),
        vocab_size: model_config.and_then(|c| c.vocab_size),
        intermediate_size: model_config.and_then(|c| c.intermediate_size),
        max_position_embeddings: model_config.and_then(|c| c.max_position_embeddings),
        rope_theta: model_config.and_then(|c| c.rope_theta),
        rope_type: model_config.and_then(|c| c.rope_type),
        rms_norm_eps: model_config.and_then(|c| c.rms_norm_eps),
        head_dim: model_config.and_then(|c| c.head_dim),
        num_experts: model_config.and_then(|c| c.num_experts),
        num_experts_per_tok: model_config.and_then(|c| c.num_experts_per_tok),
        moe_intermediate_size: model_config.and_then(|c| c.moe_intermediate_size),
        custom,
    };

    // PMAT-490: Metadata completeness is enforced by #[requires] contract above.
    // Compiler verifies tokenizer + model_config are present at all call sites.

    // Create APR writer
    let mut writer = AprV2Writer::new(metadata);

    // GH-202/GH-208: Add tensors with native quantization format.
    // Shape is ALREADY in APR format after enforce_import_contract().
    // GGML data layout is row-major when shape is reversed — no transpose needed.
    for (name, tensor) in tensors.iter() {
        let apr_dtype = map_gguf_dtype(tensor.dtype, name)?;
        writer.add_tensor(name, apr_dtype, tensor.shape.clone(), tensor.data.clone());
    }

    // Write to file
    let bytes = writer.write().map_err(|e| AprenderError::FormatError {
        message: format!("Failed to serialize APR format: {e}"),
    })?;

    let mut file = fs::File::create(output).map_err(|e| AprenderError::FormatError {
        message: format!("Failed to create output file: {e}"),
    })?;

    file.write_all(&bytes)
        .map_err(|e| AprenderError::FormatError {
            message: format!("Failed to write APR file: {e}"),
        })?;

    Ok(())
}
