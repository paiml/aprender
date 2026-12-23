/// APR metadata as a source's model config states it (GGUF keys or `config.json`).
fn metadata_from_config(gguf_config: &GgufModelConfig) -> Result<AprV2Metadata> {
    // Build AprV2Metadata with GGUF config (not inferred from tensor shapes)
    let arch = gguf_config
        .architecture
        .as_deref()
        .and_then(crate::format::gguf::GgufReader::valid_architecture)
        .ok_or_else(|| AprenderError::FormatError {
            message: "Missing or invalid general.architecture in GGUF config: refusing silent fallback to 'qwen2'".to_string(),
        })?;
    let mut metadata = AprV2Metadata::new(arch);
    // Only a config.json carries `model_type`: the GGUF reader leaves it empty.
    let origin = gguf_config.hf_model_type.as_ref().map_or("gguf", |_| "safetensors");
    metadata.original_format = Some(origin.to_string());
    metadata.model_type = arch.to_string();
    // PMAT-113 FIX: Set architecture for chat template detection
    metadata.architecture = Some(arch.to_string());
    // PMAT-690 P0-K: propagate HF identity through the `apr convert` path
    // (distinct from the apr_import path; both are needed because they're
    // wired into different CLI entry points). When the source is a GGUF
    // file, `hf_architecture` is None here — the synthesizer in
    // write_model_config.rs covers GGUF round-trip. When the source is
    // SafeTensors with a sibling config.json, this path picks up the
    // `architectures[0]` extracted upstream by `load_model_config_from_json`.
    metadata.hf_architecture = gguf_config.hf_architecture.clone();
    metadata.hf_model_type = gguf_config.hf_model_type.clone();

    // Copy all GGUF config fields to APR metadata
    metadata.hidden_size = gguf_config.hidden_size;
    metadata.num_layers = gguf_config.num_layers;
    metadata.num_heads = gguf_config.num_heads;
    metadata.num_kv_heads = gguf_config.num_kv_heads;
    metadata.vocab_size = gguf_config.vocab_size;
    metadata.intermediate_size = gguf_config.intermediate_size;
    metadata.max_position_embeddings = gguf_config.max_position_embeddings;

    // F-REGR-231 FIX: These fields are CRITICAL for correct inference
    metadata.rope_theta = gguf_config.rope_theta;
    metadata.rope_type = gguf_config.rope_type;
    metadata.rms_norm_eps = gguf_config.rms_norm_eps;
    metadata.head_dim = gguf_config.head_dim;
    metadata.num_experts = gguf_config.num_experts;
    metadata.num_experts_per_tok = gguf_config.num_experts_per_tok;
    metadata.moe_intermediate_size = gguf_config.moe_intermediate_size;
    Ok(metadata)
}

/// Save model tensors to APR format with GGUF config AND tokenizer (PMAT-113 fix)
///
/// This extends `save_model_tensors_with_gguf_config` to also embed the tokenizer
/// vocabulary for standalone APR inference without sibling tokenizer.json files.
fn save_model_tensors_with_gguf_config_and_tokenizer(
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    output: &Path,
    _compression: Option<Compression>,
    gguf_config: &GgufModelConfig,
    tokenizer: Option<&GgufTokenizer>,
    quantize: Option<QuantizationType>,
) -> Result<()> {
    contract_pre_apr_tokenizer_embedding!();
    let mut metadata = metadata_from_config(gguf_config)?;

    // PMAT-113 FIX: Embed tokenizer vocabulary for standalone APR inference
    if let Some(tok) = tokenizer {
        if !tok.vocabulary.is_empty() {
            eprintln!(
                "[PMAT-113] Embedding {} vocabulary tokens into APR metadata",
                tok.vocabulary.len()
            );
            // Store vocabulary as JSON array in custom metadata
            let vocab_array: Vec<serde_json::Value> = tok
                .vocabulary
                .iter()
                .map(|s| serde_json::Value::String(s.clone()))
                .collect();
            metadata.custom.insert(
                "tokenizer.vocabulary".to_string(),
                serde_json::Value::Array(vocab_array),
            );
            metadata.custom.insert(
                "tokenizer.vocab_size".to_string(),
                serde_json::Value::Number(serde_json::Number::from(tok.vocabulary.len())),
            );
        }
        if let Some(ref model_type) = tok.model_type {
            metadata.custom.insert(
                "tokenizer.model".to_string(),
                serde_json::Value::String(model_type.clone()),
            );
        }
        if let Some(bos_id) = tok.bos_token_id {
            metadata.custom.insert(
                "tokenizer.bos_token_id".to_string(),
                serde_json::Value::Number(serde_json::Number::from(bos_id)),
            );
        }
        if let Some(eos_id) = tok.eos_token_id {
            metadata.custom.insert(
                "tokenizer.eos_token_id".to_string(),
                serde_json::Value::Number(serde_json::Number::from(eos_id)),
            );
        }
        // PMAT-171: Embed BPE merge rules for standalone APR encoding
        if !tok.merges.is_empty() {
            eprintln!(
                "[PMAT-171] Embedding {} BPE merge rules into APR metadata",
                tok.merges.len()
            );
            let merges_array: Vec<serde_json::Value> = tok
                .merges
                .iter()
                .map(|s| serde_json::Value::String(s.clone()))
                .collect();
            metadata.custom.insert(
                "tokenizer.merges".to_string(),
                serde_json::Value::Array(merges_array),
            );
        }
    }

    // GH-237: Create writer and add tensors with correct dtype dispatch
    let mut writer = AprV2Writer::new(metadata);
    for (name, (data, shape)) in tensors {
        add_tensor_with_quantization(&mut writer, name, shape, data, quantize);
    }

    // Write to file
    let apr_bytes = writer.write().map_err(|e| AprenderError::FormatError {
        message: format!("Failed to write APR format: {e}"),
    })?;

    fs::write(output, apr_bytes).map_err(|e| AprenderError::FormatError {
        message: format!("Failed to write output file: {e}"),
    })
}

