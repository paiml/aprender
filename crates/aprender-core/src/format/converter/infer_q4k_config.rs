/// Update inferred config from a single tensor's name and shape.
fn infer_q4k_single_tensor(cfg: &mut InferredQ4kConfig, name: &str, shape: &[usize]) {
    // Infer hidden_size from norm weights (1D tensor of hidden_dim)
    if name.contains("input_layernorm.weight") && shape.len() == 1 {
        cfg.hidden_size = Some(shape[0]);
    }
    // Infer vocab_size from embedding [vocab_size, hidden_dim]
    if name.contains("embed_tokens.weight") && shape.len() == 2 {
        cfg.vocab_size = Some(shape[0]);
        if cfg.hidden_size.is_none() {
            cfg.hidden_size = Some(shape[1]);
        }
    }
    // Count layers
    if let Some(idx) = name.strip_prefix("model.layers.") {
        if let Some(layer_num) = idx.split('.').next().and_then(|s| s.parse::<usize>().ok()) {
            cfg.num_layers = Some(
                cfg.num_layers
                    .map_or(layer_num + 1, |n| n.max(layer_num + 1)),
            );
        }
    }
    // Never guess num_heads or num_kv_heads from shape[0] / 64:
    // head_dim varies across architectures (e.g. 64 vs 128) and must come from config.
    // Infer intermediate_size from gate_proj [intermediate, hidden]
    if name.contains("gate_proj.weight") && shape.len() == 2 {
        cfg.intermediate_size = Some(shape[0]);
    }
}

/// The metadata of an .apr file. Its tensors stay on disk, unless the file cannot be mapped.
fn apr_file_metadata(path: &Path) -> Option<AprV2Metadata> {
    let parse = |bytes: &[u8]| {
        let reader = crate::format::v2::AprV2ReaderRef::from_bytes(bytes).ok()?;
        Some(reader.metadata().clone())
    };
    match crate::bundle::MappedFile::open(path) {
        Ok(file) => parse(file.as_slice()),
        Err(_) => parse(&fs::read(path).ok()?),
    }
}

const ATTENTION_CONTAINS_PATTERNS: &[&str] = &[
    "q_proj.weight",
    "k_proj.weight",
    "qkv_proj.weight",
    "query_key_value.weight",
    "c_attn.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_qkv.weight",
];

const ATTENTION_SUFFIX_PATTERNS: &[&str] = &[
    ".query.weight",
    ".attention.self.key.weight",
    ".self_attn.key.weight",
    ".attn.key.weight",
    ".qkv.weight",
    ".wqkv.weight",
];

fn has_attention_tensors(tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>) -> bool {
    tensors.keys().any(|n| {
        ATTENTION_CONTAINS_PATTERNS.iter().any(|p| n.contains(p))
            || ATTENTION_SUFFIX_PATTERNS.iter().any(|s| n.ends_with(s))
    })
}

fn require_stated_num_heads(
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    num_heads: Option<usize>,
) -> Result<()> {
    if has_attention_tensors(tensors) && matches!(num_heads, None | Some(0)) {
        return Err(AprenderError::FormatError {
            message: "APR export requires stated non-zero num_heads in model config: place a config.json with num_attention_heads beside the file"
                .to_string(),
        });
    }
    Ok(())
}

fn write_converted_output(
    input_path: &Path,
    output_path: &Path,
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    options: &ConvertOptions,
    gguf_config: Option<&GgufModelConfig>,
    gguf_tokenizer: Option<&GgufTokenizer>,
) -> Result<()> {
    let writes_apr = options.quantize == Some(QuantizationType::Q4K)
        || output_path.extension().and_then(|e| e.to_str()) == Some("apr");
    let is_apr_in = matches!(
        crate::format::rosetta::FormatType::from_magic(input_path),
        Ok(crate::format::rosetta::FormatType::Apr)
    );
    if writes_apr && is_apr_in {
        if let Some(meta) = apr_file_metadata(input_path) {
            let stated_cfg =
                crate::format::converter::import::load_stated_config_from_json(input_path);
            return write_apr_from_source(
                tensors,
                output_path,
                meta,
                stated_cfg.as_ref(),
                options.quantize,
                gguf_tokenizer,
            );
        }
    }
    if options.quantize == Some(QuantizationType::Q4K) {
        return save_model_tensors_q4k(tensors, output_path, gguf_config, gguf_tokenizer);
    }
    if writes_apr {
        require_stated_num_heads(tensors, gguf_config.and_then(|c| c.num_heads))?;
    }
    save_output(
        tensors,
        output_path,
        options.compress,
        gguf_config,
        gguf_tokenizer,
        options.quantize,
    )
}

fn overlay_config_onto_metadata(metadata: &mut AprV2Metadata, cfg: &GgufModelConfig) {
    if let Some(ref arch) = cfg.architecture {
        metadata.architecture = Some(arch.clone());
        metadata.model_type = arch.clone();
    }
    macro_rules! take_some {
        ($field:ident) => {
            if cfg.$field.is_some() {
                metadata.$field = cfg.$field.clone();
            }
        };
    }
    take_some!(hf_architecture);
    take_some!(hf_model_type);
    take_some!(hidden_size);
    take_some!(num_layers);
    let prev_num_heads = metadata.num_heads;
    take_some!(num_heads);
    if cfg.num_kv_heads.is_some() {
        metadata.num_kv_heads = cfg.num_kv_heads;
    } else if let Some(stated_h) = cfg.num_heads {
        if prev_num_heads != Some(stated_h) {
            metadata.num_kv_heads = Some(stated_h);
        }
    }
    take_some!(vocab_size);
    take_some!(intermediate_size);
    take_some!(max_position_embeddings);
    take_some!(rope_theta);
    take_some!(rope_type);
    take_some!(rms_norm_eps);
    take_some!(head_dim);
    take_some!(num_experts);
    take_some!(num_experts_per_tok);
    take_some!(moe_intermediate_size);
}

fn write_apr_from_source(
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    output: &Path,
    mut metadata: AprV2Metadata,
    gguf_config: Option<&GgufModelConfig>,
    quantize: Option<QuantizationType>,
    gguf_tokenizer: Option<&GgufTokenizer>,
) -> Result<()> {
    metadata.canonicalize_hf_aliases();
    if let Some(cfg) = gguf_config {
        overlay_config_onto_metadata(&mut metadata, cfg);
    }
    metadata.total_size = 0;
    metadata.param_count = tensors.values().map(|(d, _)| d.len() as u64).sum();
    if !metadata.custom.contains_key("tokenizer.vocabulary") {
        if let Some(tok) = gguf_tokenizer {
            write::insert_f32_tokenizer_metadata(tok, &mut metadata.custom);
        }
    }
    if quantize == Some(QuantizationType::Q4K) {
        metadata.quantization = Some(QuantizationMetadata {
            quant_type: "q4_k".to_string(),
            bits: 4,
            block_size: Some(256),
            symmetric: false,
        });
        return write_q4k_tensors_with_metadata(tensors, output, metadata);
    }
    require_stated_num_heads(tensors, metadata.num_heads)?;
    metadata.quantization = None;
    let mut writer = AprV2Writer::new(metadata);
    for (name, (data, shape)) in tensors {
        add_tensor_with_quantization(&mut writer, name, shape, data, quantize);
    }
    write_q4k_apr_file(writer, output)
}

fn is_embed_table_name(name: &str) -> bool {
    name.contains("embed_tokens.weight")
        || name == "token_embd.weight"
        || name == "wte.weight"
        || name.ends_with(".wte.weight")
        || name.contains("tok_embeddings.weight")
}

fn should_quantize_embedding_q8(name: &str, shape: &[usize], data_len: usize) -> bool {
    shape.len() == 2 && data_len > 0 && is_embed_table_name(name)
}

fn is_tied_lm_head(
    name: &str,
    data: &[f32],
    shape: &[usize],
    embed: Option<&(Vec<f32>, Vec<usize>)>,
) -> bool {
    (name == "lm_head.weight" || name == "output.weight")
        && embed.is_some_and(|(e_data, e_shape)| {
            shape == e_shape && (data.is_empty() || data == e_data)
        })
}

fn write_q4k_tensors_with_metadata(
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    output: &Path,
    mut metadata: AprV2Metadata,
) -> Result<()> {
    require_stated_num_heads(tensors, metadata.num_heads)?;
    let embed = tensors
        .iter()
        .find(|(k, _)| is_embed_table_name(k))
        .map(|(_, v)| v);
    if tensors
        .iter()
        .any(|(name, (data, shape))| is_tied_lm_head(name, data, shape, embed))
    {
        metadata
            .custom
            .insert("tied_embeddings".to_string(), serde_json::Value::Bool(true));
    }
    let mut writer = AprV2Writer::new(metadata);
    for (name, (data, shape)) in tensors {
        if should_quantize_tensor(name, shape, data.len()) {
            let q4k_bytes = quantize_q4_k_matrix_parallel(data, shape);
            writer.add_q4k_raw_tensor(name, shape.clone(), q4k_bytes);
        } else if is_tied_lm_head(name, data, shape, embed) {
            writer.add_tensor(
                name,
                crate::format::v2::TensorDType::F32,
                shape.clone(),
                Vec::new(),
            );
        } else if should_quantize_embedding_q8(name, shape, data.len()) {
            writer.add_q8_tensor(name, shape.clone(), data);
        } else {
            writer.add_f32_tensor(name, shape.clone(), data);
        }
    }
    write_q4k_apr_file(writer, output)
}

/// Build APR v2 metadata for a Q4K-quantized model.
///
/// Uses explicit `model_config` when provided and falls back only to tensor-derivable
/// dimensions in `cfg`; never fabricates Qwen2 architecture, RoPE, norm, or head defaults.
fn build_q4k_metadata(
    cfg: &InferredQ4kConfig,
    model_config: Option<&GgufModelConfig>,
    param_count: u64,
) -> AprV2Metadata {
    let arch = model_config.and_then(|c| c.architecture.clone());
    AprV2Metadata {
        model_type: arch.clone().unwrap_or_else(|| "unknown".to_string()),
        name: Some("Quantized Model".to_string()),
        description: Some("Q4K quantized model".to_string()),
        author: None,
        license: None,
        data_source: None,
        data_license: None,
        version: Some("1.0.0".to_string()),
        source: None,
        original_format: Some("safetensors".to_string()),
        created_at: None,
        total_size: 0,
        param_count,
        quantization: Some(QuantizationMetadata {
            quant_type: "q4_k".to_string(),
            bits: 4,
            block_size: Some(256),
            symmetric: false,
        }),
        sharding: None,
        chat_template: None,
        chat_format: None,
        special_tokens: None,
        architecture: arch,
        hf_architecture: model_config.and_then(|c| c.hf_architecture.clone()),
        hf_model_type: model_config.and_then(|c| c.hf_model_type.clone()),
        hidden_size: model_config.and_then(|c| c.hidden_size).or(cfg.hidden_size),
        num_layers: model_config.and_then(|c| c.num_layers).or(cfg.num_layers),
        num_heads: model_config.and_then(|c| c.num_heads).or(cfg.num_heads),
        num_kv_heads: model_config
            .and_then(|c| c.num_kv_heads)
            .or(cfg.num_kv_heads),
        vocab_size: model_config.and_then(|c| c.vocab_size).or(cfg.vocab_size),
        intermediate_size: model_config
            .and_then(|c| c.intermediate_size)
            .or(cfg.intermediate_size),
        max_position_embeddings: model_config.and_then(|c| c.max_position_embeddings),
        rope_theta: model_config.and_then(|c| c.rope_theta),
        rope_type: model_config.and_then(|c| c.rope_type),
        rms_norm_eps: model_config.and_then(|c| c.rms_norm_eps),
        head_dim: model_config.and_then(|c| c.head_dim),
        num_experts: model_config.and_then(|c| c.num_experts),
        num_experts_per_tok: model_config.and_then(|c| c.num_experts_per_tok),
        moe_intermediate_size: model_config.and_then(|c| c.moe_intermediate_size),
        custom: std::collections::HashMap::new(),
    }
}

/// Determine whether a tensor should be quantized to Q4K.
///
/// Returns `true` for large (>= 256 elements) multi-dimensional weight tensors,
/// excluding biases, norms, scales, and embeddings which are kept as F32.
fn should_quantize_tensor(name: &str, shape: &[usize], data_len: usize) -> bool {
    shape.len() >= 2
        && data_len >= 256 // Minimum size for Q4K (one super-block)
        && !name.contains("bias")
        && !name.contains("norm")
        && !name.contains("scale")
        && !name.contains("embed") // Keep embeddings as F32 for now
        && !name.contains("embd") // GGUF token_embd / per_layer_token_embd
        && !name.contains("wte") // GPT-style embeddings
        && !name.contains("lm_head")
        && name != "output.weight"
}

/// Serialize APR writer output and write the resulting bytes to a file.
fn write_q4k_apr_file(mut writer: AprV2Writer, output: &Path) -> Result<()> {
    use std::io::Write as IoWrite;

    let bytes = writer.write().map_err(|e| AprenderError::FormatError {
        message: format!("Failed to serialize APR format: {e}"),
    })?;

    let mut file = fs::File::create(output).map_err(|e| AprenderError::FormatError {
        message: format!("Failed to create output file: {e}"),
    })?;

    file.write_all(&bytes)
        .map_err(|e| AprenderError::FormatError {
            message: format!("Failed to write APR file: {e}"),
        })
}

/// Save model tensors with Q4K quantization in APR format
///
/// Selectively quantizes large weight tensors while keeping biases and norms as F32.
/// Uses APR format with proper Q4K dtype for GPU-accelerated inference.
///
/// **PMAT-154 (P0 fix):** Now accepts an optional GGUF tokenizer and embeds it
/// into APR metadata via `insert_f32_tokenizer_metadata()`. Previously omitted,
/// producing APR files that failed inference with "Tokenizer encode failed".
fn save_model_tensors_q4k(
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    output: &Path,
    model_config: Option<&GgufModelConfig>,
    gguf_tokenizer: Option<&GgufTokenizer>,
) -> Result<()> {
    let cfg = infer_q4k_config(tensors);
    let param_count: u64 = tensors.values().map(|(data, _)| data.len() as u64).sum();
    let mut metadata = build_q4k_metadata(&cfg, model_config, param_count);

    // PMAT-154: Embed tokenizer into APR metadata (Jidoka: APR files MUST be self-contained)
    if let Some(tok) = gguf_tokenizer {
        write::insert_f32_tokenizer_metadata(tok, &mut metadata.custom);
        eprintln!(
            "[PMAT-154] Embedded tokenizer ({} vocab, {} merges) into Q4K APR",
            tok.vocabulary.len(),
            tok.merges.len()
        );
    }

    write_q4k_tensors_with_metadata(tensors, output, metadata)
}

// ============================================================================

// Write functions extracted to write.rs (PMAT-197)
mod write;
pub(crate) use write::{resolve_f32_tied_embeddings, write_apr_file, write_apr_file_raw};

// Import pipeline extracted to import.rs (PMAT-197)
mod import;
pub use import::apr_import;

// Export functionality extracted to export.rs (PMAT-197)
mod export;
pub use export::{apr_export, ExportFormat, ExportOptions, ExportReport};

// Qwen3.5 hybrid GGUF export (#4418)
mod qwen35_gguf;

// Merge functionality extracted to merge.rs (PMAT-197)
mod merge;
pub use merge::{apr_merge, MergeOptions, MergeReport, MergeStrategy};

// Evolutionary merge optimization (GH-444)
pub mod evolutionary_merge;
pub use evolutionary_merge::{
    evolutionary_merge as evolutionary_merge_fn, EvolutionaryMergeConfig, EvolutionaryMergeResult,
};
// For tests

// Tests extracted to tests.rs (PMAT-197)
#[cfg(test)]
mod tests;
