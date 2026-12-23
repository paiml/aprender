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
/// The metadata says what the source's config says, or, without a config, only
/// what the tensors show (#6532: it used to say Qwen2 for every source).
///
/// **PMAT-154 (P0 fix):** Now accepts an optional GGUF tokenizer and embeds it
/// into APR metadata via `insert_f32_tokenizer_metadata()`. Previously omitted,
/// producing APR files that failed inference with "Tokenizer encode failed".
fn save_model_tensors_q4k(
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    output: &Path,
    config: Option<&GgufModelConfig>,
    gguf_tokenizer: Option<&GgufTokenizer>,
) -> Result<()> {
    let mut metadata = match config {
        Some(config) => metadata_from_config(config)?,
        None => inferred_apr_metadata(tensors),
    };

    // PMAT-154: Embed tokenizer into APR metadata (Jidoka: APR files MUST be self-contained)
    if let Some(tok) = gguf_tokenizer {
        write::insert_f32_tokenizer_metadata(tok, &mut metadata.custom);
        eprintln!(
            "[PMAT-154] Embedded tokenizer ({} vocab, {} merges) into Q4K APR",
            tok.vocabulary.len(),
            tok.merges.len()
        );
    }
    metadata.param_count = param_count_of(tensors);

    write_q4k_apr(tensors, output, metadata)
}

fn param_count_of(tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>) -> u64 {
    tensors.values().map(|(data, _)| data.len() as u64).sum()
}

/// Write `tensors` as a Q4K APR under `metadata`.
fn write_q4k_apr(
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    output: &Path,
    mut metadata: AprV2Metadata,
) -> Result<()> {
    metadata.quantization = Some(QuantizationMetadata {
        quant_type: "q4_k".to_string(),
        bits: 4,
        block_size: Some(256),
        symmetric: false,
    });
    let mut writer = AprV2Writer::new(metadata);

    // Add tensors, selectively quantizing to Q4K
    // GH-202 FIX: Use quantize_q4_k_matrix for 2D tensors to ensure proper
    // row-aligned block layout. quantize_q4_k treats data as flat, which
    // produces wrong block boundaries when row width != multiple of 256.
    for (name, (data, shape)) in tensors {
        if should_quantize_tensor(name, shape, data.len()) {
            // GH-202 FIX: Use matrix-aware quantization for proper row padding
            let q4k_bytes = quantize_q4_k_matrix(data, shape);
            writer.add_q4k_raw_tensor(name, shape.clone(), q4k_bytes);
        } else {
            // Keep as F32
            writer.add_f32_tensor(name, shape.clone(), data);
        }
    }

    write_q4k_apr_file(writer, output)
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
    evolutionary_merge as evolutionary_merge_fn, EvolutionaryMergeConfig,
    EvolutionaryMergeResult,
};
// For tests

// Tests extracted to tests.rs (PMAT-197)
#[cfg(test)]
mod tests;
