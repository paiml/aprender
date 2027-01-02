//! APR Write Functions
//! PMAT-197: Extracted from mod.rs

use crate::error::{AprenderError, Result};
use crate::format::converter_types::{ImportOptions, QuantizationType};
use crate::format::gguf::{GgufModelConfig, GgufRawTensor, GgufTokenizer};
use crate::serialization::safetensors::UserMetadata;
use provable_contracts_macros::requires;

// Import quantization functions from parent module
// GH-202 FIX: transpose functions removed - GGML data is already row-major
// NOTE: Local implementations until trueno-quant crate resolves cyclic dependency
// GH-370: quantize_q4_k replaced by quantize_q4_k_matrix (row-aligned blocks)
use crate::format::v2::{AprV2Metadata, AprV2Writer, TensorDType};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;

// GH-202 FIX: Removed transpose_f32_colmajor_to_rowmajor,
// transpose_f32_bytes_colmajor_to_rowmajor, transpose_f16_bytes_colmajor_to_rowmajor.
//
// These functions were based on a WRONG assumption that GGML stores data in
// Fortran-style column-major order. In reality, GGML data[i0 + i1*ne0] is
// C row-major with shape [ne1, ne0]. Only shape reversal is needed, not
// data transposition. The wrong transpose corrupted non-square tensors,
// causing 58-90% diff in GH-202 conversion fidelity tests.

// ============================================================================
// High-level API
// ============================================================================

/// Tensors as f32 values: name to (data, shape).
type F32Tensors = BTreeMap<String, (Vec<f32>, Vec<usize>)>;
/// `F32Tensors` that borrows every payload. The tied `lm_head` shares the embedding's.
type F32View<'a> = BTreeMap<&'a str, (&'a [f32], &'a [usize])>;
/// F16/BF16 bytes kept for passthrough: name to (bytes, shape, is_bf16).
type RawF16Tensors = BTreeMap<String, (Vec<u8>, Vec<usize>, bool)>;
/// `RawF16Tensors` that borrows every payload.
type RawF16View<'a> = BTreeMap<&'a str, (&'a [u8], &'a [usize], bool)>;

/// Add the tied `lm_head.weight` to an F32 tensor map (PMAT-100).
///
/// Returns the map, with a copy of the embedding as `lm_head.weight` when
/// [`tied_embedding_source`] finds one, and whether tied embeddings were detected.
/// The map is taken by value so that only the embedding is copied, never the
/// other tensors.
pub(crate) fn resolve_f32_tied_embeddings(mut tensors: F32Tensors) -> (F32Tensors, bool) {
    let (embed_name, has_tied) = tied_embedding_source(&tensors, &BTreeMap::new());
    let lm_head = embed_name.and_then(|name| tensors.get(name)).cloned();
    if let Some(entry) = lm_head {
        tensors.insert("lm_head.weight".to_string(), entry);
    }
    (tensors, has_tied)
}

/// Decide whether `lm_head.weight` must be taken from the embedding, over the f32 map
/// and the raw F16/BF16 passthrough map (#8542). Copies no tensor.
///
/// That is the case if lm_head.weight is missing OR all-zeros (tied weights).
/// GH-88: HuggingFace models with `tie_word_embeddings: true` store lm_head.weight as
/// all-zeros in SafeTensors since the runtime ties it to embed_tokens. We must detect
/// this and use the embedding data as lm_head for correct inference.
///
/// Returns the embedding tensor to use (`None`: keep the tensors as they are) and
/// whether tied embeddings were detected.
fn tied_embedding_source<'a>(
    tensors: &'a F32Tensors,
    f16_raw: &RawF16Tensors,
) -> (Option<&'a str>, bool) {
    let has_lm_head =
        f16_raw.contains_key("lm_head.weight") || tensors.contains_key("lm_head.weight");
    let is_zero = lm_head_is_zero(tensors, f16_raw);
    if has_lm_head && !is_zero {
        return (None, false);
    }

    let embed_name = tensors
        .keys()
        .map(String::as_str)
        .find(|k| is_embed_tensor_name(k));
    if let (Some(name), true) = (embed_name, is_zero) {
        eprintln!("[GH-88] lm_head.weight is all-zeros (tied embeddings) — replacing with {name}");
    }
    let has_tied = embed_name.is_some() || tensors.contains_key("lm_head.weight");
    (embed_name, has_tied)
}

/// GH-88: Detect degenerate lm_head (tied weights stored as near-zeros in SafeTensors).
/// A missing lm_head is not degenerate.
fn lm_head_is_zero(tensors: &F32Tensors, f16_raw: &RawF16Tensors) -> bool {
    // #8542: a raw F16/BF16 lm_head is judged on its bytes; its f32 entry is an empty
    // placeholder and must not read as "zero".
    if let Some((raw, _, _)) = f16_raw.get("lm_head.weight") {
        // Both +0.0 and -0.0 (sign bit 15) are degenerate, as the F32 path's `x == 0.0`.
        let zero_units = raw
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|c| matches!(u16::from_le_bytes([c[0], c[1]]), 0 | 0x8000))
            .count();
        return raw.is_empty() || zero_units * 1000 >= (raw.len() / 2) * 999;
    }
    tensors.get("lm_head.weight").is_some_and(|(data, _)| {
        let zero_count = data.iter().filter(|&&x| x == 0.0).count();
        data.is_empty() || zero_count * 1000 >= data.len() * 999
    })
}

/// Borrowed view of `tensors`, with `lm_head.weight` pointing at the tensor `embed_name`
/// when [`tied_embedding_source`] found one.
fn f32_view<'a>(tensors: &'a F32Tensors, embed_name: Option<&str>) -> F32View<'a> {
    let mut view: F32View<'a> = tensors
        .iter()
        .map(|(name, (data, shape))| (name.as_str(), (data.as_slice(), shape.as_slice())))
        .collect();
    let embed = embed_name.and_then(|name| view.get(name)).copied();
    if let Some(entry) = embed {
        view.insert("lm_head.weight", entry);
    }
    view
}

/// Insert tokenizer metadata into APR custom fields for F32 tensor import path.
/// GH-478: Made pub(super) for streaming import path access.
pub(super) fn insert_f32_tokenizer_metadata(
    tok: &GgufTokenizer,
    custom: &mut std::collections::HashMap<String, serde_json::Value>,
) {
    if !tok.vocabulary.is_empty() {
        insert_string_array(custom, "tokenizer.vocabulary", &tok.vocabulary);
        custom.insert(
            "tokenizer.vocab_size".to_string(),
            serde_json::Value::Number(serde_json::Number::from(tok.vocabulary.len())),
        );
    }
    if let Some(ref model_type) = tok.model_type {
        custom.insert(
            "tokenizer.model_type".to_string(),
            serde_json::Value::String(model_type.clone()),
        );
    }
    insert_common_tokenizer_fields(tok, custom);
    if let Some(ref arch) = tok.architecture {
        custom.insert(
            "tokenizer.architecture".to_string(),
            serde_json::Value::String(arch.clone()),
        );
    }
    if let Some(ref name) = tok.model_name {
        custom.insert(
            "tokenizer.model_name".to_string(),
            serde_json::Value::String(name.clone()),
        );
    }
    if !tok.merges.is_empty() {
        eprintln!(
            "[PMAT-221] Embedding {} BPE merge rules into APR metadata (SafeTensors path)",
            tok.merges.len()
        );
        insert_string_array(custom, "tokenizer.merges", &tok.merges);
    }
    // GH-366: Embed SentencePiece scores for Unigram models
    if !tok.scores.is_empty() {
        let scores_array: Vec<serde_json::Value> = tok
            .scores
            .iter()
            .filter_map(|&s| {
                serde_json::Number::from_f64(f64::from(s)).map(serde_json::Value::Number)
            })
            .collect();
        custom.insert(
            "tokenizer.scores".to_string(),
            serde_json::Value::Array(scores_array),
        );
        eprintln!(
            "[GH-366] Embedding {} SentencePiece scores into APR metadata",
            tok.scores.len()
        );
    }
}

/// #4418: carry the hybrid linear-attention hyperparameters (Qwen3.5) into APR
/// custom metadata so the GGUF exporter can write `qwen35.ssm.*`.
pub(super) fn insert_linear_attn_hparams(
    model_config: Option<&GgufModelConfig>,
    custom: &mut std::collections::HashMap<String, serde_json::Value>,
) {
    if let Some(h) = model_config.and_then(|c| c.linear_attn_hparams.as_ref()) {
        custom.insert(
            "linear_attn_hparams".to_string(),
            serde_json::Value::Object(h.clone()),
        );
    }
}

/// Build the custom metadata map for the F32 tensor import path.
///
/// Combines tensor shapes, user metadata, tied-embedding flags, and tokenizer data
/// into the `custom` field used by `AprV2Metadata`.
fn build_f32_custom_metadata(
    tensors: &F32View<'_>,
    user_metadata: &UserMetadata,
    has_tied_embeddings: bool,
    tokenizer: Option<&GgufTokenizer>,
) -> std::collections::HashMap<String, serde_json::Value> {
    // Build tensor_shapes map for metadata (used by `apr tensors` command)
    // ROSETTA-003: Store all tensors individually (no QKV fusion)
    let tensor_shapes: serde_json::Map<String, serde_json::Value> = tensors
        .iter()
        .map(|(name, (_, shape))| {
            let shape_array: Vec<serde_json::Value> = shape
                .iter()
                .map(|&dim| serde_json::Value::Number(serde_json::Number::from(dim as u64)))
                .collect();
            ((*name).to_string(), serde_json::Value::Array(shape_array))
        })
        .collect();

    let mut custom = std::collections::HashMap::new();
    custom.insert(
        "tensor_shapes".to_string(),
        serde_json::Value::Object(tensor_shapes),
    );

    // PMAT-223: Preserve user metadata from SafeTensors __metadata__ section
    if !user_metadata.is_empty() {
        let meta_obj: serde_json::Map<String, serde_json::Value> = user_metadata
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
            .collect();
        custom.insert(
            "source_metadata".to_string(),
            serde_json::Value::Object(meta_obj),
        );
    }

    // ROSETTA-003: Flag tied embeddings for round-trip export fidelity
    if has_tied_embeddings {
        custom.insert("tied_embeddings".to_string(), serde_json::Value::Bool(true));
    }

    // Add tokenizer data if available (CRITICAL for GGUF import)
    if let Some(tok) = tokenizer {
        insert_f32_tokenizer_metadata(tok, &mut custom);
    }

    custom
}

/// Add a single F32 tensor (or its F16/BF16 passthrough) to the APR writer.
///
/// GH-205 + GH-353: If the tensor exists in `f16_raw_tensors`, raw bytes are used
/// directly to avoid precision loss. Returns `true` if passthrough was used.
/// Dispatch quantization for a single tensor. Shared by both native F32 and
/// dequantized-F16 paths to avoid duplicating the match logic.
/// GH-439 (poka-yoke): Exhaustive match — no silent fallbacks.
/// Adding a new QuantizationType variant forces a compile error here.
fn dispatch_quantize(
    writer: &mut AprV2Writer,
    name: &str,
    data: &[f32],
    shape: Vec<usize>,
    quantize: Option<QuantizationType>,
) {
    let should_skip = super::should_skip_quantization(name, data.len());
    match quantize {
        Some(QuantizationType::Fp16) => {
            writer.add_f16_tensor(name, shape, data);
        }
        Some(QuantizationType::Int8) if !should_skip => {
            writer.add_q8_tensor(name, shape, data);
        }
        Some(QuantizationType::Int4) if !should_skip => {
            writer.add_q4_tensor(name, shape, data);
        }
        Some(QuantizationType::Q4K) if !should_skip && !super::is_embedding_tensor(name) => {
            // GH-370: Use matrix-aware quantization for proper row-aligned
            // block layout. quantize_q4_k treats data as flat 1D, which
            // produces wrong block boundaries when row width != multiple of 256.
            let q4k_bytes = super::quantize_q4_k_matrix_parallel(data, &shape);
            writer.add_q4k_raw_tensor(name, shape, q4k_bytes);
        }
        // Skip quantization: norms, biases, small tensors → store as F32
        Some(QuantizationType::Int8 | QuantizationType::Int4 | QuantizationType::Q4K) => {
            writer.add_f32_tensor(name, shape, data);
        }
        // No quantization requested → store as F32
        None => {
            writer.add_f32_tensor(name, shape, data);
        }
    }
}

/// Tensor name the tie logic treats as the token embedding.
fn is_embed_tensor_name(k: &str) -> bool {
    k.contains("embed_tokens.weight") || k == "token_embd.weight" || k == "wte.weight"
}

/// #8542: borrowed view of the raw F16/BF16 map, aligned with a tie decision made on
/// the f32 map. `tied` says whether an embedding replaced lm_head there.
///
/// A raw embed has an empty f32 placeholder, so a synthesized `lm_head` is an empty
/// placeholder too and the writer would emit it as a zero-byte tensor. In that case
/// the raw embed bytes become the raw `lm_head`. A raw `lm_head` left over from a
/// synthesis is dropped.
fn raw_f16_view(f16_raw: &RawF16Tensors, tied: bool) -> RawF16View<'_> {
    let mut view: RawF16View<'_> = f16_raw
        .iter()
        .map(|(name, (bytes, shape, is_bf16))| {
            let entry = (bytes.as_slice(), shape.as_slice(), *is_bf16);
            (name.as_str(), entry)
        })
        .collect();
    if !tied {
        // No embedding replaced lm_head: a raw lm_head is the real payload, keep it.
        return view;
    }
    let raw_embed = view
        .iter()
        .find(|(name, _)| is_embed_tensor_name(name))
        .map(|(_, embed)| *embed);
    match raw_embed {
        // Raw embed replaces lm_head: the raw embed bytes are the raw lm_head.
        Some(embed) => {
            view.insert("lm_head.weight", embed);
        }
        // F32 embed replaces lm_head: a raw lm_head is stale and would shadow it.
        None => {
            view.remove("lm_head.weight");
        }
    }
    view
}

/// Post-tie gate (#8542 class): every tensor the writer will emit must carry exactly
/// `prod(shape) * width` payload. A raw entry is checked as 2-byte units, an f32 entry
/// as elements. Runs after every tie step, since the tie can move payloads.
fn verify_post_tie_payloads(tensors: &F32View<'_>, f16_raw: &RawF16View<'_>) -> Result<()> {
    for (name, (data, shape)) in tensors {
        match f16_raw.get(*name) {
            Some((raw, raw_shape, _)) => {
                super::import::check_payload_len(name, raw.len(), raw_shape, 2)?;
            }
            None => {
                super::import::check_payload_len(name, data.len(), shape, 1)?;
            }
        }
    }
    Ok(())
}

fn add_f32_tensor_to_writer(
    writer: &mut AprV2Writer,
    name: &str,
    data: &[f32],
    shape: &[usize],
    f16_raw_tensors: &RawF16View<'_>,
    quantize: Option<QuantizationType>,
) -> bool {
    // GH-205 + GH-353: Check if we have raw F16/BF16 bytes for this tensor.
    // Only passthrough when no quantization (or Fp16) is requested.
    // When the user explicitly requests Int8/Int4/Q4K, dequantize F16→F32
    // and dispatch to the quantization routine.
    if let Some(&(raw_bytes, raw_shape, is_bf16)) = f16_raw_tensors.get(name) {
        if matches!(quantize, None | Some(QuantizationType::Fp16)) {
            let dtype = if is_bf16 {
                TensorDType::BF16
            } else {
                TensorDType::F16
            };
            writer.add_tensor(name, dtype, raw_shape.to_vec(), raw_bytes.to_vec());
            return true;
        }
        // Dequantize F16/BF16 → F32 so quantization can proceed.
        // The loader stored an empty placeholder in `data` for passthrough tensors,
        // so we reconstruct F32 values from the raw bytes here.
        let f32_data: Vec<f32> = raw_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                if is_bf16 {
                    f32::from_bits((bits as u32) << 16)
                } else {
                    crate::format::gguf::f16_to_f32(bits)
                }
            })
            .collect();
        dispatch_quantize(writer, name, &f32_data, raw_shape.to_vec(), quantize);
        return false;
    }

    dispatch_quantize(writer, name, data, shape.to_vec(), quantize);
    false
}

/// Serialize an `AprV2Writer` and write the resulting bytes to a file.
fn flush_writer_to_file(mut writer: AprV2Writer, output: &Path) -> Result<()> {
    let bytes = writer.write().map_err(|e| AprenderError::FormatError {
        message: format!("Failed to serialize APR format: {e}"),
    })?;

    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).map_err(|e| AprenderError::FormatError {
            message: format!("Failed to create output directory: {e}"),
        })?;
    }
    let mut file = fs::File::create(output).map_err(|e| AprenderError::FormatError {
        message: format!("Failed to create output file: {e}"),
    })?;

    file.write_all(&bytes)
        .map_err(|e| AprenderError::FormatError {
            message: format!("Failed to write APR file: {e}"),
        })?;

    Ok(())
}

/// Write tensors to native APR format
///
/// PMAT-223: `user_metadata` preserves arbitrary user metadata from SafeTensors `__metadata__`
/// section through the conversion pipeline. Stored under `"source_metadata"` in APR custom field.
///
/// GH-205 + GH-353: `f16_raw_tensors` contains raw F16/BF16 bytes for passthrough.
/// When a tensor appears in both `tensors` and `f16_raw_tensors`, the raw bytes are
/// preferred to avoid precision loss and save memory (no F32 conversion needed).
/// Provable precondition: tensors must be non-empty for a valid APR file.
#[requires(!tensors.is_empty())]
pub(crate) fn write_apr_file(
    tensors: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    f16_raw_tensors: &BTreeMap<String, (Vec<u8>, Vec<usize>, bool)>,
    output: &Path,
    options: &ImportOptions,
    tokenizer: Option<&GgufTokenizer>,
    model_config: Option<&GgufModelConfig>,
    user_metadata: &UserMetadata,
) -> Result<()> {
    // PMAT-100: Handle tied embeddings (common in Qwen, LLaMA, etc.)
    // The views borrow every payload, so a tied model is not copied before it is written.
    let (embed_name, has_tied_embeddings) = tied_embedding_source(tensors, f16_raw_tensors);
    let tensors_with_lm_head = f32_view(tensors, embed_name);
    let f16_with_lm_head = raw_f16_view(f16_raw_tensors, embed_name.is_some());
    verify_post_tie_payloads(&tensors_with_lm_head, &f16_with_lm_head)?;

    // GH-353: Use shape product for F16 passthrough tensors (empty data placeholder).
    // Previously used data.len() which returns 0 for F16 passthrough placeholders.
    let param_count: u64 = tensors_with_lm_head
        .values()
        .map(|(data, shape)| {
            if data.is_empty() && !shape.is_empty() {
                shape.iter().product::<usize>() as u64
            } else {
                data.len() as u64
            }
        })
        .sum();

    let mut custom = build_f32_custom_metadata(
        &tensors_with_lm_head,
        user_metadata,
        has_tied_embeddings,
        tokenizer,
    );
    insert_linear_attn_hparams(model_config, &mut custom);

    // Extract transformer config from model_config (CRITICAL for inference)
    let metadata = AprV2Metadata {
        model_type: format!("{:?}", options.architecture),
        name: Some(
            output
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string(),
        ),
        param_count,
        custom,
        // Transformer config (CRITICAL for realizar inference)
        architecture: model_config.and_then(|c| c.architecture.clone()),
        // PMAT-690 P0-K: HF identity fields. Stamped from config.json's
        // `architectures[0]` (class name) and `model_type` (family slug) so
        // downstream `apr pretrain --init` propagates the source arch
        // into the trained checkpoint's metadata. Closes the upstream
        // metadata gap that masqueraded as the §81-§83 packaging cascade.
        hf_architecture: model_config.and_then(|c| c.hf_architecture.clone()),
        hf_model_type: model_config.and_then(|c| c.hf_model_type.clone()),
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
        ..Default::default()
    };

    // Create APR writer and add tensors
    // ROSETTA-003: Write all tensors individually (no QKV fusion).
    // Q, K, V are stored as separate tensors. Fusion happens at runtime in realizar.
    let mut writer = AprV2Writer::new(metadata);

    let mut f16_passthrough_count = 0usize;
    for (name, (data, shape)) in &tensors_with_lm_head {
        if add_f32_tensor_to_writer(
            &mut writer,
            name,
            data,
            shape,
            &f16_with_lm_head,
            options.quantize,
        ) {
            f16_passthrough_count += 1;
        }
    }

    if f16_passthrough_count > 0 {
        eprintln!(
            "[GH-205] F16 passthrough: {} tensors written as raw F16 (no precision loss)",
            f16_passthrough_count
        );
    }

    flush_writer_to_file(writer, output)
}

/// Borrowed view of raw GGUF tensors by name.
type GgufRawView<'a> = BTreeMap<&'a str, &'a GgufRawTensor>;

/// Borrowed view of `tensors` as they are.
fn gguf_raw_view(tensors: &BTreeMap<String, GgufRawTensor>) -> GgufRawView<'_> {
    tensors.iter().map(|(name, t)| (name.as_str(), t)).collect()
}

/// Resolve tied embeddings by synthesizing lm_head.weight from embed_tokens.weight
/// when the model doesn't have an output/lm_head weight (GH-202).
///
/// Returns a view of the tensors, in which a synthesized lm_head.weight shares the
/// embedding's payload, and whether tied embeddings were detected. Copies no tensor.
fn resolve_tied_embeddings(tensors: &BTreeMap<String, GgufRawTensor>) -> (GgufRawView<'_>, bool) {
    let mut view = gguf_raw_view(tensors);
    if view.contains_key("lm_head.weight") || view.contains_key("output.weight") {
        return (view, false);
    }

    let embed = tensors.iter().find(|(name, _)| is_embed_tensor_name(name));
    let Some((embed_name, embed_tensor)) = embed else {
        return (view, false);
    };
    eprintln!(
        "[GH-202] Synthesizing lm_head.weight from {} (tied embeddings)",
        embed_name
    );
    view.insert("lm_head.weight", embed_tensor);
    (view, true)
}

/// Insert common tokenizer fields shared by both import paths.
fn insert_common_tokenizer_fields(
    tok: &GgufTokenizer,
    custom: &mut std::collections::HashMap<String, serde_json::Value>,
) {
    if let Some(bos) = tok.bos_token_id {
        custom.insert(
            "tokenizer.bos_token_id".to_string(),
            serde_json::Value::Number(serde_json::Number::from(bos)),
        );
    }
    if let Some(eos) = tok.eos_token_id {
        custom.insert(
            "tokenizer.eos_token_id".to_string(),
            serde_json::Value::Number(serde_json::Number::from(eos)),
        );
    }
    // GH-277: Store pre-tokenizer type for GGUF export round-trip
    if let Some(ref pre) = tok.pre_type {
        custom.insert(
            "tokenizer.pre_type".to_string(),
            serde_json::Value::String(pre.clone()),
        );
    }
}

/// Store string array as JSON in custom metadata.
fn insert_string_array(
    custom: &mut std::collections::HashMap<String, serde_json::Value>,
    key: &str,
    values: &[String],
) {
    let arr: Vec<serde_json::Value> = values
        .iter()
        .map(|s| serde_json::Value::String(s.clone()))
        .collect();
    custom.insert(key.to_string(), serde_json::Value::Array(arr));
}

/// Insert tokenizer metadata into the custom metadata map (PMAT-171).
pub(super) fn insert_tokenizer_metadata(
    tok: &GgufTokenizer,
    custom: &mut std::collections::HashMap<String, serde_json::Value>,
) {
    if !tok.vocabulary.is_empty() {
        insert_string_array(custom, "tokenizer.vocabulary", &tok.vocabulary);
        custom.insert(
            "tokenizer.vocab_size".to_string(),
            serde_json::Value::Number(serde_json::Number::from(tok.vocabulary.len())),
        );
    }
    if let Some(model_type) = &tok.model_type {
        custom.insert(
            "tokenizer.model".to_string(),
            serde_json::Value::String(model_type.clone()),
        );
    }
    insert_common_tokenizer_fields(tok, custom);
    if !tok.merges.is_empty() {
        eprintln!(
            "[GH-185] Embedding {} BPE merge rules into APR metadata",
            tok.merges.len()
        );
        insert_string_array(custom, "tokenizer.merges", &tok.merges);
    }
    // GH-366: Embed SentencePiece scores for Unigram models (GGUF path)
    if !tok.scores.is_empty() {
        let scores_array: Vec<serde_json::Value> = tok
            .scores
            .iter()
            .filter_map(|&s| {
                serde_json::Number::from_f64(f64::from(s)).map(serde_json::Value::Number)
            })
            .collect();
        custom.insert(
            "tokenizer.scores".to_string(),
            serde_json::Value::Array(scores_array),
        );
        eprintln!(
            "[GH-366] Embedding {} SentencePiece scores into APR metadata (GGUF path)",
            tok.scores.len()
        );
    }
    // GH-253: Store additional tokenizer metadata for GGUF export round-trip
    insert_gh253_tokenizer_fields(tok, custom);
}

/// GH-253: Store extended tokenizer metadata for GGUF round-trip.
fn insert_gh253_tokenizer_fields(
    tok: &GgufTokenizer,
    custom: &mut std::collections::HashMap<String, serde_json::Value>,
) {
    if !tok.token_type.is_empty() {
        let type_array: Vec<serde_json::Value> = tok
            .token_type
            .iter()
            .map(|&t| serde_json::Value::Number(serde_json::Number::from(t)))
            .collect();
        custom.insert(
            "tokenizer.token_type".to_string(),
            serde_json::Value::Array(type_array),
        );
    }
    if let Some(pad_id) = tok.padding_token_id {
        custom.insert(
            "tokenizer.padding_token_id".to_string(),
            serde_json::Value::Number(serde_json::Number::from(pad_id)),
        );
    }
    if let Some(add_bos) = tok.add_bos_token {
        custom.insert(
            "tokenizer.add_bos_token".to_string(),
            serde_json::Value::Bool(add_bos),
        );
    }
    if let Some(ref tmpl) = tok.chat_template {
        custom.insert(
            "tokenizer.chat_template".to_string(),
            serde_json::Value::String(tmpl.clone()),
        );
    }
}

include!("write_model_config.rs");
include!("write_tests_tied_embeddings.rs");
