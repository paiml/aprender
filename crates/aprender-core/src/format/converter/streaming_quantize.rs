// Streaming APR→Q4K quantization for large models (GH-434 / ALB-093).
//
// Avoids the ~3x file-size RAM requirement of the full-load path by iterating
// tensors via mmap + AprV2ReaderRef and emitting via AprV2StreamingWriter.
// Peak memory is bounded by the single largest dequantized tensor, not the
// whole model.
//
// Included via `include!()` into converter/mod.rs so it can use the module's
// private helpers (`should_quantize_tensor`, `validate_tensor_values`,
// `quantize_q4_k_matrix`).

use crate::format::v2::{AprV2ReaderRef, AprV2StreamingWriter};
// issue #2231: `get_tensor_as_f32` is the re-attached `AprV2DequantExt` method.
use crate::format::AprV2DequantExt;

/// Streaming threshold: inputs at or above this size take the streaming path.
///
/// Below 4 GiB the full-load path is faster (no mmap overhead, batching wins)
/// and every existing test depends on it. Above 4 GiB the full-load path
/// requires 12+ GiB RAM and starts to OOM on commodity boxes.
pub(crate) const STREAMING_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Stream-quantize an APR v2 input to a Q4K APR v2 output.
///
/// Peak memory ≈ (largest tensor as F32) + (Q4K output of that tensor). For a
/// 57 GiB F16 input with expert tensors ≤ 2 GiB F32, peak is ≤ ~2.5 GiB — down
/// from ~170 GiB for the full-load path.
///
/// # Arguments
/// * `input`  — APR v2 source (F16/F32/Q8 etc.)
/// * `output` — target APR v2 Q4K path
///
/// # Returns
/// Number of tensors written.
///
/// # Errors
/// Returns a `FormatError` if mmap, APR v2 parse, per-tensor dequantize, or
/// finalize fails.
pub(crate) fn streaming_quantize_apr_to_q4k(
    input: &Path,
    output: &Path,
    config: Option<&GgufModelConfig>,
) -> Result<usize> {
    use crate::bundle::MappedFile;

    let mapped = MappedFile::open(input).map_err(|e| AprenderError::FormatError {
        message: format!("mmap '{}' failed: {e}", input.display()),
    })?;

    #[cfg(unix)]
    {
        // Best effort — non-fatal if advise fails.
        let _ = mapped.advise_sequential();
    }

    let reader =
        AprV2ReaderRef::from_bytes(mapped.as_slice()).map_err(|e| AprenderError::FormatError {
            message: format!("APR v2 parse of '{}' failed: {e:?}", input.display()),
        })?;
    check_apr_tensor_sizes(&reader)?;

    let names: Vec<String> = reader
        .tensor_names()
        .iter()
        .map(|s| (*s).to_string())
        .collect();

    let param_count: u64 = names
        .iter()
        .filter_map(|n| reader.get_tensor(n))
        .map(|e| e.element_count() as u64)
        .sum();

    let mut metadata = build_streaming_q4k_metadata(reader.metadata(), param_count, config);
    let embed_name = names.iter().find(|n| is_embed_table_name(n)).cloned();
    let tied_lm_head_name = names
        .iter()
        .find(|name| {
            (*name == "lm_head.weight" || *name == "output.weight")
                && reader.get_tensor(name).is_some_and(|e| {
                    e.size == 0
                        || embed_name.as_deref().is_some_and(|en| {
                            reader.get_tensor(en).is_some_and(|ee| ee.shape == e.shape)
                                && reader.get_tensor_as_f32(name) == reader.get_tensor_as_f32(en)
                        })
                })
        })
        .cloned();
    if tied_lm_head_name.is_some() {
        metadata
            .custom
            .insert("tied_embeddings".to_string(), serde_json::Value::Bool(true));
    }

    let mut writer =
        AprV2StreamingWriter::new(metadata).map_err(|e| AprenderError::FormatError {
            message: format!("streaming writer init failed: {e:?}"),
        })?;

    for name in &names {
        let entry = reader
            .get_tensor(name)
            .ok_or_else(|| AprenderError::FormatError {
                message: format!("tensor '{name}' missing from index"),
            })?;
        let shape = entry.shape.clone();
        if tied_lm_head_name.as_deref() == Some(name.as_str()) {
            writer
                .add_tensor(
                    name.clone(),
                    crate::format::v2::TensorDType::F32,
                    shape,
                    &[],
                )
                .map_err(|e| AprenderError::FormatError {
                    message: format!("write tied placeholder '{name}' failed: {e:?}"),
                })?;
            continue;
        }

        // Dequantize to f32 (one tensor at a time — dropped before the next
        // iteration borrows new data).
        let f32_data =
            reader
                .get_tensor_as_f32(name)
                .ok_or_else(|| AprenderError::FormatError {
                    message: format!(
                        "failed to dequantize tensor '{name}' (dtype {:?})",
                        entry.dtype
                    ),
                })?;

        // Jidoka: validate before writing (catches upstream corruption).
        validate_tensor_values(name, &f32_data)?;

        if should_quantize_tensor(name, &shape, f32_data.len()) {
            let q4k_bytes = quantize_q4_k_matrix_parallel(&f32_data, &shape);
            drop(f32_data);
            writer
                .add_q4k_raw_tensor(name.clone(), shape, &q4k_bytes)
                .map_err(|e| AprenderError::FormatError {
                    message: format!("write q4k '{name}' failed: {e:?}"),
                })?;
        } else if should_quantize_embedding_q8(name, &shape, f32_data.len()) {
            writer
                .add_q8_tensor(name.clone(), shape, &f32_data)
                .map_err(|e| AprenderError::FormatError {
                    message: format!("write q8 '{name}' failed: {e:?}"),
                })?;
        } else {
            writer
                .add_f32_tensor(name.clone(), shape, &f32_data)
                .map_err(|e| AprenderError::FormatError {
                    message: format!("write f32 '{name}' failed: {e:?}"),
                })?;
        }
    }

    writer
        .finalize(output)
        .map_err(|e| AprenderError::FormatError {
            message: format!("finalize '{}' failed: {e:?}", output.display()),
        })?;

    Ok(names.len())
}

/// Build Q4K metadata by cloning the source APR metadata and overriding the
/// quantization + param_count fields. Preserves tokenizer, chat template,
/// architecture, rope params, and all custom keys — the streaming path must
/// produce a fully-self-contained output (Jidoka: no silent data loss).
fn build_streaming_q4k_metadata(
    source: &crate::format::v2::AprV2Metadata,
    param_count: u64,
    config: Option<&GgufModelConfig>,
) -> crate::format::v2::AprV2Metadata {
    let mut meta = source.clone();
    meta.canonicalize_hf_aliases();
    if let Some(cfg) = config {
        overlay_config_onto_metadata(&mut meta, cfg);
    }
    meta.quantization = Some(QuantizationMetadata {
        quant_type: "q4_k".to_string(),
        bits: 4,
        block_size: Some(256),
        symmetric: false,
    });
    meta.param_count = param_count;
    // Reset total_size — the writer does not recompute it; leaving the source
    // value here would be stale after quantization shrinks the file.
    meta.total_size = 0;
    if meta.original_format.is_none() {
        meta.original_format = Some("apr".to_string());
    }
    meta
}

/// Row/superblock-parallel Q4_K quantization via Rayon (byte-identical to `quantize_q4_k_matrix`
/// for every shape, 3D MoE expert tensors `[experts, out, in]` included).
pub(crate) fn quantize_q4_k_matrix_parallel(f32_data: &[f32], shape: &[usize]) -> Vec<u8> {
    quantize_k_matrix_parallel(f32_data, shape, 144, quantize_q4_k_matrix)
}

/// [`quantize_q4_k_matrix_parallel`] for Q5_K, byte-identical to `quantize_q5_k_matrix`.
pub(crate) fn quantize_q5_k_matrix_parallel(f32_data: &[f32], shape: &[usize]) -> Vec<u8> {
    quantize_k_matrix_parallel(f32_data, shape, 176, trueno_quant::quantize_q5_k_matrix)
}

/// [`quantize_q4_k_matrix_parallel`] for Q6_K, byte-identical to `quantize_q6_k_matrix`.
pub(crate) fn quantize_q6_k_matrix_parallel(f32_data: &[f32], shape: &[usize]) -> Vec<u8> {
    quantize_k_matrix_parallel(f32_data, shape, 210, trueno_quant::quantize_q6_k_matrix)
}

/// Tensors smaller than this are quantized on the calling thread.
#[cfg(feature = "parallel")]
const PARALLEL_QUANTIZE_MIN_ELEMENTS: usize = 65_536;
/// Elements handed to one task, rounded down to whole rows where rows are padded (at least
/// one row).
#[cfg(feature = "parallel")]
const PARALLEL_QUANTIZE_TASK_ELEMENTS: usize = 16_384;

/// Run `quantize`, a `quantize_q*_k_matrix` that emits `block_bytes` per 256 elements, on
/// groups of rows in parallel.
///
/// A 2D tensor is padded per row, so its rows are independent. Without padding, and for any
/// other shape, the data is one flat run of 256-element blocks, so those blocks are the rows.
fn quantize_k_matrix_parallel(
    f32_data: &[f32],
    shape: &[usize],
    block_bytes: usize,
    quantize: fn(&[f32], &[usize]) -> Vec<u8>,
) -> Vec<u8> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        // A matrix whose shape disagrees with its data keeps the serial zero-row handling.
        let consistent = shape.len() != 2 || shape[0].checked_mul(shape[1]) == Some(f32_data.len());
        if f32_data.len() >= PARALLEL_QUANTIZE_MIN_ELEMENTS && consistent {
            let pads_rows = shape.len() == 2 && shape[1] % 256 != 0;
            let row = if pads_rows { shape[1] } else { 256 };
            let row_bytes = row.div_ceil(256) * block_bytes;
            let rows_per_task = (PARALLEL_QUANTIZE_TASK_ELEMENTS / row).max(1);
            let mut out = vec![0u8; f32_data.len().div_ceil(row) * row_bytes];
            out.par_chunks_mut(rows_per_task * row_bytes)
                .zip(f32_data.par_chunks(rows_per_task * row))
                .for_each(|(dst, src)| {
                    let bytes = if pads_rows {
                        quantize(src, &[src.len() / row, row])
                    } else {
                        quantize(src, &[src.len()])
                    };
                    dst.copy_from_slice(&bytes);
                });
            return out;
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = block_bytes;
    quantize(f32_data, shape)
}

#[rustfmt::skip]
fn dequant_gguf_chunk_to_f32(name: &str, dtype: u32, src: &[u8], dst: &mut [f32]) -> Result<f64> {
    use crate::format::gguf::dequant::f16_to_f32;
    let mut sum = 0.0f64;
    if dtype == 8 {
        for (b, blk) in src.as_chunks::<34>().0.iter().enumerate() {
            let d = { let v = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])); if v.is_finite() { v } else { 0.0 } };
            for j in 0..32 { let v = d * f32::from(blk[2 + j] as i8); dst[b * 32 + j] = v; sum += f64::from(v); }
        }
    } else {
        for (i, pair) in src.as_chunks::<2>().0.iter().enumerate() {
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            let v = if dtype == 1 { f16_to_f32(bits) } else { f32::from_bits(u32::from(bits) << 16) };
            if !v.is_finite() { return Err(AprenderError::FormatError { message: format!("Tensor '{name}' contains non-finite half value") }); }
            dst[i] = v; sum += f64::from(v);
        }
    }
    Ok(sum)
}
#[rustfmt::skip]
fn check_streamed_mean(name: &str, sum: f64, num_elems: usize) -> Result<()> {
    let mean = sum / num_elems as f64;
    if mean.abs() > 100.0 { Err(AprenderError::FormatError { message: format!("PMAT-187: Tensor '{name}' has explosive mean={mean:.2e} (expected [-100, 100])") }) } else { Ok(()) }
}
#[rustfmt::skip]
fn for_each_zipped_chunk<F: Fn(&[u8], &mut [u8]) -> Result<f64> + Sync>(in_b: &[u8], out_b: &mut [u8], in_step: usize, out_step: usize, f: F) -> Result<f64> {
    #[cfg(feature = "parallel")] { use rayon::prelude::*; in_b.par_chunks(in_step).zip(out_b.par_chunks_mut(out_step)).map(|(a, b)| f(a, b)).try_reduce(|| 0.0f64, |x, y| Ok(x + y)) }
    #[cfg(not(feature = "parallel"))] { in_b.chunks(in_step).zip(out_b.chunks_mut(out_step)).try_fold(0.0f64, |acc, (a, b)| Ok(acc + f(a, b)?)) }
}
/// Q4-VERB-03: Zero-F32-allocation L1/L2-cache Rayon direct Q8_0/F16/BF16 -> Q4_K quantizer.
#[rustfmt::skip]
pub(crate) fn direct_stream_gguf_tensor_to_q4k(name: &str, dtype: u32, raw: &[u8], tensor_start: usize, shape: &[usize], num_elems: usize) -> Option<Result<Vec<u8>>> {
    let last_dim = *shape.last().unwrap_or(&0);
    if !matches!(dtype, 1 | 8 | 30) || shape.len() < 2 || num_elems == 0 || num_elems % 256 != 0 || last_dim == 0 || last_dim % 256 != 0 { return None; }
    let (sb_in, sb_count) = (if dtype == 8 { 272usize } else { 512usize }, num_elems / 256);
    let end = tensor_start.checked_add(sb_count.checked_mul(sb_in)?)?;
    if end > raw.len() { return Some(Err(AprenderError::FormatError { message: format!("Tensor '{name}' data exceeds file size") })); }
    let mut out = vec![0u8; sb_count * 144];
    let res = for_each_zipped_chunk(&raw[tensor_start..end], &mut out, 64 * sb_in, 64 * 144, |in_c, out_c| {
        let mut buf = vec![0.0f32; (in_c.len() / sb_in) * 256];
        let s = dequant_gguf_chunk_to_f32(name, dtype, in_c, &mut buf)?;
        out_c.copy_from_slice(&quantize_q4_k(&buf)[..out_c.len()]); Ok(s)
    }).and_then(|sum| check_streamed_mean(name, sum, num_elems));
    Some(res.map(|()| out))
}
/// Q4-VERB-03: Bounded-memory (<= 64 MiB slab) Rayon direct Q8_0/F16/BF16 -> F32 LE stream writer.
#[rustfmt::skip]
fn stream_gguf_to_f32_writer(name: &str, dtype: u32, raw: &[u8], start: usize, num_elems: usize, out: &mut std::io::BufWriter<std::fs::File>) -> Result<bool> {
    use std::io::Write;
    if !matches!(dtype, 1 | 8 | 30) || num_elems == 0 || (dtype == 8 && num_elems % 32 != 0) { return Ok(false); }
    let (blk_in, blk_elems) = if dtype == 8 { (34usize, 32usize) } else { (2usize, 1usize) };
    let Some(end) = (num_elems / blk_elems).checked_mul(blk_in).and_then(|n| start.checked_add(n)).filter(|&e| e <= raw.len()) else { return Ok(false); };
    let (slab_blks, chunk_blks) = if dtype == 8 { (524_288usize, 512usize) } else { (16_777_216usize, 16_384usize) };
    let (mut slab, mut total_sum) = (vec![0u8; slab_blks.min(num_elems / blk_elems) * blk_elems * 4], 0.0f64);
    let io_err = |e: std::io::Error| AprenderError::FormatError { message: format!("write '{name}': {e}") };
    for in_slab in raw[start..end].chunks(slab_blks * blk_in) {
        let out_bytes = (in_slab.len() / blk_in) * blk_elems * 4;
        total_sum += for_each_zipped_chunk(in_slab, &mut slab[..out_bytes], chunk_blks * blk_in, chunk_blks * blk_elems * 4, |in_c, out_c| {
            let mut buf = vec![0.0f32; out_c.len() / 4];
            let s = dequant_gguf_chunk_to_f32(name, dtype, in_c, &mut buf)?;
            for (dst, &v) in out_c.as_chunks_mut::<4>().0.iter_mut().zip(&buf) { dst.copy_from_slice(&v.to_le_bytes()); } Ok(s)
        })?;
        out.write_all(&slab[..out_bytes]).map_err(io_err)?;
    }
    check_streamed_mean(name, total_sum, num_elems)?;
    let pad = (align_64_u64((num_elems * 4) as u64) as usize) - num_elems * 4;
    if pad > 0 { out.write_all(&[0u8; 64][..pad]).map_err(io_err)?; } Ok(true)
}

#[rustfmt::skip]
fn is_gguf_tensor_nearly_all_zero(
    reader: &crate::format::gguf::GgufReader, t: &crate::format::gguf::GgufTensorMeta, raw: &[u8],
) -> Result<bool> {
    let num_elems: usize = t.dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d as usize)).unwrap_or(0);
    if num_elems == 0 { return Ok(true); }
    if t.dtype == 8 && num_elems % 32 == 0 {
        if let Some(end) = reader.data_offset.checked_add(t.offset as usize).and_then(|s| s.checked_add((num_elems / 32) * 34).map(|e| (s, e))).filter(|&(_, e)| e <= raw.len()) {
            let count_blk = |blk: &[u8]| -> usize {
                let s = crate::format::gguf::dequant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                if !s.is_finite() || s == 0.0 { 32 } else { blk[2..34].iter().fold(0usize, |acc, &b| acc + usize::from(b == 0)) }
            };
            #[cfg(feature = "parallel")]
            let zeros: usize = { use rayon::prelude::*; raw[end.0..end.1].par_chunks_exact(34).map(count_blk).sum() };
            #[cfg(not(feature = "parallel"))]
            let zeros: usize = raw[end.0..end.1].chunks_exact(34).map(count_blk).sum();
            return Ok(zeros * 1000 >= num_elems * 999);
        }
    }
    reader.get_tensor_f32_from_slice(&t.name, raw).map(|(d, _)| d.is_empty() || d.iter().filter(|&&x| x == 0.0).count() * 1000 >= d.len() * 999)
}

/// Check whether a GGUF file qualifies for streaming Q4_K quantization (Q4-VERB-02b).
/// Returns `false` if the GGUF already contains Q4_K/Q5_K/Q6_K tensors so GH-181 passthrough wins.
pub(crate) fn qualifies_for_streaming_gguf_q4k(path: &Path) -> bool {
    let size = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if size < effective_streaming_threshold()
        || !matches!(
            crate::format::rosetta::FormatType::from_magic(path),
            Ok(crate::format::rosetta::FormatType::Gguf)
        )
    {
        return false;
    }
    crate::format::gguf::GgufReader::from_file_header(path)
        .map(|r| !r.tensors.iter().any(|t| matches!(t.dtype, 12..=14)))
        .unwrap_or(false)
}

/// Build APR v2 metadata from a header-only `GgufReader` (PMAT-113: preserves tokenizer + config).
#[rustfmt::skip]
fn build_gguf_streaming_q4k_metadata(
    reader: &crate::format::gguf::GgufReader, param_count: u64,
) -> Result<crate::format::v2::AprV2Metadata> {
    let arch = reader.architecture().ok_or_else(|| AprenderError::FormatError {
        message: "Missing or invalid general.architecture in GGUF header: refusing streaming Q4K export".to_string(),
    })?;
    let rope_type = crate::format::gguf::api::infer_rope_type_from_arch(Some(arch.as_str()));
    let tok = GgufTokenizer {
        vocabulary: reader.vocabulary().unwrap_or_default(), merges: reader.merges().unwrap_or_default(),
        model_type: reader.tokenizer_model(), bos_token_id: reader.bos_token_id(), eos_token_id: reader.eos_token_id(),
        architecture: Some(arch.clone()), model_name: reader.model_name(), pre_type: reader.pre_tokenizer_type(),
        token_type: reader.token_type().unwrap_or_default(), padding_token_id: reader.padding_token_id(),
        add_bos_token: reader.add_bos_token(), chat_template: reader.chat_template(), scores: Vec::new(),
    };
    let cfg = GgufModelConfig {
        architecture: Some(arch.clone()), hidden_size: reader.hidden_size(), num_layers: reader.num_layers(),
        num_heads: reader.num_heads(), num_kv_heads: reader.num_kv_heads(), vocab_size: reader.vocab_size(),
        intermediate_size: reader.intermediate_size(), max_position_embeddings: reader.context_length(),
        rope_theta: reader.rope_theta(), rms_norm_eps: reader.rms_norm_eps(), rope_type, ..Default::default()
    };
    let mut custom = std::collections::HashMap::new();
    write::insert_tokenizer_metadata(&tok, &mut custom);
    write::insert_model_config_metadata(&cfg, &mut custom);
    let q = QuantizationMetadata { quant_type: "q4_k".into(), bits: 4, block_size: Some(256), symmetric: false };
    Ok(crate::format::v2::AprV2Metadata {
        model_type: arch.clone(), architecture: Some(arch), original_format: Some("gguf".into()), param_count,
        chat_template: tok.chat_template, hidden_size: cfg.hidden_size, num_layers: cfg.num_layers,
        num_heads: cfg.num_heads, num_kv_heads: cfg.num_kv_heads, vocab_size: cfg.vocab_size,
        intermediate_size: cfg.intermediate_size, max_position_embeddings: cfg.max_position_embeddings,
        rope_theta: cfg.rope_theta, rms_norm_eps: cfg.rms_norm_eps, rope_type: cfg.rope_type,
        quantization: Some(q), custom, ..Default::default()
    })
}

#[inline]
fn align_64_u64(n: u64) -> u64 {
    (n + 63) & !63
}

fn expected_q4k_bytes(shape: &[usize], num_elems: usize) -> usize {
    if shape.len() == 2 {
        shape[0] * shape[1].div_ceil(256) * 144
    } else {
        num_elems.div_ceil(256) * 144
    }
}

#[rustfmt::skip]
fn write_apr_v2_prefix(
    output: &Path, meta: &crate::format::v2::AprV2Metadata, mut entries: Vec<crate::format::v2::TensorIndexEntry>,
) -> Result<std::io::BufWriter<std::fs::File>> {
    use crate::format::v2::{AprV2Flags, AprV2Header, HEADER_SIZE_V2};
    use std::io::Write;
    let meta_b = meta.to_json().map_err(|e| AprenderError::FormatError { message: format!("meta json: {e:?}") })?;
    let meta_p = align_64_u64(meta_b.len() as u64) as usize;
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    let idx_b: Vec<u8> = entries.iter().flat_map(|e| e.to_bytes()).collect();
    let idx_p = align_64_u64(idx_b.len() as u64) as usize;
    let mut h = AprV2Header::new();
    h.flags = h.flags.with(AprV2Flags::LAYOUT_ROW_MAJOR);
    (h.tensor_count, h.metadata_offset, h.metadata_size) = (entries.len() as u32, HEADER_SIZE_V2 as u64, meta_b.len() as u32);
    (h.tensor_index_offset, h.data_offset) = ((HEADER_SIZE_V2 + meta_p) as u64, (HEADER_SIZE_V2 + meta_p + idx_p) as u64);
    h.update_checksum();
    let f = std::fs::File::create(output).map_err(|e| AprenderError::FormatError { message: format!("create '{}': {e}", output.display()) })?;
    let mut out = std::io::BufWriter::with_capacity(4 * 1024 * 1024, f);
    let io_err = |e: std::io::Error| AprenderError::FormatError { message: format!("write '{}': {e}", output.display()) };
    for s in [&h.to_bytes()[..], &meta_b, &[0u8; 64][..meta_p - meta_b.len()], &idx_b, &[0u8; 64][..idx_p - idx_b.len()]] {
        if !s.is_empty() { out.write_all(s).map_err(io_err)?; }
    }
    Ok(out)
}

#[rustfmt::skip]
fn write_gguf_tensor(reader: &crate::format::gguf::GgufReader, t: &crate::format::gguf::GgufTensorMeta, canonical: &str, raw: &[u8], quantize: bool, shape: &[usize], num_elems: usize, expected: usize, out: &mut std::io::BufWriter<std::fs::File>) -> Result<()> {
    use std::io::Write;
    let start = reader.data_offset.saturating_add(t.offset as usize);
    if !quantize && stream_gguf_to_f32_writer(canonical, t.dtype, raw, start, num_elems, out)? { return Ok(()); }
    let bytes = if quantize {
        if let Some(res) = direct_stream_gguf_tensor_to_q4k(canonical, t.dtype, raw, start, shape, num_elems) { res? } else {
            let (d, _) = reader.get_tensor_f32_from_slice(&t.name, raw)?; validate_tensor_values(canonical, &d)?; quantize_q4_k_matrix_parallel(&d, shape)
        }
    } else {
        let (d, _) = reader.get_tensor_f32_from_slice(&t.name, raw)?; validate_tensor_values(canonical, &d)?; apr_format::f32s_to_le_bytes(&d)
    };
    if bytes.len() != expected { return Err(AprenderError::FormatError { message: format!("tensor '{canonical}' size mismatch: got {}, planned {expected}", bytes.len()) }); }
    let pad = (align_64_u64(bytes.len() as u64) as usize) - bytes.len();
    out.write_all(&bytes).and_then(|()| if pad > 0 { out.write_all(&[0u8; 64][..pad]) } else { Ok(()) }).map_err(|e| AprenderError::FormatError { message: format!("write '{canonical}': {e}") })
}

#[rustfmt::skip]
fn finalize_apr_tmp(tmp: &Path, output: &Path, mut out: std::io::BufWriter<std::fs::File>) -> Result<()> {
    use std::io::Write;
    let err = |k: &str, e: std::io::Error| AprenderError::FormatError { message: format!("{k} '{}': {e}", tmp.display()) };
    out.flush().map_err(|e| err("flush", e))?; drop(out);
    let crc = crate::format::crc32(crate::bundle::MappedFile::open(tmp).map_err(|e| AprenderError::FormatError { message: format!("crc mmap: {e}") })?.as_slice());
    std::fs::OpenOptions::new().append(true).open(tmp).and_then(|mut f| f.write_all(&crc.to_le_bytes())).map_err(|e| err("crc", e))?;
    std::fs::rename(tmp, output).map_err(|e| err("rename", e))
}
/// Stream-quantize a GGUF input directly to a Q4_K APR v2 file in ONE pass (Q4-VERB-03).
#[rustfmt::skip]
pub(crate) fn streaming_quantize_gguf_to_q4k(input: &Path, output: &Path) -> Result<usize> {
    use crate::format::v2::{TensorDType, TensorIndexEntry};
    let reader = crate::format::gguf::GgufReader::from_file_header(input)?;
    let mapped = crate::bundle::MappedFile::open(input).map_err(|e| AprenderError::FormatError { message: format!("mmap '{}' failed: {e}", input.display()) })?;
    #[cfg(unix)] let _ = mapped.advise_sequential();
    let param_count = reader.tensors.iter().try_fold(0u64, |acc, m| m.dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).and_then(|n| acc.checked_add(n)).ok_or_else(|| AprenderError::FormatError { message: format!("tensor '{}' param_count overflows u64", m.name) }))?;
    let meta = build_gguf_streaming_q4k_metadata(&reader, param_count)?;
    let has_embed = reader.tensors.iter().any(|t| matches!(Architecture::Qwen2.map_name(&t.name).as_str(), "model.embed_tokens.weight" | "embed_tokens.weight" | "token_embd.weight"));
    let lm_head_src = reader.tensors.iter().find(|t| matches!(Architecture::Qwen2.map_name(&t.name).as_str(), "lm_head.weight" | "output.weight"));
    let synth_lm_head = has_embed && match lm_head_src { None => true, Some(t) => is_gguf_tensor_nearly_all_zero(&reader, t, mapped.as_slice())? };
    let (mut plan, mut entries, mut offset) = (Vec::new(), Vec::new(), 0u64);
    for t in &reader.tensors {
        let canonical = Architecture::Qwen2.map_name(&t.name);
        if synth_lm_head && matches!(canonical.as_str(), "lm_head.weight" | "output.weight") { continue; }
        let shape: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
        let num_elems: usize = shape.iter().copied().product();
        let quant = should_quantize_tensor(&canonical, &shape, num_elems);
        let size = if quant { expected_q4k_bytes(&shape, num_elems) } else { num_elems * 4 };
        entries.push(TensorIndexEntry::new(canonical.clone(), if quant { TensorDType::Q4K } else { TensorDType::F32 }, shape.clone(), offset, size as u64));
        offset += align_64_u64(size as u64);
        let synth = !quant && synth_lm_head && matches!(canonical.as_str(), "model.embed_tokens.weight" | "embed_tokens.weight" | "token_embd.weight");
        if synth { entries.push(TensorIndexEntry::new("lm_head.weight", TensorDType::F32, shape.clone(), offset, size as u64)); offset += align_64_u64(size as u64); }
        plan.push((t, canonical, shape, num_elems, quant, size, synth));
    }
    let (written, tmp) = (entries.len(), output.with_extension("apr.tmp"));
    let mut out = write_apr_v2_prefix(&tmp, &meta, entries).inspect_err(|_| { let _ = std::fs::remove_file(&tmp); })?;
    for (t, canonical, shape, num_elems, quant, size, synth) in &plan {
        write_gguf_tensor(&reader, t, canonical, mapped.as_slice(), *quant, shape, *num_elems, *size, &mut out)
            .and_then(|()| if *synth { write_gguf_tensor(&reader, t, "lm_head.weight", mapped.as_slice(), false, shape, *num_elems, *size, &mut out) } else { Ok(()) })
            .inspect_err(|_| { let _ = std::fs::remove_file(&tmp); })?;
    }
    finalize_apr_tmp(&tmp, output, out).inspect_err(|_| { let _ = std::fs::remove_file(&tmp); })?; Ok(written)
}

/// Check whether the input file qualifies for the streaming Q4K path.
///
/// Criteria (all must hold):
///   1. Magic bytes parse as APR v2.
///   2. File size ≥ effective threshold.
///
/// The effective threshold is the `APR_STREAMING_THRESHOLD` env var (bytes,
/// decimal) if set and parsable as `u64`, else `STREAMING_THRESHOLD_BYTES`.
/// The env override exists so integration tests can exercise the streaming
/// path on pygmy fixtures (the 4 GiB default is infeasible for CI) and so ops
/// can lower the bar on memory-constrained hosts. Production deployments that
/// do not set the variable see the compile-time default.
pub(crate) fn qualifies_for_streaming_q4k(path: &Path) -> bool {
    use crate::format::rosetta::FormatType;

    let threshold = effective_streaming_threshold();
    let size = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if size < threshold {
        return false;
    }
    matches!(FormatType::from_magic(path), Ok(FormatType::Apr))
}

/// Resolve the streaming threshold, honoring test overrides and env var.
///
/// Precedence: test override (cfg(test) only) > env var > compile-time default.
/// Test override is a `cfg(test)` static so it is compiled out of production
/// builds.
fn effective_streaming_threshold() -> u64 {
    #[cfg(test)]
    {
        let t = STREAMING_THRESHOLD_TEST_OVERRIDE.with(std::cell::Cell::get);
        if t != 0 {
            return t;
        }
    }
    std::env::var("APR_STREAMING_THRESHOLD")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(STREAMING_THRESHOLD_BYTES)
}

#[cfg(test)]
thread_local! {
    /// Thread-local test-only threshold override. `0` means "no override, use env/default".
    /// Scoped to the calling test thread so concurrent tests in the same process
    /// cannot hijack each other into the streaming Q4K path.
    pub(crate) static STREAMING_THRESHOLD_TEST_OVERRIDE: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
}

/// Estimate the peak RAM the streaming Q4K path would require, scanning only
/// the APR v2 tensor index (no tensor data loaded).
///
/// Peak is bounded by a single tensor's working set: F32 dequant (`n * 4` bytes)
/// plus its Q4K output (`n * 4.5 / 8` bytes rounded up). Returns `None` if the
/// path is not an APR v2 file.
///
/// Used by `apr quantize --plan` for accurate memory reporting on ≥4 GiB inputs
/// where the full-load estimate (input + output) overstates RAM by ~20x.
pub fn streaming_quantize_peak_estimate(path: &Path) -> Option<u64> {
    use crate::bundle::MappedFile;
    use crate::format::v2::AprV2ReaderRef;

    let mapped = MappedFile::open(path).ok()?;
    let reader = AprV2ReaderRef::from_bytes(mapped.as_slice()).ok()?;
    reader
        .tensor_names()
        .iter()
        .filter_map(|n| reader.get_tensor(n))
        .map(|e| {
            let n = e.element_count() as u64;
            let f32_bytes = n.saturating_mul(4);
            let q4k_bytes = n.saturating_mul(9).div_ceil(16);
            f32_bytes.saturating_add(q4k_bytes)
        })
        .max()
}

/// Bytes a single tensor contributes to a Q4K APR, given only its name+shape.
///
/// Mirrors the two Q4K write paths exactly — `save_model_tensors_q4k` and
/// `streaming_quantize_apr_to_q4k` both gate on [`should_quantize_tensor`] and
/// then emit either `quantize_q4_k_matrix` blocks or a plain F32 tensor.
///
/// A Q4K super-block covers 256 elements in 144 bytes, and
/// `quantize_q4_k_matrix` blocks **per row**, zero-padding each row up to a
/// whole number of super-blocks. So a `[N, 384]` weight costs
/// `N * 2 * 144` bytes, not `N * 384 * 4.5 / 8`.
fn q4k_tensor_bytes(name: &str, shape: &[usize]) -> u64 {
    const SUPER_BLOCK_SIZE: usize = 256;
    const SUPER_BLOCK_BYTES: u64 = 144;

    let elements: usize = shape.iter().product();
    if should_quantize_embedding_q8(name, shape, elements) {
        return (elements as u64).saturating_add(4);
    }
    if !should_quantize_tensor(name, shape, elements) {
        // Not eligible → written verbatim as F32.
        return (elements as u64).saturating_mul(4);
    }
    if shape.len() == 2 {
        let rows = shape[0] as u64;
        let super_blocks_per_row = shape[1].div_ceil(SUPER_BLOCK_SIZE) as u64;
        return rows
            .saturating_mul(super_blocks_per_row)
            .saturating_mul(SUPER_BLOCK_BYTES);
    }
    // >2D falls through to flat `quantize_q4_k`, which blocks the whole buffer.
    (elements.div_ceil(SUPER_BLOCK_SIZE) as u64).saturating_mul(SUPER_BLOCK_BYTES)
}

/// Estimate the Q4K tensor payload `apr quantize -s q4k` would write, by
/// scanning only the input's tensor index (no tensor data is loaded).
///
/// #2392 (dogfood 0.63.0, finding 3): `apr quantize --plan -s q4k` used to apply
/// a flat "4.5 bits per weight against an assumed-F32 input", producing a
/// **constant** 7.111x reduction ratio for every model ever passed to it. That
/// ignores the two things that actually decide a Q4K model's size: which tensors
/// are eligible at all (embeddings, norms, biases, scales and anything under 256
/// elements stay F32 — 84.4% of one real model's bytes), and the per-row padding
/// Q4K applies to rows whose width is not a multiple of 256. On a real 87 MB
/// model the plan promised 12778677 bytes and quantization produced 55507012 —
/// 4.34x optimistic. On a small model whose weights Q4K actually *inflates*, the
/// plan still promised a 7x shrink.
///
/// Returns the summed tensor payload, or `None` when the input's tensor index
/// cannot be read (unknown format) so the caller can fall back to the flat
/// estimate. This counts tensor bytes only: the container's metadata — notably
/// an embedded tokenizer vocabulary, which can be megabytes for a 151k-token BPE
/// model — is not included, so the estimate is a lower bound on the file size.
pub fn q4k_output_size_estimate(path: &Path) -> Option<u64> {
    q4k_estimate_from_apr(path).or_else(|| q4k_estimate_from_safetensors(path))
}

/// Q4K payload estimate for an APR v2 source (both `apr quantize` APR paths).
fn q4k_estimate_from_apr(path: &Path) -> Option<u64> {
    use crate::bundle::MappedFile;

    let mapped = MappedFile::open(path).ok()?;
    let reader = AprV2ReaderRef::from_bytes(mapped.as_slice()).ok()?;
    let names = reader.tensor_names();
    if names.is_empty() {
        return None;
    }
    Some(
        names
            .iter()
            .filter_map(|n| reader.get_tensor(n).map(|e| (n, e)))
            .map(|(n, e)| {
                if e.size == 0 && (*n == "lm_head.weight" || *n == "output.weight") {
                    0
                } else {
                    q4k_tensor_bytes(n, &e.shape)
                }
            })
            .fold(0u64, u64::saturating_add),
    )
}

/// Q4K payload estimate for a SafeTensors source.
fn q4k_estimate_from_safetensors(path: &Path) -> Option<u64> {
    let mapped = crate::serialization::safetensors::MappedSafeTensors::open(path).ok()?;
    let names = mapped.tensor_names();
    if names.is_empty() {
        return None;
    }
    Some(
        names
            .iter()
            .filter_map(|n| mapped.get_metadata(n).map(|m| (n, m)))
            .map(|(n, m)| q4k_tensor_bytes(n, &m.shape))
            .fold(0u64, u64::saturating_add),
    )
}
