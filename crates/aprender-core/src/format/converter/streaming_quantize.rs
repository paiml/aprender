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
pub(crate) fn streaming_quantize_apr_to_q4k(input: &Path, output: &Path) -> Result<usize> {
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

    let metadata = build_streaming_q4k_metadata(reader.metadata(), param_count);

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
) -> crate::format::v2::AprV2Metadata {
    let mut meta = source.clone();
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
/// for both 2D projections and 3D MoE expert tensors `[experts, out, in]`).
pub(crate) fn quantize_q4_k_matrix_parallel(f32_data: &[f32], shape: &[usize]) -> Vec<u8> {
    #[cfg(feature = "parallel")]
    if shape.len() >= 2 && f32_data.len() >= 65_536 {
        use rayon::prelude::*;
        let cols = shape[shape.len() - 1];
        if cols > 0 && cols % 256 == 0 && f32_data.len() % 256 == 0 {
            return f32_data
                .par_chunks_exact(256 * 16)
                .flat_map(|chunk| quantize_q4_k(chunk))
                .chain(
                    f32_data[f32_data.len() - (f32_data.len() % (256 * 16))..]
                        .par_chunks_exact(256)
                        .flat_map(|sb| quantize_q4_k(sb)),
                )
                .collect();
        }
        if shape.len() == 2 && cols > 0 && f32_data.len() % cols == 0 {
            return f32_data
                .par_chunks(cols)
                .flat_map(|row| quantize_q4_k_matrix(row, &[1, cols]))
                .collect();
        }
    }
    quantize_q4_k_matrix(f32_data, shape)
}

#[inline]
fn f16_bits_to_f32_fast(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 113u32;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        f32::from_bits(sign | (e << 23) | ((m & 0x3FF) << 13))
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[rustfmt::skip]
fn dequant_gguf_chunk_to_f32(name: &str, dtype: u32, src: &[u8], dst: &mut [f32]) -> Result<()> {
    if dtype == 8 {
        for (b, blk) in src.chunks_exact(34).enumerate() {
            let d = f16_bits_to_f32_fast(u16::from_le_bytes([blk[0], blk[1]]));
            if !d.is_finite() {
                return Err(AprenderError::FormatError {
                    message: format!("Tensor '{name}' contains non-finite Q8_0 scale"),
                });
            }
            for j in 0..32 { dst[b * 32 + j] = d * f32::from(blk[2 + j] as i8); }
        }
    } else {
        for (i, pair) in src.chunks_exact(2).enumerate() {
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            let v = if dtype == 1 { f16_bits_to_f32_fast(bits) } else { f32::from_bits(u32::from(bits) << 16) };
            if !v.is_finite() {
                return Err(AprenderError::FormatError {
                    message: format!("Tensor '{name}' contains non-finite half value"),
                });
            }
            dst[i] = v;
        }
    }
    Ok(())
}

/// Q4-VERB-03: Zero-F32-allocation L1/L2-cache Rayon direct Q8_0/F16/BF16 -> Q4_K quantizer.
/// Processes 64-superblock chunks (16,384 elems) in parallel directly into the output buffer.
#[rustfmt::skip]
pub(crate) fn direct_stream_gguf_tensor_to_q4k(
    name: &str, dtype: u32, raw: &[u8], tensor_start: usize, shape: &[usize], num_elems: usize,
) -> Option<Result<Vec<u8>>> {
    let last_dim = *shape.last().unwrap_or(&0);
    if !matches!(dtype, 1 | 8 | 30) || shape.len() < 2 || num_elems == 0 || num_elems % 256 != 0 || last_dim == 0 || last_dim % 256 != 0 {
        return None;
    }
    let (sb_in_bytes, sb_count) = (if dtype == 8 { 272usize } else { 512usize }, num_elems / 256);
    let end = tensor_start.checked_add(sb_count.checked_mul(sb_in_bytes)?)?;
    if end > raw.len() {
        return Some(Err(AprenderError::FormatError {
            message: format!("Tensor '{name}' data exceeds file size"),
        }));
    }
    let slice = &raw[tensor_start..end];
    let mut out = vec![0u8; sb_count * 144];
    const BATCH_SB: usize = 64;
    let run_chunk = |(in_c, out_c): (&[u8], &mut [u8])| -> Result<()> {
        let mut buf = vec![0.0f32; (in_c.len() / sb_in_bytes) * 256];
        dequant_gguf_chunk_to_f32(name, dtype, in_c, &mut buf)?;
        let q = quantize_q4_k(&buf);
        out_c.copy_from_slice(&q[..out_c.len()]);
        Ok(())
    };
    #[cfg(feature = "parallel")]
    let res: Result<()> = {
        use rayon::prelude::*;
        slice.par_chunks(BATCH_SB * sb_in_bytes).zip(out.par_chunks_mut(BATCH_SB * 144)).try_for_each(run_chunk)
    };
    #[cfg(not(feature = "parallel"))]
    let res: Result<()> = slice.chunks(BATCH_SB * sb_in_bytes).zip(out.chunks_mut(BATCH_SB * 144)).try_for_each(run_chunk);
    Some(res.map(|()| out))
}

/// Q4-VERB-03: Rayon-parallel direct Q8_0/F16/BF16 -> little-endian F32 bytes (with finite check).
#[rustfmt::skip]
fn direct_stream_gguf_to_f32_bytes(
    name: &str, dtype: u32, raw: &[u8], tensor_start: usize, num_elems: usize,
) -> Option<Result<Vec<u8>>> {
    if !matches!(dtype, 1 | 8 | 30) || num_elems == 0 || (dtype == 8 && num_elems % 32 != 0) { return None; }
    let (blk_in, blk_elems) = if dtype == 8 { (34usize, 32usize) } else { (2usize, 1usize) };
    let end = tensor_start.checked_add((num_elems / blk_elems).checked_mul(blk_in)?)?;
    if end > raw.len() { return None; }
    let slice = &raw[tensor_start..end];
    let mut out = vec![0u8; num_elems * 4];
    let chunk_blks = if dtype == 8 { 512usize } else { 16384usize };
    let run_chunk = |(in_c, out_c): (&[u8], &mut [u8])| -> Result<()> {
        let mut buf = vec![0.0f32; out_c.len() / 4];
        dequant_gguf_chunk_to_f32(name, dtype, in_c, &mut buf)?;
        for (dst, &v) in out_c.chunks_exact_mut(4).zip(&buf) { dst.copy_from_slice(&v.to_le_bytes()); }
        Ok(())
    };
    #[cfg(feature = "parallel")]
    let res: Result<()> = {
        use rayon::prelude::*;
        slice.par_chunks(chunk_blks * blk_in).zip(out.par_chunks_mut(chunk_blks * blk_elems * 4)).try_for_each(run_chunk)
    };
    #[cfg(not(feature = "parallel"))]
    let res: Result<()> = slice.chunks(chunk_blks * blk_in).zip(out.chunks_mut(chunk_blks * blk_elems * 4)).try_for_each(run_chunk);
    Some(res.map(|()| out))
}

#[rustfmt::skip]
fn is_gguf_tensor_nearly_all_zero(
    reader: &crate::format::gguf::GgufReader, t: &crate::format::gguf::GgufTensorMeta, raw: &[u8],
) -> Result<bool> {
    let num_elems: usize = t.dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d as usize)).unwrap_or(0);
    if num_elems == 0 { return Ok(true); }
    if t.dtype == 8 && num_elems % 32 == 0 {
        if let Some(start) = reader.data_offset.checked_add(t.offset as usize) {
            if let Some(end) = start.checked_add((num_elems / 32) * 34).filter(|&e| e <= raw.len()) {
                let slice = &raw[start..end];
                let count_blk = |blk: &[u8]| -> usize {
                    let d = f16_bits_to_f32_fast(u16::from_le_bytes([blk[0], blk[1]]));
                    if d == 0.0 { 32 } else { blk[2..34].iter().filter(|&&b| b == 0).count() }
                };
                #[cfg(feature = "parallel")]
                let zeros: usize = { use rayon::prelude::*; slice.par_chunks_exact(34).map(count_blk).sum() };
                #[cfg(not(feature = "parallel"))]
                let zeros: usize = slice.chunks_exact(34).map(count_blk).sum();
                return Ok(zeros * 1000 >= num_elems * 999);
            }
        }
    }
    reader.get_tensor_f32_from_slice(&t.name, raw).map(|(d, _)| d.is_empty() || d.iter().filter(|&&x| x == 0.0).count() * 1000 >= d.len() * 999)
}

/// Check whether a GGUF file qualifies for streaming Q4_K quantization (Q4-VERB-02b).
/// Returns `false` if the GGUF already contains Q4_K/Q5_K/Q6_K tensors so GH-181 passthrough wins.
pub(crate) fn qualifies_for_streaming_gguf_q4k(path: &Path) -> bool {
    let size = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if size < effective_streaming_threshold()
        || !matches!(crate::format::rosetta::FormatType::from_magic(path), Ok(crate::format::rosetta::FormatType::Gguf))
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
) -> crate::format::v2::AprV2Metadata {
    let arch = reader.architecture();
    let rope_type = crate::format::gguf::api::infer_rope_type_from_arch(arch.as_deref());
    let tok = GgufTokenizer {
        vocabulary: reader.vocabulary().unwrap_or_default(), merges: reader.merges().unwrap_or_default(),
        model_type: reader.tokenizer_model(), bos_token_id: reader.bos_token_id(), eos_token_id: reader.eos_token_id(),
        architecture: arch.clone(), model_name: reader.model_name(), pre_type: reader.pre_tokenizer_type(),
        token_type: reader.token_type().unwrap_or_default(), padding_token_id: reader.padding_token_id(),
        add_bos_token: reader.add_bos_token(), chat_template: reader.chat_template(), scores: Vec::new(),
    };
    let cfg = GgufModelConfig {
        architecture: arch.clone(), hidden_size: reader.hidden_size(), num_layers: reader.num_layers(),
        num_heads: reader.num_heads(), num_kv_heads: reader.num_kv_heads(), vocab_size: reader.vocab_size(),
        intermediate_size: reader.intermediate_size(), max_position_embeddings: reader.context_length(),
        rope_theta: reader.rope_theta(), rms_norm_eps: reader.rms_norm_eps(), rope_type, ..Default::default()
    };
    let mut custom = std::collections::HashMap::new();
    write::insert_tokenizer_metadata(&tok, &mut custom);
    write::insert_model_config_metadata(&cfg, &mut custom);
    let q = QuantizationMetadata { quant_type: "q4_k".into(), bits: 4, block_size: Some(256), symmetric: false };
    crate::format::v2::AprV2Metadata {
        architecture: arch, original_format: Some("gguf".into()), param_count,
        chat_template: tok.chat_template, hidden_size: cfg.hidden_size, num_layers: cfg.num_layers,
        num_heads: cfg.num_heads, num_kv_heads: cfg.num_kv_heads, vocab_size: cfg.vocab_size,
        intermediate_size: cfg.intermediate_size, max_position_embeddings: cfg.max_position_embeddings,
        rope_theta: cfg.rope_theta, rms_norm_eps: cfg.rms_norm_eps, rope_type: cfg.rope_type,
        quantization: Some(q), custom, ..Default::default()
    }
}

#[inline]
fn align_64_u64(n: u64) -> u64 { (n + 63) & !63 }

fn expected_q4k_bytes(shape: &[usize], num_elems: usize) -> usize {
    if shape.len() == 2 { shape[0] * shape[1].div_ceil(256) * 144 } else { num_elems.div_ceil(256) * 144 }
}

#[rustfmt::skip]
fn write_apr_v2_prefix(
    output: &Path, meta: &crate::format::v2::AprV2Metadata, mut entries: Vec<crate::format::v2::TensorIndexEntry>,
) -> Result<std::io::BufWriter<std::fs::File>> {
    use crate::format::v2::{AprV2Flags, AprV2Header, HEADER_SIZE_V2};
    use std::io::Write;
    let meta_bytes = meta.to_json().map_err(|e| AprenderError::FormatError { message: format!("meta json: {e:?}") })?;
    let meta_padded = align_64_u64(meta_bytes.len() as u64) as usize;
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    let mut idx_bytes = Vec::new();
    for e in &entries { idx_bytes.extend_from_slice(&e.to_bytes()); }
    let idx_padded = align_64_u64(idx_bytes.len() as u64) as usize;
    let mut header = AprV2Header::new();
    header.flags = header.flags.with(AprV2Flags::LAYOUT_ROW_MAJOR);
    header.tensor_count = entries.len() as u32;
    header.metadata_offset = HEADER_SIZE_V2 as u64;
    header.metadata_size = meta_bytes.len() as u32;
    header.tensor_index_offset = (HEADER_SIZE_V2 + meta_padded) as u64;
    header.data_offset = (HEADER_SIZE_V2 + meta_padded + idx_padded) as u64;
    header.update_checksum();
    let f = std::fs::File::create(output).map_err(|e| AprenderError::FormatError { message: format!("create '{}': {e}", output.display()) })?;
    let mut out = std::io::BufWriter::with_capacity(4 * 1024 * 1024, f);
    let zeros = [0u8; 64];
    let io_err = |e: std::io::Error| AprenderError::FormatError { message: format!("write '{}': {e}", output.display()) };
    out.write_all(&header.to_bytes()).map_err(io_err)?;
    out.write_all(&meta_bytes).map_err(io_err)?;
    if meta_padded > meta_bytes.len() { out.write_all(&zeros[..meta_padded - meta_bytes.len()]).map_err(io_err)?; }
    out.write_all(&idx_bytes).map_err(io_err)?;
    if idx_padded > idx_bytes.len() { out.write_all(&zeros[..idx_padded - idx_bytes.len()]).map_err(io_err)?; }
    Ok(out)
}

#[rustfmt::skip]
fn write_aligned_tensor(out: &mut std::io::BufWriter<std::fs::File>, name: &str, bytes: &[u8], expected: usize) -> Result<()> {
    use std::io::Write;
    if bytes.len() != expected {
        return Err(AprenderError::FormatError {
            message: format!("tensor '{name}' size mismatch: got {}, planned {expected}", bytes.len()),
        });
    }
    let zeros = [0u8; 64];
    let pad = (align_64_u64(bytes.len() as u64) as usize) - bytes.len();
    out.write_all(bytes).map_err(|e| AprenderError::FormatError { message: format!("write '{name}': {e}") })?;
    if pad > 0 { out.write_all(&zeros[..pad]).map_err(|e| AprenderError::FormatError { message: format!("pad '{name}': {e}") })?; }
    Ok(())
}

#[rustfmt::skip]
fn encode_gguf_tensor_bytes(
    reader: &crate::format::gguf::GgufReader, t: &crate::format::gguf::GgufTensorMeta,
    canonical: &str, raw: &[u8], quantize: bool, shape: &[usize], num_elems: usize,
) -> Result<Vec<u8>> {
    let start = reader.data_offset.checked_add(t.offset as usize).unwrap_or(usize::MAX);
    if quantize {
        if let Some(res) = direct_stream_gguf_tensor_to_q4k(canonical, t.dtype, raw, start, shape, num_elems) {
            return res;
        }
        let (f32_data, sh) = reader.get_tensor_f32_from_slice(&t.name, raw)?;
        validate_tensor_values(canonical, &f32_data)?;
        return Ok(quantize_q4_k_matrix_parallel(&f32_data, &sh));
    }
    if let Some(res) = direct_stream_gguf_to_f32_bytes(canonical, t.dtype, raw, start, num_elems) {
        return res;
    }
    let (f32_data, _) = reader.get_tensor_f32_from_slice(&t.name, raw)?;
    validate_tensor_values(canonical, &f32_data)?;
    let mut bytes = Vec::with_capacity(f32_data.len() * 4);
    for &v in &f32_data { bytes.extend_from_slice(&v.to_le_bytes()); }
    Ok(bytes)
}

/// Stream-quantize a GGUF input directly to a Q4_K APR v2 file in ONE pass (zero tempfile!)
/// via `GgufReader::from_file_header` + mmap + Rayon direct Q8_0/F16/BF16 -> Q4_K/F32 (Q4-VERB-03).
#[rustfmt::skip]
pub(crate) fn streaming_quantize_gguf_to_q4k(input: &Path, output: &Path) -> Result<usize> {
    use crate::format::v2::{TensorDType, TensorIndexEntry};
    use std::io::Write;
    let reader = crate::format::gguf::GgufReader::from_file_header(input)?;
    let mapped = crate::bundle::MappedFile::open(input).map_err(|e| AprenderError::FormatError {
        message: format!("mmap '{}' failed: {e}", input.display()),
    })?;
    #[cfg(unix)]
    let _ = mapped.advise_sequential();
    let param_count = reader.tensors.iter().try_fold(0u64, |acc, m| {
        let n = m.dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).ok_or_else(|| {
            AprenderError::FormatError { message: format!("tensor '{}' shape overflows u64", m.name) }
        })?;
        acc.checked_add(n).ok_or_else(|| AprenderError::FormatError { message: "total GGUF param_count overflows u64".into() })
    })?;
    let meta = build_gguf_streaming_q4k_metadata(&reader, param_count);
    let has_embed = reader.tensors.iter().any(|t| matches!(Architecture::Qwen2.map_name(&t.name).as_str(), "model.embed_tokens.weight" | "embed_tokens.weight" | "token_embd.weight"));
    let lm_head_src = reader.tensors.iter().find(|t| matches!(Architecture::Qwen2.map_name(&t.name).as_str(), "lm_head.weight" | "output.weight"));
    let synth_lm_head = has_embed && match lm_head_src { None => true, Some(t) => is_gguf_tensor_nearly_all_zero(&reader, t, mapped.as_slice())? };
    let mut plan: Vec<(&crate::format::gguf::GgufTensorMeta, String, Vec<usize>, usize, bool, usize, bool)> = Vec::new();
    let mut entries: Vec<TensorIndexEntry> = Vec::new();
    let mut offset = 0u64;
    for t in &reader.tensors {
        let canonical = Architecture::Qwen2.map_name(&t.name);
        if synth_lm_head && matches!(canonical.as_str(), "lm_head.weight" | "output.weight") { continue; }
        let shape: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
        let num_elems: usize = shape.iter().copied().product();
        let quant = should_quantize_tensor(&canonical, &shape, num_elems);
        let size = if quant { expected_q4k_bytes(&shape, num_elems) } else { num_elems * 4 };
        let dtype = if quant { TensorDType::Q4K } else { TensorDType::F32 };
        entries.push(TensorIndexEntry::new(canonical.clone(), dtype, shape.clone(), offset, size as u64));
        offset += align_64_u64(size as u64);
        let synth = !quant && synth_lm_head && matches!(canonical.as_str(), "model.embed_tokens.weight" | "embed_tokens.weight" | "token_embd.weight");
        if synth {
            entries.push(TensorIndexEntry::new("lm_head.weight", TensorDType::F32, shape.clone(), offset, size as u64));
            offset += align_64_u64(size as u64);
        }
        plan.push((t, canonical, shape, num_elems, quant, size, synth));
    }
    let written = entries.len();
    let mut out = write_apr_v2_prefix(output, &meta, entries)?;
    for (t, canonical, shape, num_elems, quant, size, synth) in &plan {
        let bytes = encode_gguf_tensor_bytes(&reader, t, canonical, mapped.as_slice(), *quant, shape, *num_elems)?;
        write_aligned_tensor(&mut out, canonical, &bytes, *size)?;
        if *synth { write_aligned_tensor(&mut out, "lm_head.weight", &bytes, *size)?; }
    }
    out.flush().map_err(|e| AprenderError::FormatError { message: format!("flush '{}': {e}", output.display()) })?;
    Ok(written)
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
        let t = STREAMING_THRESHOLD_TEST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
        if t != u64::MAX {
            return t;
        }
    }
    std::env::var("APR_STREAMING_THRESHOLD")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(STREAMING_THRESHOLD_BYTES)
}

/// Test-only threshold override. `u64::MAX` means "no override, use env/default".
/// Tests that mutate this MUST serialize via `STREAMING_THRESHOLD_TEST_MUTEX`
/// to avoid races with any concurrently-running test.
#[cfg(test)]
pub(crate) static STREAMING_THRESHOLD_TEST_OVERRIDE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

/// Serializes tests that set `STREAMING_THRESHOLD_TEST_OVERRIDE`.
#[cfg(test)]
pub(crate) static STREAMING_THRESHOLD_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
            .map(|(n, e)| q4k_tensor_bytes(n, &e.shape))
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
