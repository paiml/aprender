//! Bounded `pread` streaming weight loaders for SafeTensors and APR v2 (`#10234`).
//!
//! Reads ONLY file headers / tensor indices into RAM and streams one transformer
//! layer at a time through reusable byte and `f32` scratch buffers, advising the
//! Linux kernel with `POSIX_FADV_DONTNEED` after each tensor read so page cache
//! stays bounded inside tight cgroup v2 `MemoryMax` slices (e.g., 48 GiB on GB10).

use super::{find_safetensors_files, is_mtp_tensor_name, map_weight_name, Architecture};
use crate::error::{Error, Result};
use crate::tokenizer::HfTokenizer;
use crate::transformer::{Embedding, RMSNorm, TransformerConfig};
use crate::Tensor;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

/// Maximum header / metadata / tensor-index section size accepted from untrusted
/// model files before refusing allocation (64 MiB).
const MAX_HEADER_SECTION_BYTES: u64 = 64 * 1024 * 1024;

/// Read exact bytes at `offset` from `file` without changing the file cursor.
#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> Result<()> {
    file.read_exact_at(buf, offset).map_err(|e| {
        Error::Io(format!("pread failed at offset {offset} ({} bytes): {e}", buf.len()))
    })
}

#[cfg(not(unix))]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut cloned = file.try_clone().map_err(|e| Error::Io(e.to_string()))?;
    cloned.seek(SeekFrom::Start(offset)).map_err(|e| Error::Io(e.to_string()))?;
    cloned.read_exact(buf).map_err(|e| Error::Io(e.to_string()))
}

/// Advise the Linux kernel that `[offset, offset + len)` is no longer needed in
/// page cache (`POSIX_FADV_DONTNEED`). Best-effort: errors are ignored.
#[cfg(target_os = "linux")]
fn advise_dontneed(file: &File, offset: u64, len: u64) {
    if let Some(nz_len) = std::num::NonZeroU64::new(len) {
        let _ = rustix::fs::fadvise(file, offset, Some(nz_len), rustix::fs::Advice::DontNeed);
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_dontneed(_file: &File, _offset: u64, _len: u64) {}

/// Reusable per-layer FP32 scratch buffers (`#10234`).
///
/// Allocated ONCE before the layer loop and reused across all `0..num_hidden_layers`
/// so host RAM stays bounded to ~1 layer's weights instead of `num_layers` layers.
#[derive(Default)]
pub struct StreamingLayerScratch {
    /// Reusable raw file-byte buffer for `pread`.
    pub raw_buf: Vec<u8>,
    pub input_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_o: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub b_q: Option<Vec<f32>>,
    pub b_k: Option<Vec<f32>>,
    pub b_v: Option<Vec<f32>>,
}

impl StreamingLayerScratch {
    /// Create empty reusable scratch buffers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Unified streaming weight source for layer-by-layer NF4 GPU upload (`#10234`).
pub trait StreamingWeightSource {
    /// Load ONLY the global non-layer tensors: `embed_tokens`, final `norm`, and
    /// optional untied `lm_head` (`None` when tied to `embed_tokens`).
    ///
    /// # Errors
    /// Returns an error if required global tensors are missing, malformed, or non-finite.
    fn load_global_tensors(
        &self,
        config: &TransformerConfig,
    ) -> Result<(Embedding, RMSNorm, Option<Tensor>)>;

    /// Stream layer `layer_idx`'s tensors into reusable `scratch` buffers.
    ///
    /// # Errors
    /// Returns an error if any required layer tensor is missing, has wrong shape, or is non-finite.
    fn read_layer_into(
        &self,
        layer_idx: usize,
        config: &TransformerConfig,
        scratch: &mut StreamingLayerScratch,
    ) -> Result<()>;
}

#[derive(Debug, Clone)]
struct StTensorLoc {
    shard_idx: usize,
    abs_offset: u64,
    byte_len: usize,
    dtype: String,
    numel: usize,
}

/// Bounded `pread` streaming reader for SafeTensors model directories or single files.
pub struct StreamingSafetensorsReader {
    shards: Vec<File>,
    index: HashMap<String, StTensorLoc>,
}

impl StreamingSafetensorsReader {
    /// Open SafeTensors shard(s) and parse ONLY their JSON headers via `pread`.
    ///
    /// # Errors
    /// Returns an error if no SafeTensors files exist, headers are invalid, or
    /// required tensors / shapes do not match `config`.
    pub fn open(model_path: &Path, config: &TransformerConfig) -> Result<Self> {
        let st_files = find_safetensors_files(model_path)?;
        if st_files.is_empty() {
            return Err(Error::ConfigError(format!(
                "No SafeTensors files found in {}",
                model_path.display()
            )));
        }

        let mut shards = Vec::with_capacity(st_files.len());
        let mut raw_entries: Vec<(usize, String, u64, usize, String, usize)> = Vec::new();
        let mut all_names: Vec<String> = Vec::new();

        for (shard_idx, st_path) in st_files.iter().enumerate() {
            let file =
                parse_safetensors_shard(shard_idx, st_path, &mut all_names, &mut raw_entries)?;
            shards.push(file);
        }

        let arch = detect_arch_from_names(&all_names);
        let mut index = HashMap::with_capacity(raw_entries.len());
        for (shard_idx, raw_name, abs_offset, byte_len, dtype, numel) in raw_entries {
            let mapped = map_weight_name(&raw_name, arch);
            index.insert(mapped, StTensorLoc { shard_idx, abs_offset, byte_len, dtype, numel });
        }

        validate_streaming_index(|name| index.get(name).map(|e| e.numel), config)?;

        Ok(Self { shards, index })
    }

    /// Number of indexed tensors (excluding `__metadata__` and skipped MTP heads).
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.index.len()
    }

    /// Whether a canonical tensor name is present in the index.
    #[must_use]
    pub fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Read tensor `name` via `pread` into reusable `raw_buf` and decode into `f32_buf`.
    ///
    /// # Errors
    /// Returns an error if the tensor is missing, I/O fails, dtype is unsupported, or
    /// any element is NaN/Inf.
    pub fn read_tensor_f32_into(
        &self,
        name: &str,
        raw_buf: &mut Vec<u8>,
        f32_buf: &mut Vec<f32>,
    ) -> Result<()> {
        let loc = self
            .index
            .get(name)
            .ok_or_else(|| Error::ConfigError(format!("Missing tensor '{name}'")))?;
        let file = &self.shards[loc.shard_idx];
        raw_buf.resize(loc.byte_len, 0);
        read_exact_at(file, raw_buf, loc.abs_offset)?;
        advise_dontneed(file, loc.abs_offset, loc.byte_len as u64);

        decode_safetensors_bytes_into(name, &loc.dtype, loc.numel, raw_buf, f32_buf)?;
        validate_finite_slice(name, f32_buf)?;
        Ok(())
    }

    fn read_optional_tensor(
        &self,
        name: &str,
        raw_buf: &mut Vec<u8>,
        slot: &mut Option<Vec<f32>>,
    ) -> Result<()> {
        if self.index.contains_key(name) {
            let buf = slot.get_or_insert_with(Vec::new);
            self.read_tensor_f32_into(name, raw_buf, buf)?;
        } else {
            *slot = None;
        }
        Ok(())
    }
}

impl StreamingWeightSource for StreamingSafetensorsReader {
    fn load_global_tensors(
        &self,
        config: &TransformerConfig,
    ) -> Result<(Embedding, RMSNorm, Option<Tensor>)> {
        let mut raw_buf = Vec::new();
        let mut embed_f32 = Vec::new();
        self.read_tensor_f32_into("model.embed_tokens.weight", &mut raw_buf, &mut embed_f32)?;
        raw_buf.clear();
        raw_buf.shrink_to_fit();
        let embed_tokens = Embedding::from_weight(
            Tensor::from_vec(embed_f32, false),
            config.vocab_size,
            config.hidden_size,
        )?;

        let mut norm_f32 = Vec::new();
        self.read_tensor_f32_into("model.norm.weight", &mut raw_buf, &mut norm_f32)?;
        let norm = RMSNorm::from_weight(
            Tensor::from_vec(norm_f32, false),
            config.hidden_size,
            config.rms_norm_eps,
        )?;

        let lm_head = if self.index.contains_key("lm_head.weight") {
            let mut lm_f32 = Vec::new();
            self.read_tensor_f32_into("lm_head.weight", &mut raw_buf, &mut lm_f32)?;
            raw_buf.clear();
            raw_buf.shrink_to_fit();
            Some(Tensor::from_vec(lm_f32, false))
        } else {
            None
        };

        Ok((embed_tokens, norm, lm_head))
    }

    fn read_layer_into(
        &self,
        layer_idx: usize,
        _config: &TransformerConfig,
        scratch: &mut StreamingLayerScratch,
    ) -> Result<()> {
        let p = format!("model.layers.{layer_idx}");
        self.read_tensor_f32_into(
            &format!("{p}.input_layernorm.weight"),
            &mut scratch.raw_buf,
            &mut scratch.input_norm,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.post_attention_layernorm.weight"),
            &mut scratch.raw_buf,
            &mut scratch.post_attn_norm,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.self_attn.q_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_q,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.self_attn.k_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_k,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.self_attn.v_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_v,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.self_attn.o_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_o,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.mlp.gate_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_gate,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.mlp.up_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_up,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.mlp.down_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_down,
        )?;
        self.read_optional_tensor(
            &format!("{p}.self_attn.q_norm.weight"),
            &mut scratch.raw_buf,
            &mut scratch.q_norm,
        )?;
        self.read_optional_tensor(
            &format!("{p}.self_attn.k_norm.weight"),
            &mut scratch.raw_buf,
            &mut scratch.k_norm,
        )?;
        self.read_optional_tensor(
            &format!("{p}.self_attn.q_proj.bias"),
            &mut scratch.raw_buf,
            &mut scratch.b_q,
        )?;
        self.read_optional_tensor(
            &format!("{p}.self_attn.k_proj.bias"),
            &mut scratch.raw_buf,
            &mut scratch.b_k,
        )?;
        self.read_optional_tensor(
            &format!("{p}.self_attn.v_proj.bias"),
            &mut scratch.raw_buf,
            &mut scratch.b_v,
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct AprTensorLoc {
    abs_offset: u64,
    byte_len: usize,
    dtype: String,
    shape: Vec<usize>,
    numel: usize,
}

/// Bounded `pread` streaming reader for uncompressed APR v2 files (`#10234`).
///
/// Explicitly rejects compressed or encrypted APR v2 payloads with
/// [`Error::UnsupportedOperation`] because compressed payloads cannot be randomly
/// `pread` layer-by-layer without materializing the full file.
pub struct StreamingAprReader {
    file: File,
    metadata_json: serde_json::Value,
    index: HashMap<String, AprTensorLoc>,
}

impl StreamingAprReader {
    /// Open an APR v2 file, parsing ONLY its 64-byte header, metadata JSON, and
    /// tensor index via `pread`.
    ///
    /// # Errors
    /// Returns [`Error::UnsupportedOperation`] if the APR file is compressed or
    /// encrypted; returns [`Error::ConfigError`] / [`Error::Io`] on malformed files
    /// or missing/mismatched tensor shapes.
    pub fn open(apr_path: &Path, config: &TransformerConfig) -> Result<Self> {
        use aprender::format::v2::{AprV2Flags, AprV2Header, HEADER_SIZE_V2};

        let file = File::open(apr_path).map_err(|e| {
            Error::ConfigError(format!("Failed to open APR file '{}': {e}", apr_path.display()))
        })?;
        let file_len = file
            .metadata()
            .map_err(|e| {
                Error::Io(format!("Failed to stat APR file '{}': {e}", apr_path.display()))
            })?
            .len();
        let mut hdr_buf = [0u8; HEADER_SIZE_V2];
        read_exact_at(&file, &mut hdr_buf, 0)?;
        let header = AprV2Header::from_bytes(&hdr_buf).map_err(|e| {
            Error::ConfigError(format!("Invalid APR v2 header in '{}': {e}", apr_path.display()))
        })?;

        let flags = header.flags.bits();
        if (flags
            & (AprV2Flags::LZ4_COMPRESSED | AprV2Flags::ZSTD_COMPRESSED | AprV2Flags::ENCRYPTED))
            != 0
        {
            return Err(Error::UnsupportedOperation(format!(
                "APR file '{}' is compressed or encrypted (flags=0x{flags:04x}) and cannot be \
                 streamed layer-by-layer via pread; use an uncompressed APR v2 file or SafeTensors",
                apr_path.display()
            )));
        }

        let metadata_json = read_apr_metadata(&file, apr_path, &header, file_len)?;
        let entries = read_apr_index_entries(&file, apr_path, &header, file_len)?;
        let index = build_apr_tensor_index(apr_path, &header, file_len, entries)?;
        validate_streaming_index(|name| index.get(name).map(|e| e.numel), config)?;

        Ok(Self { file, metadata_json, index })
    }

    /// Extract embedded BPE tokenizer from the already-parsed APR header metadata
    /// without re-reading the multi-GB `.apr` payload (`#10234`).
    #[must_use]
    pub fn extract_embedded_tokenizer(&self) -> Option<HfTokenizer> {
        let vocab_array = self.metadata_json.get("tokenizer.vocabulary").or_else(|| {
            self.metadata_json.get("custom").and_then(|c| c.get("tokenizer.vocabulary"))
        })?;
        let vocab: Vec<String> =
            vocab_array.as_array()?.iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
        if vocab.is_empty() {
            return None;
        }
        let merges_val = self
            .metadata_json
            .get("tokenizer.merges")
            .or_else(|| self.metadata_json.get("custom").and_then(|c| c.get("tokenizer.merges")));
        let merges: Vec<(String, String)> = merges_val
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str()?.split_once(' '))
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        HfTokenizer::from_vocab_merges(&vocab, &merges).ok()
    }

    /// Read tensor `name` via `pread` into reusable `raw_buf` and dequantize into `f32_buf`.
    ///
    /// # Errors
    /// Returns an error if the tensor is missing, I/O fails, dequantization fails, or
    /// any element is NaN/Inf.
    pub fn read_tensor_f32_into(
        &self,
        name: &str,
        raw_buf: &mut Vec<u8>,
        f32_buf: &mut Vec<f32>,
    ) -> Result<()> {
        let loc = self
            .index
            .get(name)
            .ok_or_else(|| Error::ConfigError(format!("Missing tensor '{name}'")))?;
        raw_buf.resize(loc.byte_len, 0);
        read_exact_at(&self.file, raw_buf, loc.abs_offset)?;
        advise_dontneed(&self.file, loc.abs_offset, loc.byte_len as u64);

        aprender::serialization::apr::AprReader::dequantize_bytes_into(
            name, &loc.dtype, &loc.shape, raw_buf, f32_buf,
        )
        .map_err(|e| Error::ConfigError(format!("Failed to decode APR tensor '{name}': {e}")))?;
        if f32_buf.len() != loc.numel {
            return Err(Error::ConfigError(format!(
                "APR tensor '{name}' decoded length mismatch: expected {}, got {}",
                loc.numel,
                f32_buf.len()
            )));
        }
        validate_finite_slice(name, f32_buf)?;
        Ok(())
    }

    fn read_optional_tensor(
        &self,
        name: &str,
        raw_buf: &mut Vec<u8>,
        slot: &mut Option<Vec<f32>>,
    ) -> Result<()> {
        if self.index.contains_key(name) {
            let buf = slot.get_or_insert_with(Vec::new);
            self.read_tensor_f32_into(name, raw_buf, buf)?;
        } else {
            *slot = None;
        }
        Ok(())
    }
}

impl StreamingWeightSource for StreamingAprReader {
    fn load_global_tensors(
        &self,
        config: &TransformerConfig,
    ) -> Result<(Embedding, RMSNorm, Option<Tensor>)> {
        let mut raw_buf = Vec::new();
        let mut embed_f32 = Vec::new();
        self.read_tensor_f32_into("model.embed_tokens.weight", &mut raw_buf, &mut embed_f32)?;
        raw_buf.clear();
        raw_buf.shrink_to_fit();
        let embed_tokens = Embedding::from_weight(
            Tensor::from_vec(embed_f32, false),
            config.vocab_size,
            config.hidden_size,
        )?;

        let mut norm_f32 = Vec::new();
        self.read_tensor_f32_into("model.norm.weight", &mut raw_buf, &mut norm_f32)?;
        let norm = RMSNorm::from_weight(
            Tensor::from_vec(norm_f32, false),
            config.hidden_size,
            config.rms_norm_eps,
        )?;

        let lm_head = if self.index.contains_key("lm_head.weight") {
            let mut lm_f32 = Vec::new();
            self.read_tensor_f32_into("lm_head.weight", &mut raw_buf, &mut lm_f32)?;
            raw_buf.clear();
            raw_buf.shrink_to_fit();
            Some(Tensor::from_vec(lm_f32, false))
        } else {
            None
        };

        Ok((embed_tokens, norm, lm_head))
    }

    fn read_layer_into(
        &self,
        layer_idx: usize,
        _config: &TransformerConfig,
        scratch: &mut StreamingLayerScratch,
    ) -> Result<()> {
        let p = format!("model.layers.{layer_idx}");
        self.read_tensor_f32_into(
            &format!("{p}.input_layernorm.weight"),
            &mut scratch.raw_buf,
            &mut scratch.input_norm,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.post_attention_layernorm.weight"),
            &mut scratch.raw_buf,
            &mut scratch.post_attn_norm,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.self_attn.q_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_q,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.self_attn.k_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_k,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.self_attn.v_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_v,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.self_attn.o_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_o,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.mlp.gate_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_gate,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.mlp.up_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_up,
        )?;
        self.read_tensor_f32_into(
            &format!("{p}.mlp.down_proj.weight"),
            &mut scratch.raw_buf,
            &mut scratch.w_down,
        )?;
        self.read_optional_tensor(
            &format!("{p}.self_attn.q_norm.weight"),
            &mut scratch.raw_buf,
            &mut scratch.q_norm,
        )?;
        self.read_optional_tensor(
            &format!("{p}.self_attn.k_norm.weight"),
            &mut scratch.raw_buf,
            &mut scratch.k_norm,
        )?;
        self.read_optional_tensor(
            &format!("{p}.self_attn.q_proj.bias"),
            &mut scratch.raw_buf,
            &mut scratch.b_q,
        )?;
        self.read_optional_tensor(
            &format!("{p}.self_attn.k_proj.bias"),
            &mut scratch.raw_buf,
            &mut scratch.b_k,
        )?;
        self.read_optional_tensor(
            &format!("{p}.self_attn.v_proj.bias"),
            &mut scratch.raw_buf,
            &mut scratch.b_v,
        )?;
        Ok(())
    }
}

fn parse_safetensors_shard(
    shard_idx: usize,
    st_path: &Path,
    all_names: &mut Vec<String>,
    raw_entries: &mut Vec<(usize, String, u64, usize, String, usize)>,
) -> Result<File> {
    let file = File::open(st_path)
        .map_err(|e| Error::ConfigError(format!("Failed to open {}: {e}", st_path.display())))?;
    let file_len = file
        .metadata()
        .map_err(|e| Error::Io(format!("Failed to stat {}: {e}", st_path.display())))?
        .len();
    let mut len_buf = [0u8; 8];
    read_exact_at(&file, &mut len_buf, 0)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > MAX_HEADER_SECTION_BYTES {
        return Err(Error::ConfigError(format!(
            "SafeTensors header exceeds 64 MiB in {}",
            st_path.display()
        )));
    }
    let data_base = 8u64
        .checked_add(header_len)
        .ok_or_else(|| Error::ConfigError("SafeTensors data_base overflow".into()))?;
    if data_base > file_len {
        return Err(Error::ConfigError(format!(
            "SafeTensors header ({data_base} bytes) exceeds file length ({file_len} bytes) in {}",
            st_path.display()
        )));
    }
    let header_len_usize = usize::try_from(header_len).map_err(|_| {
        Error::ConfigError(format!("SafeTensors header too large in {}", st_path.display()))
    })?;
    let mut hdr_buf = vec![0u8; header_len_usize];
    read_exact_at(&file, &mut hdr_buf, 8)?;
    let hdr_json: serde_json::Value = serde_json::from_slice(&hdr_buf).map_err(|e| {
        Error::ConfigError(format!("Invalid SafeTensors header JSON in {}: {e}", st_path.display()))
    })?;
    let obj = hdr_json.as_object().ok_or_else(|| {
        Error::ConfigError(format!(
            "SafeTensors header is not a JSON object in {}",
            st_path.display()
        ))
    })?;

    for (name, val) in obj {
        if name == "__metadata__" || is_mtp_tensor_name(name) {
            continue;
        }
        let (abs_offset, byte_len, dtype, numel) =
            parse_safetensors_tensor_entry(name, val, data_base, file_len, st_path)?;
        all_names.push(name.clone());
        raw_entries.push((shard_idx, name.clone(), abs_offset, byte_len, dtype, numel));
    }
    Ok(file)
}

fn parse_safetensors_tensor_entry(
    name: &str,
    val: &serde_json::Value,
    data_base: u64,
    file_len: u64,
    st_path: &Path,
) -> Result<(u64, usize, String, usize)> {
    let dtype = val
        .get("dtype")
        .and_then(|v| v.as_str())
        .ok_or_else(|| Error::ConfigError(format!("Missing dtype for '{name}'")))?
        .to_string();
    let shape: Vec<usize> = val
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error::ConfigError(format!("Missing shape for '{name}'")))?
        .iter()
        .map(|d| {
            d.as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| Error::ConfigError(format!("Invalid shape dim for '{name}'")))
        })
        .collect::<Result<Vec<_>>>()?;
    let numel = checked_numel(name, &shape)?;
    let offsets = val
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 2)
        .ok_or_else(|| Error::ConfigError(format!("Missing data_offsets for '{name}'")))?;
    let begin = offsets[0]
        .as_u64()
        .ok_or_else(|| Error::ConfigError(format!("Invalid begin offset for '{name}'")))?;
    let end = offsets[1]
        .as_u64()
        .ok_or_else(|| Error::ConfigError(format!("Invalid end offset for '{name}'")))?;
    let byte_len_u64 = end
        .checked_sub(begin)
        .ok_or_else(|| Error::ConfigError(format!("Negative data_offsets range for '{name}'")))?;
    let byte_len = usize::try_from(byte_len_u64)
        .map_err(|_| Error::ConfigError(format!("Tensor '{name}' byte_len exceeds usize")))?;
    let abs_offset = data_base
        .checked_add(begin)
        .ok_or_else(|| Error::ConfigError(format!("Tensor '{name}' offset overflow")))?;
    if !abs_offset.checked_add(byte_len_u64).is_some_and(|tail| tail <= file_len) {
        return Err(Error::ConfigError(format!(
            "Tensor '{name}' byte range [{abs_offset}..+{byte_len_u64}) exceeds \
             file length {file_len} in {}",
            st_path.display()
        )));
    }
    if let Some(elem_width) = safetensors_dtype_width(&dtype) {
        let expected_bytes = numel
            .checked_mul(elem_width)
            .ok_or_else(|| Error::ConfigError(format!("Tensor '{name}' byte length overflow")))?;
        if byte_len != expected_bytes {
            return Err(Error::ConfigError(format!(
                "Tensor '{name}' ({dtype}) byte length mismatch: expected \
                 {expected_bytes} bytes for {numel} elements, got {byte_len}"
            )));
        }
    }
    Ok((abs_offset, byte_len, dtype, numel))
}

fn read_apr_metadata(
    file: &File,
    apr_path: &Path,
    header: &aprender::format::v2::AprV2Header,
    file_len: u64,
) -> Result<serde_json::Value> {
    let meta_size_u64 = u64::from(header.metadata_size);
    if meta_size_u64 > MAX_HEADER_SECTION_BYTES {
        return Err(Error::ConfigError(format!(
            "APR v2 metadata section ({meta_size_u64} bytes) exceeds 64 MiB cap in '{}'",
            apr_path.display()
        )));
    }
    if !header.metadata_offset.checked_add(meta_size_u64).is_some_and(|end| end <= file_len) {
        return Err(Error::ConfigError(format!(
            "APR v2 metadata section [{0}..+{meta_size_u64}) exceeds file length {file_len} in '{1}'",
            header.metadata_offset,
            apr_path.display()
        )));
    }
    let meta_size = header.metadata_size as usize;
    if meta_size == 0 {
        return Ok(serde_json::Value::Object(serde_json::Map::new()));
    }
    let mut meta_buf = vec![0u8; meta_size];
    read_exact_at(file, &mut meta_buf, header.metadata_offset)?;
    serde_json::from_slice(&meta_buf).map_err(|e| {
        Error::ConfigError(format!("Invalid APR v2 metadata JSON in '{}': {e}", apr_path.display()))
    })
}

fn read_apr_index_entries(
    file: &File,
    apr_path: &Path,
    header: &aprender::format::v2::AprV2Header,
    file_len: u64,
) -> Result<Vec<aprender::format::v2::TensorIndexEntry>> {
    use aprender::format::v2::TensorIndexEntry;

    if header.data_offset > file_len {
        return Err(Error::ConfigError(format!(
            "APR v2 data_offset ({}) exceeds file length ({file_len}) in '{}'",
            header.data_offset,
            apr_path.display()
        )));
    }
    let idx_len_u64 =
        header.data_offset.checked_sub(header.tensor_index_offset).ok_or_else(|| {
            Error::ConfigError("APR v2 data_offset precedes tensor_index_offset".into())
        })?;
    if idx_len_u64 > MAX_HEADER_SECTION_BYTES {
        return Err(Error::ConfigError(format!(
            "APR v2 tensor index ({idx_len_u64} bytes) exceeds 64 MiB cap in '{}'",
            apr_path.display()
        )));
    }
    let idx_len = usize::try_from(idx_len_u64)
        .map_err(|_| Error::ConfigError("APR v2 tensor index size exceeds usize".into()))?;
    let mut idx_buf = vec![0u8; idx_len];
    read_exact_at(file, &mut idx_buf, header.tensor_index_offset)?;

    let bounded_cap = (header.tensor_count as usize).min(idx_len);
    let mut entries = Vec::with_capacity(bounded_cap);
    let mut pos = 0usize;
    for _ in 0..header.tensor_count {
        let (entry, consumed) = TensorIndexEntry::from_bytes(&idx_buf[pos..])
            .map_err(|e| Error::ConfigError(format!("Invalid APR v2 tensor index entry: {e}")))?;
        pos += consumed;
        entries.push(entry);
    }
    Ok(entries)
}

fn build_apr_tensor_loc(
    apr_path: &Path,
    data_offset: u64,
    file_len: u64,
    mapped: &str,
    entry: aprender::format::v2::TensorIndexEntry,
) -> Result<AprTensorLoc> {
    let numel = checked_numel(mapped, &entry.shape)?;
    if entry.size == 0 && numel > 0 {
        return Err(Error::ConfigError(format!(
            "APR tensor '{mapped}' has 0 payload bytes for non-empty shape {:?}",
            entry.shape
        )));
    }
    let abs_offset = data_offset
        .checked_add(entry.offset)
        .ok_or_else(|| Error::ConfigError(format!("APR offset overflow for '{mapped}'")))?;
    if !abs_offset.checked_add(entry.size).is_some_and(|end| end <= file_len) {
        return Err(Error::ConfigError(format!(
            "APR tensor '{mapped}' byte range [{abs_offset}..+{0}) exceeds file length \
             {file_len} in '{1}'",
            entry.size,
            apr_path.display()
        )));
    }
    let byte_len = usize::try_from(entry.size)
        .map_err(|_| Error::ConfigError(format!("APR tensor '{mapped}' size exceeds usize")))?;
    Ok(AprTensorLoc {
        abs_offset,
        byte_len,
        dtype: format!("{:?}", entry.dtype),
        shape: entry.shape,
        numel,
    })
}

fn build_apr_tensor_index(
    apr_path: &Path,
    header: &aprender::format::v2::AprV2Header,
    file_len: u64,
    entries: Vec<aprender::format::v2::TensorIndexEntry>,
) -> Result<HashMap<String, AprTensorLoc>> {
    let is_gguf_names = entries.iter().any(|e| e.name == "token_embd.weight");
    let map_name = |raw: &str| {
        if is_gguf_names {
            map_weight_name(raw, Architecture::Gguf)
        } else {
            raw.to_string()
        }
    };
    let embed_shape = entries
        .iter()
        .find(|e| e.size > 0 && map_name(&e.name) == "model.embed_tokens.weight")
        .map(|e| e.shape.clone());

    let mut index = HashMap::with_capacity(entries.len());
    for entry in entries {
        if is_mtp_tensor_name(&entry.name) {
            continue;
        }
        let mapped = map_name(&entry.name);
        // Drop 0-byte tied lm_head placeholder when embed_tokens has matching shape (#2441).
        if entry.size == 0
            && mapped == "lm_head.weight"
            && embed_shape.as_deref() == Some(entry.shape.as_slice())
        {
            continue;
        }
        let loc = build_apr_tensor_loc(apr_path, header.data_offset, file_len, &mapped, entry)?;
        index.insert(mapped, loc);
    }
    Ok(index)
}

fn detect_arch_from_names(names: &[String]) -> Architecture {
    if names.iter().any(|n| n == "token_embd.weight") {
        Architecture::Gguf
    } else if names.iter().any(|n| n.starts_with("roberta.") || n.starts_with("encoder.")) {
        Architecture::RoBERTa
    } else if names.iter().any(|n| n.contains("self_attn.q_proj.bias")) {
        Architecture::Qwen2
    } else {
        Architecture::Llama
    }
}

fn checked_numel(name: &str, shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| {
        Error::ConfigError(format!("Shape product overflow for tensor '{name}': {shape:?}"))
    })
}

fn safetensors_dtype_width(dtype: &str) -> Option<usize> {
    match dtype {
        "F32" | "I32" => Some(4),
        "F16" | "BF16" => Some(2),
        _ => None,
    }
}

fn decode_safetensors_bytes_into(
    name: &str,
    dtype: &str,
    expected_numel: usize,
    raw: &[u8],
    out: &mut Vec<f32>,
) -> Result<()> {
    let elem_width = safetensors_dtype_width(dtype).ok_or_else(|| {
        Error::ConfigError(format!("Unsupported SafeTensors dtype '{dtype}' for tensor '{name}'"))
    })?;
    let expected_bytes = expected_numel
        .checked_mul(elem_width)
        .ok_or_else(|| Error::ConfigError(format!("Byte length overflow for tensor '{name}'")))?;
    if raw.len() != expected_bytes {
        return Err(Error::ConfigError(format!(
            "SafeTensors byte length mismatch for '{name}' ({dtype}): expected {expected_bytes} \
             bytes for {expected_numel} elements, got {}",
            raw.len()
        )));
    }

    out.clear();
    out.reserve(expected_numel);
    match dtype {
        "F32" => {
            for chunk in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*chunk));
            }
        }
        "F16" => {
            for chunk in raw.as_chunks::<2>().0 {
                out.push(half::f16::from_bits(u16::from_le_bytes(*chunk)).to_f32());
            }
        }
        "BF16" => {
            for chunk in raw.as_chunks::<2>().0 {
                out.push(half::bf16::from_bits(u16::from_le_bytes(*chunk)).to_f32());
            }
        }
        "I32" => {
            for chunk in raw.as_chunks::<4>().0 {
                out.push(i32::from_le_bytes(*chunk) as f32);
            }
        }
        _ => unreachable!("checked by safetensors_dtype_width"),
    }
    if out.len() != expected_numel {
        return Err(Error::ConfigError(format!(
            "SafeTensors decoded length mismatch for '{name}': expected {expected_numel}, got {}",
            out.len()
        )));
    }
    Ok(())
}

fn validate_finite_slice(name: &str, data: &[f32]) -> Result<()> {
    if let Some((idx, &val)) = data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(Error::ConfigError(format!(
            "Non-finite weight value ({val}) in tensor '{name}' at index {idx}"
        )));
    }
    Ok(())
}

fn checked_dim_mul(a: usize, b: usize, label: &str) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| {
        Error::ConfigError(format!("Config dimension product overflow for {label}: {a} * {b}"))
    })
}

fn validate_streaming_index(
    numel_of: impl Fn(&str) -> Option<usize>,
    config: &TransformerConfig,
) -> Result<()> {
    let hidden = config.hidden_size;
    let head_dim = config.head_dim();
    let q_dim = checked_dim_mul(config.num_attention_heads, head_dim, "q_dim")?;
    let kv_hidden = checked_dim_mul(config.num_kv_heads, head_dim, "kv_hidden")?;
    let inter = config.intermediate_size;
    let vocab = config.vocab_size;

    let vocab_hidden = checked_dim_mul(vocab, hidden, "vocab * hidden")?;
    let q_hidden = checked_dim_mul(q_dim, hidden, "q_dim * hidden")?;
    let kv_proj = checked_dim_mul(kv_hidden, hidden, "kv_hidden * hidden")?;
    let inter_hidden = checked_dim_mul(inter, hidden, "intermediate * hidden")?;

    let check_req = |name: &str, expected: usize| -> Result<()> {
        let actual = numel_of(name).ok_or_else(|| Error::ConfigError(format!("Missing {name}")))?;
        if actual != expected {
            return Err(Error::ConfigError(format!(
                "Shape mismatch for '{name}': expected {expected} elements, got {actual}"
            )));
        }
        Ok(())
    };

    let check_opt = |name: &str, expected: usize| -> Result<()> {
        if let Some(actual) = numel_of(name) {
            if actual != expected {
                return Err(Error::ConfigError(format!(
                    "Shape mismatch for optional '{name}': expected {expected} elements, got {actual}"
                )));
            }
        }
        Ok(())
    };

    check_req("model.embed_tokens.weight", vocab_hidden)?;
    check_req("model.norm.weight", hidden)?;
    check_opt("lm_head.weight", vocab_hidden)?;

    for i in 0..config.num_hidden_layers {
        let p = format!("model.layers.{i}");
        check_req(&format!("{p}.input_layernorm.weight"), hidden)?;
        check_req(&format!("{p}.post_attention_layernorm.weight"), hidden)?;
        check_req(&format!("{p}.self_attn.q_proj.weight"), q_hidden)?;
        check_req(&format!("{p}.self_attn.k_proj.weight"), kv_proj)?;
        check_req(&format!("{p}.self_attn.v_proj.weight"), kv_proj)?;
        check_req(&format!("{p}.self_attn.o_proj.weight"), q_hidden)?;
        check_req(&format!("{p}.mlp.gate_proj.weight"), inter_hidden)?;
        check_req(&format!("{p}.mlp.up_proj.weight"), inter_hidden)?;
        check_req(&format!("{p}.mlp.down_proj.weight"), inter_hidden)?;
        check_opt(&format!("{p}.self_attn.q_norm.weight"), head_dim)?;
        check_opt(&format!("{p}.self_attn.k_norm.weight"), head_dim)?;
        check_opt(&format!("{p}.self_attn.q_proj.bias"), q_dim)?;
        check_opt(&format!("{p}.self_attn.k_proj.bias"), kv_hidden)?;
        check_opt(&format!("{p}.self_attn.v_proj.bias"), kv_hidden)?;
    }

    Ok(())
}
