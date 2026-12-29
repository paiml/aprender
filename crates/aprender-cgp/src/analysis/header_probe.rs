//! Zero-VRAM `< 100 ms` model header probe for `.apr`, `.gguf`, and HuggingFace `config.json`.
//!
//! Reads only file metadata headers without loading tensor weights. Refuses loudly
//! (`Err`) on corrupt, truncated, or unrecognized formats — never guesses.

use super::header_probe_gguf::parse_gguf_header;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::Path;

const MAX_HEADER_READ_BYTES: usize = 4 * 1024 * 1024;

/// Recognized model artifact header formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    Apr,
    Gguf,
    HuggingFaceConfig,
}

/// Architecture metadata extracted from a model header without allocating VRAM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelHeaderMeta {
    pub format: ModelFormat,
    pub architecture: String,
    pub hidden_size: u64,
    pub num_layers: u64,
    pub num_attention_heads: u64,
    pub num_kv_heads: u64,
    pub vocab_size: u64,
    pub intermediate_size: Option<u64>,
    pub num_experts: Option<u64>,
    pub active_experts: Option<u64>,
    pub quant_bits: Option<f64>,
    pub file_size_bytes: u64,
    pub is_gdn_hybrid: bool,
}

/// Probe a model file or `config.json` from disk by reading only its header.
pub fn probe_file(path: &Path) -> Result<ModelHeaderMeta> {
    let meta =
        std::fs::metadata(path).with_context(|| format!("failed to stat {}", path.display()))?;
    let mut file =
        std::fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut buf = vec![0u8; (meta.len() as usize).min(MAX_HEADER_READ_BYTES)];
    file.read_exact(&mut buf)
        .with_context(|| format!("failed to read header {}", path.display()))?;
    probe_bytes(&buf, meta.len())
}

/// Probe an in-memory header buffer. Refuses corrupt, truncated, or unknown formats.
pub fn probe_bytes(bytes: &[u8], file_size_bytes: u64) -> Result<ModelHeaderMeta> {
    if bytes.len() < 4 {
        bail!(
            "header too short ({} bytes): cannot identify model format",
            bytes.len()
        );
    }
    if &bytes[0..4] == b"APR\0" || &bytes[0..4] == b"APR2" {
        return parse_apr_header(bytes, file_size_bytes);
    }
    if &bytes[0..4] == b"GGUF" {
        return parse_gguf_header(bytes, file_size_bytes);
    }
    if bytes.iter().copied().find(|b| !b.is_ascii_whitespace()) == Some(b'{') {
        let val: serde_json::Value =
            serde_json::from_slice(bytes).context("corrupt HuggingFace config.json")?;
        return meta_from_json(&val, ModelFormat::HuggingFaceConfig, file_size_bytes);
    }
    bail!(
        "unrecognized model header magic {:02x?}: expected APR\\0, APR2, GGUF, or JSON",
        &bytes[0..4]
    )
}

fn parse_apr_header(bytes: &[u8], file_size_bytes: u64) -> Result<ModelHeaderMeta> {
    if bytes.len() < 32 {
        bail!("truncated APR header: {} bytes (minimum 32)", bytes.len());
    }
    let meta_offset = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let meta_size = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
    if meta_offset < 32 || meta_size == 0 {
        bail!("invalid APR metadata bounds: offset={meta_offset}, size={meta_size}");
    }
    let end = meta_offset
        .checked_add(meta_size)
        .context("APR metadata offset+size overflow")?;
    if end > bytes.len() {
        bail!(
            "truncated APR metadata: need {end} bytes, buffer has {}",
            bytes.len()
        );
    }
    let val: serde_json::Value =
        serde_json::from_slice(&bytes[meta_offset..end]).context("corrupt APR JSON metadata")?;
    meta_from_json(&val, ModelFormat::Apr, file_size_bytes)
}

fn meta_from_json(
    val: &serde_json::Value,
    format: ModelFormat,
    file_size_bytes: u64,
) -> Result<ModelHeaderMeta> {
    let obj = val
        .as_object()
        .context("model metadata must be a JSON object")?;
    let u64_any = |ks: &[&str]| ks.iter().find_map(|k| obj.get(*k)?.as_u64());
    let hidden_size =
        u64_any(&["hidden_size", "n_embd", "d_model"]).context("missing 'hidden_size'")?;
    let num_layers = u64_any(&["num_hidden_layers", "num_layers", "n_layer"])
        .context("missing 'num_hidden_layers'")?;
    let num_attention_heads = u64_any(&["num_attention_heads", "n_head"]).unwrap_or(1);
    let arch = obj
        .get("model_type")
        .or_else(|| obj.get("architecture"))
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let lower = arch.to_ascii_lowercase();

    Ok(ModelHeaderMeta {
        format,
        architecture: arch,
        hidden_size,
        num_layers,
        num_attention_heads,
        num_kv_heads: u64_any(&["num_key_value_heads", "num_kv_heads"])
            .unwrap_or(num_attention_heads),
        vocab_size: u64_any(&["vocab_size"]).unwrap_or(0),
        intermediate_size: u64_any(&["intermediate_size", "n_inner"]),
        num_experts: u64_any(&["num_local_experts", "num_experts", "n_routed_experts"]),
        active_experts: u64_any(&["num_experts_per_tok", "active_experts"]),
        quant_bits: obj.get("quant_bits").and_then(|v| v.as_f64()),
        file_size_bytes,
        is_gdn_hybrid: lower.contains("qwen3_next")
            || lower.contains("deltanet")
            || obj.contains_key("linear_num_key_heads"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_apr_bytes(magic: &[u8; 4], json: &str) -> Vec<u8> {
        let mut buf = vec![0u8; 32];
        buf[0..4].copy_from_slice(magic);
        buf[4] = 2;
        buf[12..16].copy_from_slice(&32u32.to_le_bytes());
        buf[16..20].copy_from_slice(&(json.len() as u32).to_le_bytes());
        buf.extend_from_slice(json.as_bytes());
        buf
    }

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn test_probe_apr_valid_and_corrupt() {
        let meta = r#"{"architecture":"qwen2","hidden_size":3584,"num_layers":28,"num_attention_heads":28,"num_kv_heads":4,"vocab_size":152064,"quant_bits":4.5}"#;
        let buf = build_apr_bytes(b"APR\0", meta);
        let res = probe_bytes(&buf, buf.len() as u64).unwrap();
        assert_eq!(res.format, ModelFormat::Apr);
        assert_eq!(res.hidden_size, 3584);
        assert_eq!(res.num_layers, 28);
        assert_eq!(res.num_kv_heads, 4);

        // Truncated APR header must fail loudly
        assert!(probe_bytes(&buf[..20], 20).is_err());
        // Truncated metadata payload must fail loudly
        assert!(probe_bytes(&buf[..buf.len() - 5], buf.len() as u64).is_err());
    }

    #[test]
    fn test_probe_gguf_v3_valid_and_invalid_version() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&10u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        push_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, "llama");
        push_gguf_str(&mut buf, "llama.embedding_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4096u32.to_le_bytes());
        push_gguf_str(&mut buf, "llama.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&32u32.to_le_bytes());

        let res = probe_bytes(&buf, 8_000_000_000).unwrap();
        assert_eq!(res.format, ModelFormat::Gguf);
        assert_eq!(res.architecture, "llama");
        assert_eq!(res.hidden_size, 4096);
        assert_eq!(res.num_layers, 32);

        // Bad GGUF version (v99) must fail loudly
        buf[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(probe_bytes(&buf, 100).is_err());
    }

    #[test]
    fn test_probe_hf_config_and_unknown_magic_refusal() {
        let cfg = br#"{"model_type":"qwen3_next","hidden_size":2048,"num_hidden_layers":48,"num_attention_heads":16,"num_key_value_heads":2,"num_experts":128,"num_experts_per_tok":8}"#;
        let res = probe_bytes(cfg, cfg.len() as u64).unwrap();
        assert_eq!(res.format, ModelFormat::HuggingFaceConfig);
        assert!(res.is_gdn_hybrid);
        assert_eq!(res.num_experts, Some(128));

        // Missing required fields must fail loudly
        assert!(probe_bytes(br#"{"model_type":"llama"}"#, 22).is_err());
        // Unknown magic must fail loudly
        assert!(probe_bytes(b"NOPE12345678", 12).is_err());
    }
}
