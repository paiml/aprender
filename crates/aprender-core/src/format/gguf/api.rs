//! GGUF high-level API (load, tokenizer, model config)

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::Result;

use super::{GgufReader, TensorDataMap};

/// Load GGUF file and extract all tensors as F32
pub fn load_gguf_tensors<P: AsRef<Path>>(path: P) -> Result<TensorDataMap> {
    let reader = GgufReader::from_file(path)?;
    reader.get_all_tensors_f32()
}

/// Tokenizer data extracted from GGUF file
#[derive(Debug, Clone, Default)]
pub struct GgufTokenizer {
    /// Vocabulary tokens (indexed by token ID)
    pub vocabulary: Vec<String>,
    /// BPE merge rules (PMAT-171) - "token1 token2" strings for encoding
    pub merges: Vec<String>,
    /// Tokenizer model type (e.g., "llama", "gpt2")
    pub model_type: Option<String>,
    /// BOS (beginning of sequence) token ID
    pub bos_token_id: Option<u32>,
    /// EOS (end of sequence) token ID
    pub eos_token_id: Option<u32>,
    /// Model architecture (e.g., "llama", "qwen2")
    pub architecture: Option<String>,
    /// Model name from metadata
    pub model_name: Option<String>,
    /// GH-253: Per-token type array (1=normal, 3=special, etc.)
    pub token_type: Vec<i32>,
    /// GH-253: Padding token ID
    pub padding_token_id: Option<u32>,
    /// GH-253: Whether to add BOS token
    pub add_bos_token: Option<bool>,
    /// GH-253: Chat template (Jinja2 format)
    pub chat_template: Option<String>,
    /// GH-277: Pre-tokenizer type (e.g., "default", "gpt-2", "qwen2")
    /// Preserved for GGUF→APR→GGUF round-trip fidelity
    pub pre_type: Option<String>,
    /// GH-366: SentencePiece token scores (log probabilities, parallel to vocabulary)
    /// Used by Unigram models for Viterbi encoding
    pub scores: Vec<f32>,
}

impl GgufTokenizer {
    /// Check if tokenizer has a valid vocabulary
    #[must_use]
    pub fn has_vocabulary(&self) -> bool {
        !self.vocabulary.is_empty()
    }

    /// Get vocabulary size
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocabulary.len()
    }
}

/// Transformer model configuration extracted from GGUF metadata
/// CRITICAL for APR inference - must match realizar::apr::AprMetadata
///
/// # Bounds (model-metadata-bounds-v1.yaml)
///
/// | Field                  | Min   | Max         |
/// |------------------------|-------|-------------|
/// | hidden_size            | 1     | 65,536      |
/// | num_layers             | 1     | 256         |
/// | num_heads              | 1     | 256         |
/// | num_kv_heads           | 1     | 256         |
/// | vocab_size             | 1     | 1,000,000   |
/// | intermediate_size      | 1     | 262,144     |
/// | max_position_embeddings| 0     | 2,097,152   |
/// | rope_theta             | 1.0   | 100,000,000 |
/// | eps                    | 1e-10 | 0.01        |
#[derive(Debug, Clone, Default)]
pub struct GgufModelConfig {
    /// Model architecture family (e.g., "llama", "qwen2", "phi")
    pub architecture: Option<String>,
    /// HuggingFace class name from `config.json::architectures[0]`
    /// (e.g., "Qwen2ForCausalLM"). PMAT-690 P0-K: stamped by `apr convert`
    /// so downstream `apr pretrain --init` propagates it into the trained
    /// checkpoint's metadata.
    pub hf_architecture: Option<String>,
    /// HuggingFace `config.json::model_type` (e.g., "qwen2"). PMAT-690 P0-K.
    pub hf_model_type: Option<String>,
    /// Hidden dimension size (embedding_length)
    pub hidden_size: Option<usize>,
    /// Number of transformer layers (block_count)
    pub num_layers: Option<usize>,
    /// Number of attention heads
    pub num_heads: Option<usize>,
    /// Number of key-value heads (for GQA)
    pub num_kv_heads: Option<usize>,
    /// Vocabulary size
    pub vocab_size: Option<usize>,
    /// FFN intermediate dimension
    pub intermediate_size: Option<usize>,
    /// Maximum context length
    pub max_position_embeddings: Option<usize>,
    /// RoPE theta for position encoding
    pub rope_theta: Option<f32>,
    /// RMS norm epsilon
    pub rms_norm_eps: Option<f32>,
    /// RoPE type: 0=NORM (adjacent pairs), 2=NEOX (split halves)
    /// CORRECTNESS-011: Qwen2.5 models require rope_type=2 (NEOX style)
    pub rope_type: Option<u32>,
    /// Explicit head dimension (overrides hidden_size / num_heads)
    pub head_dim: Option<usize>,
    /// Number of MoE experts
    pub num_experts: Option<usize>,
    /// Number of experts selected per token
    pub num_experts_per_tok: Option<usize>,
    /// MoE expert intermediate/FFN dimension
    pub moe_intermediate_size: Option<usize>,
    /// Hybrid linear-attention hyperparameters (Qwen3.5 Gated DeltaNet) copied
    /// verbatim from `config.json` (`text_config` merged): `linear_*`,
    /// `full_attention_interval`, `partial_rotary_factor`, `mrope_section`,
    /// `mtp_num_hidden_layers`. Stored as APR custom `linear_attn_hparams` so
    /// `apr export --format gguf` can write the `qwen35.ssm.*` keys (#4418).
    pub linear_attn_hparams: Option<serde_json::Map<String, serde_json::Value>>,
}

impl GgufModelConfig {
    /// Validate config values against model-metadata-bounds-v1.yaml.
    ///
    /// Warns on out-of-bounds values (does not error — aprender is the import
    /// pipeline, not the inference validator). Realizar's `ValidatedModelConfig`
    /// is the hard gate.
    pub fn warn_out_of_bounds(&self) {
        contract_pre_architecture_config_invariants!();
        Self::check_usize_bound(self.hidden_size, 1, 65_536, "hidden_size");
        Self::check_usize_bound(self.num_layers, 1, 256, "num_layers");
        Self::check_usize_bound(self.num_heads, 1, 256, "num_heads");
        Self::check_usize_bound(self.num_kv_heads, 1, 256, "num_kv_heads");
        Self::check_usize_bound(self.vocab_size, 1, 1_000_000, "vocab_size");
        Self::check_usize_bound(self.intermediate_size, 1, 262_144, "intermediate_size");
        Self::check_usize_bound(
            self.max_position_embeddings,
            0,
            2_097_152,
            "max_position_embeddings",
        );

        if let Some(theta) = self.rope_theta {
            if theta > 0.0 && theta < 1.0 {
                eprintln!(
                    "Warning: rope_theta {theta} below minimum 1.0 (model-metadata-bounds-v1)"
                );
            }
            if theta > 100_000_000.0 {
                eprintln!(
                    "Warning: rope_theta {theta} exceeds max 100000000.0 (model-metadata-bounds-v1)"
                );
            }
        }

        if let Some(eps) = self.rms_norm_eps {
            if eps > 0.0 && eps < 1e-10 {
                eprintln!(
                    "Warning: rms_norm_eps {eps} below minimum 1e-10 (model-metadata-bounds-v1)"
                );
            }
            if eps > 0.01 {
                eprintln!(
                    "Warning: rms_norm_eps {eps} exceeds max 0.01 (model-metadata-bounds-v1)"
                );
            }
        }
        contract_post_architecture_config_invariants!(&());
    }

    fn check_usize_bound(value: Option<usize>, min: usize, max: usize, field: &str) {
        if let Some(v) = value {
            if v < min {
                eprintln!("Warning: {field} {v} below minimum {min} (model-metadata-bounds-v1)");
            }
            if v > max {
                eprintln!("Warning: {field} {v} exceeds max {max} (model-metadata-bounds-v1)");
            }
        }
    }
}

/// Result of loading a GGUF file with full tokenizer data and model config
#[derive(Debug)]
pub struct GgufLoadResult {
    /// Tensor data (name -> (data, shape))
    pub tensors: TensorDataMap,
    /// Tokenizer data extracted from GGUF metadata
    pub tokenizer: GgufTokenizer,
    /// Model configuration (CRITICAL for inference)
    pub model_config: GgufModelConfig,
}

/// PMAT-114: Infer RoPE type from GGUF architecture (2=NEOX for Qwen family, 0=NORM default).
pub(crate) fn infer_rope_type_from_arch(arch: Option<&str>) -> Option<u32> {
    Some(match arch {
        Some("qwen2" | "qwen2.5" | "qwen" | "qwen3" | "qwen4exp") => 2,
        _ => 0,
    })
}

/// Load GGUF file and extract tensors, tokenizer, AND model config
///
/// This is the preferred method for GGUF import as it preserves
/// the vocabulary and model config needed for text generation.
pub fn load_gguf_with_tokenizer<P: AsRef<Path>>(path: P) -> Result<GgufLoadResult> {
    let reader = GgufReader::from_file(path)?;

    let tensors = reader.get_all_tensors_f32()?;

    let (tokenizer, model_config) = tokenizer_and_config(&reader);

    Ok(GgufLoadResult {
        tensors,
        tokenizer,
        model_config,
    })
}

/// Read the tokenizer and model config of a GGUF from its header, no tensor payload.
///
/// The same values [`load_gguf_with_tokenizer`] returns beside the tensors.
pub(crate) fn load_gguf_tokenizer_and_config(
    path: &Path,
) -> Result<(GgufTokenizer, GgufModelConfig)> {
    super::MappedGguf::open(path).map(|file| tokenizer_and_config(file.reader()))
}

fn tokenizer_and_config(reader: &GgufReader) -> (GgufTokenizer, GgufModelConfig) {
    // PMAT-171: Extract both vocabulary and BPE merges for standalone APR encoding
    let tokenizer = GgufTokenizer {
        vocabulary: reader.vocabulary().unwrap_or_default(),
        merges: reader.merges().unwrap_or_default(),
        model_type: reader.tokenizer_model(),
        bos_token_id: reader.bos_token_id(),
        eos_token_id: reader.eos_token_id(),
        architecture: reader.architecture(),
        model_name: reader.model_name(),
        pre_type: reader.pre_tokenizer_type(),
        ..Default::default()
    };

    // PMAT-114: Infer rope_type from architecture
    let arch = reader.architecture();
    let rope_type = infer_rope_type_from_arch(arch.as_deref());

    let model_config = GgufModelConfig {
        architecture: arch,
        // PMAT-690 P0-K: GGUF source has no `architectures[0]` field; leave
        // None. The HF→APR import path (load_model_config_from_json) is the
        // only producer that populates these.
        hf_architecture: None,
        hf_model_type: None,
        hidden_size: reader.hidden_size(),
        num_layers: reader.num_layers(),
        num_heads: reader.num_heads(),
        num_kv_heads: reader.num_kv_heads(),
        vocab_size: reader.vocab_size(),
        intermediate_size: reader.intermediate_size(),
        max_position_embeddings: reader.context_length(),
        rope_theta: reader.rope_theta(),
        rms_norm_eps: reader.rms_norm_eps(),
        rope_type,
        head_dim: None,
        num_experts: None,
        num_experts_per_tok: None,
        moe_intermediate_size: None,
        linear_attn_hparams: None,
    };

    (tokenizer, model_config)
}

/// Raw tensor data with quantization preserved
#[derive(Debug, Clone)]
pub struct GgufRawTensor {
    /// Raw bytes (Q4K/Q6K super-blocks, or F32/F16 data)
    pub data: Vec<u8>,
    /// Tensor shape
    pub shape: Vec<usize>,
    /// GGML dtype: 0=F32, 1=F16, 2=Q4_0, 3=Q4_1, 8=Q8_0, 10=Q2_K, 11=Q3_K, 12=Q4_K, 13=Q5_K, 14=Q6_K
    pub dtype: u32,
}

/// Result of loading GGUF with raw quantized tensors
#[derive(Debug)]
pub struct GgufRawLoadResult {
    /// Tensors with raw bytes (preserving Q4K/Q6K quantization)
    pub tensors: BTreeMap<String, GgufRawTensor>,
    /// Extracted tokenizer
    pub tokenizer: GgufTokenizer,
    /// Model configuration
    pub model_config: GgufModelConfig,
    /// Raw GGUF KV metadata, stringified for display.
    /// Contract: apr-inspect-metadata-propagation-v1 F-INSPECT-META-001 (paiml/aprender#622).
    /// Keys are on-disk GGUF names (e.g., qwen2.embedding_length) — never fabricated.
    pub raw_metadata: BTreeMap<String, String>,
    /// Every GGUF header key with its typed value (APR-EMBED-001 EG-6b), so
    /// an import can record the header for a verbatim GGUF export.
    pub typed_metadata: BTreeMap<String, super::types::GgufValue>,
}

/// Load GGUF with raw quantized tensors (preserves Q4K for GPU inference)
///
/// The Q4K bytes are stored directly in APR and used by GPU kernels.
pub fn load_gguf_raw<P: AsRef<Path>>(path: P) -> Result<GgufRawLoadResult> {
    let reader = GgufReader::from_file(path)?;

    let raw_tensors = reader.get_all_tensors_raw()?;
    let mut tensors = BTreeMap::new();
    for (name, (data, shape, dtype)) in raw_tensors {
        tensors.insert(name, GgufRawTensor { data, shape, dtype });
    }

    // PMAT-171: Extract both vocabulary and BPE merges for standalone APR encoding
    // GH-253: Also extract token_type, padding_token_id, add_bos_token, chat_template
    // for GGUF→APR→GGUF round-trip fidelity
    let tokenizer = GgufTokenizer {
        vocabulary: reader.vocabulary().unwrap_or_else(Vec::new),
        merges: reader.merges().unwrap_or_else(Vec::new),
        model_type: reader.tokenizer_model(),
        bos_token_id: reader.bos_token_id(),
        eos_token_id: reader.eos_token_id(),
        architecture: reader.architecture(),
        model_name: reader.model_name(),
        token_type: reader.token_type().unwrap_or_default(),
        padding_token_id: reader.padding_token_id(),
        add_bos_token: reader.add_bos_token(),
        chat_template: reader.chat_template(),
        pre_type: reader.pre_tokenizer_type(),
        scores: Vec::new(),
    };

    // PMAT-114: Infer rope_type from architecture
    let arch = reader.architecture();
    let rope_type = infer_rope_type_from_arch(arch.as_deref());

    let model_config = GgufModelConfig {
        architecture: arch,
        // PMAT-690 P0-K: GGUF source has no `architectures[0]` field.
        hf_architecture: None,
        hf_model_type: None,
        hidden_size: reader.hidden_size(),
        num_layers: reader.num_layers(),
        num_heads: reader.num_heads(),
        num_kv_heads: reader.num_kv_heads(),
        vocab_size: reader.vocab_size(),
        intermediate_size: reader.intermediate_size(),
        max_position_embeddings: reader.context_length(),
        rope_theta: reader.rope_theta(),
        rms_norm_eps: reader.rms_norm_eps(),
        rope_type,
        head_dim: None,
        num_experts: None,
        num_experts_per_tok: None,
        moe_intermediate_size: None,
        linear_attn_hparams: None,
    };

    // Contract: apr-inspect-metadata-propagation-v1 F-INSPECT-META-001 (paiml/aprender#622).
    // Propagate raw GGUF KV metadata to downstream consumers (inspect/rosetta) so they
    // can display authentic on-disk keys instead of fabricated ML-shorthand names.
    // #3733: EVERY header key, including those outside the reader's parse allowlist.
    let raw_metadata: BTreeMap<String, String> = reader
        .metadata
        .iter()
        .chain(&reader.display_only_metadata)
        .map(|(k, v)| (k.clone(), gguf_value_display(v)))
        .collect();
    let typed_metadata: BTreeMap<String, super::types::GgufValue> = reader
        .metadata
        .iter()
        .chain(&reader.display_only_metadata)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    Ok(GgufRawLoadResult {
        tensors,
        tokenizer,
        model_config,
        raw_metadata,
        typed_metadata,
    })
}

/// Format a `GgufValue` as a human-readable display string.
/// Arrays are summarized as `[len=N]` to keep display output bounded.
/// Contract: apr-inspect-metadata-propagation-v1 F-INSPECT-META-001 (paiml/aprender#622).
pub(crate) fn gguf_value_display(v: &crate::format::gguf::types::GgufValue) -> String {
    use crate::format::gguf::types::GgufValue;
    match v {
        GgufValue::Uint8(n) => n.to_string(),
        GgufValue::Int8(n) => n.to_string(),
        GgufValue::Uint16(n) => n.to_string(),
        GgufValue::Int16(n) => n.to_string(),
        GgufValue::Uint32(n) => n.to_string(),
        GgufValue::Int32(n) => n.to_string(),
        GgufValue::Float32(n) => n.to_string(),
        GgufValue::Bool(b) => b.to_string(),
        GgufValue::String(s) => s.clone(),
        GgufValue::Uint64(n) => n.to_string(),
        GgufValue::Int64(n) => n.to_string(),
        GgufValue::Float64(n) => n.to_string(),
        GgufValue::ArrayUint32(a) => format!("[len={}]", a.len()),
        GgufValue::ArrayInt32(a) => format!("[len={}]", a.len()),
        GgufValue::ArrayFloat32(a) => format!("[len={}]", a.len()),
        GgufValue::ArrayString(a) => format!("[len={}]", a.len()),
        GgufValue::ArrayBool(a) => format!("[len={}]", a.len()),
    }
}

#[cfg(test)]
#[path = "api_tests.rs"]
mod tests;
