//! QWEN4-001 Slice 2 (#8079): Qwen4-35B-A3B GGUF architecture metadata keys,
//! tensor-name mapping, and layout validation table.
//!
//! Pure-Rust, zero-`unsafe` specification module for `general.architecture` in
//! `{"qwen4", "qwen4exp", "qwen4moe"}` covering:
//! - Canonical Qwen4-35B-A3B constants (40 trunk layers, hidden 2048, 256 routed
//!   experts top-8, shared expert FFN, 3 GDN + 1 full GQA attention repeating
//!   pattern, QK-norm, partial NEOX RoPE with theta = 1e7).
//! - Architecture-parameterized GGUF metadata keys (fail-closed: missing required
//!   keys are refused by name rather than silently defaulted, per PMAT-3477).
//! - Single-source-of-truth tensor mapping and validation table covering global
//!   embeddings, GQA attention, QK-norm, Gated DeltaNet linear attention, MoE
//!   router + routed experts + shared experts, hyper-connections, sparse indexer,
//!   per-layer embeddings (PLE), and multi-token prediction (MTP) heads.

use crate::error::{RealizarError, Result};
use crate::gguf::keys::GENERAL_ARCHITECTURE;
use crate::gguf::types::{GGUFModel, GGUFValue, TensorInfo};
use std::collections::{HashMap, HashSet};

// ============================================================================
// Architecture Identifiers & Canonical Qwen4-35B-A3B Constants
// ============================================================================

/// Primary GGUF `general.architecture` identifier for Qwen4.
pub const QWEN4_ARCH: &str = "qwen4";

/// Preview/experimental GGUF `general.architecture` identifier.
pub const QWEN4_EXP_ARCH: &str = "qwen4exp";

/// Explicit MoE GGUF `general.architecture` identifier for Qwen4-MoE checkpoints.
pub const QWEN4_MOE_ARCH: &str = "qwen4moe";

/// All GGUF `general.architecture` values recognized by this module.
pub const SUPPORTED_ARCH_NAMES: &[&str] = &[QWEN4_ARCH, QWEN4_EXP_ARCH, QWEN4_MOE_ARCH];

/// Canonical Qwen4-35B-A3B trunk block count.
pub const QWEN4_35B_A3B_BLOCK_COUNT: u64 = 40;

/// Canonical Qwen4-35B-A3B hidden embedding dimension.
pub const QWEN4_35B_A3B_HIDDEN_SIZE: u64 = 2048;

/// Canonical Qwen4-35B-A3B total routed experts per MoE layer.
pub const QWEN4_35B_A3B_EXPERT_COUNT: u64 = 256;

/// Canonical Qwen4-35B-A3B active routed experts per token (top-k).
pub const QWEN4_35B_A3B_EXPERT_USED_COUNT: u64 = 8;

/// Canonical Qwen4-35B-A3B full-attention interval (3 GDN + 1 full GQA).
pub const QWEN4_35B_A3B_FULL_ATTENTION_INTERVAL: u64 = 4;

/// Canonical Qwen4-35B-A3B RoPE frequency base (theta = 1e7).
pub const QWEN4_35B_A3B_ROPE_FREQ_BASE: f32 = 10_000_000.0;

/// Canonical Qwen4-35B-A3B partial rotary factor (25% of head_dim rotated).
pub const QWEN4_35B_A3B_PARTIAL_ROTARY_FACTOR: f32 = 0.25;

/// Canonical Qwen4-35B-A3B NEOX RoPE type code (matches llama.cpp `ROPE_TYPE_NEOX`).
pub const QWEN4_ROPE_TYPE_NEOX: u32 = 2;

/// Maximum context length admitted by the 0.77.0 release gate (32K).
pub const QWEN4_35B_A3B_MAX_CONTEXT_LENGTH: u64 = 32_768;

/// Canonical Qwen4-35B-A3B PLE attachment layer index.
pub const QWEN4_35B_A3B_PLE_LAYER: u64 = 2;

/// Upper bound for scalar header dimensions/counts to prevent integer overflow
/// when computing expected tensor shapes.
pub const MAX_HEADER_VALUE: u64 = 1 << 20;

/// Returns `true` if `arch` is a recognized Qwen4 GGUF architecture string.
#[must_use]
pub fn is_qwen4_arch(arch: &str) -> bool {
    SUPPORTED_ARCH_NAMES.contains(&arch)
}

// ============================================================================
// GGUF Metadata Key Schema
// ============================================================================

/// Architecture-parameterized GGUF metadata key suffixes for Qwen4-35B-A3B.
///
/// Combine with [`arch_key`] to produce full `{arch}.{suffix}` keys.
pub mod metadata_keys {
    // --- Core / Trunk ---
    /// `{arch}.block_count` — total transformer blocks (trunk + optional MTP).
    pub const BLOCK_COUNT: &str = "block_count";
    /// `{arch}.context_length` — maximum supported sequence length.
    pub const CONTEXT_LENGTH: &str = "context_length";
    /// `{arch}.embedding_length` — hidden state dimension.
    pub const EMBEDDING_LENGTH: &str = "embedding_length";
    /// `{arch}.vocab_size` — vocabulary size (optional when inferred from `token_embd.weight`).
    pub const VOCAB_SIZE: &str = "vocab_size";
    /// `{arch}.feed_forward_length` — dense / fallback shared-expert FFN width.
    pub const FEED_FORWARD_LENGTH: &str = "feed_forward_length";
    /// `{arch}.full_attention_interval` — stride of full GQA layers (4 for Qwen4-35B-A3B).
    pub const FULL_ATTENTION_INTERVAL: &str = "full_attention_interval";
    /// `{arch}.nextn_predict_layers` — trailing multi-token prediction (MTP) blocks.
    pub const NEXTN_PREDICT_LAYERS: &str = "nextn_predict_layers";

    // --- GQA Attention & QK-Norm ---
    /// `{arch}.attention.head_count` — number of query heads.
    pub const ATTENTION_HEAD_COUNT: &str = "attention.head_count";
    /// `{arch}.attention.head_count_kv` — number of key/value heads (GQA).
    pub const ATTENTION_HEAD_COUNT_KV: &str = "attention.head_count_kv";
    /// `{arch}.attention.key_length` — per-head key (and query) dimension.
    pub const ATTENTION_KEY_LENGTH: &str = "attention.key_length";
    /// `{arch}.attention.value_length` — per-head value dimension.
    pub const ATTENTION_VALUE_LENGTH: &str = "attention.value_length";
    /// `{arch}.attention.layer_norm_rms_epsilon` — RMSNorm epsilon.
    pub const ATTENTION_RMS_EPS: &str = "attention.layer_norm_rms_epsilon";
    /// `{arch}.attention.recurrent_layers` — explicit per-layer GDN mask.
    pub const ATTENTION_RECURRENT_LAYERS: &str = "attention.recurrent_layers";
    /// `{arch}.attention.indexer.head_count` — sparse-attention lightning indexer heads.
    pub const ATTENTION_INDEXER_HEAD_COUNT: &str = "attention.indexer.head_count";
    /// `{arch}.attention.indexer.key_length` — sparse-attention indexer head dim.
    pub const ATTENTION_INDEXER_KEY_LENGTH: &str = "attention.indexer.key_length";
    /// `{arch}.attention.indexer.top_k` — sparse-attention indexer top-k budget.
    pub const ATTENTION_INDEXER_TOP_K: &str = "attention.indexer.top_k";

    // --- RoPE ---
    /// `{arch}.rope.freq_base` — RoPE theta base (1e7 for Qwen4-35B-A3B).
    pub const ROPE_FREQ_BASE: &str = "rope.freq_base";
    /// `{arch}.rope.dimension_count` — number of rotary dimensions per head.
    pub const ROPE_DIMENSION_COUNT: &str = "rope.dimension_count";
    /// `{arch}.rope.scaling.type` — optional RoPE scaling scheme (`none`, `linear`, `yarn`).
    pub const ROPE_SCALING_TYPE: &str = "rope.scaling.type";
    /// `{arch}.rope.scaling.factor` — optional RoPE scaling factor.
    pub const ROPE_SCALING_FACTOR: &str = "rope.scaling.factor";
    /// `{arch}.rope.scaling.original_context_length` — pre-scaling context window.
    pub const ROPE_SCALING_ORIG_CTX: &str = "rope.scaling.original_context_length";

    // --- MoE & Shared Experts ---
    /// `{arch}.expert_count` — total routed experts (256 for Qwen4-35B-A3B).
    pub const EXPERT_COUNT: &str = "expert_count";
    /// `{arch}.expert_used_count` — active routed experts per token (8 for Qwen4-35B-A3B).
    pub const EXPERT_USED_COUNT: &str = "expert_used_count";
    /// `{arch}.expert_feed_forward_length` — per-expert FFN intermediate width.
    pub const EXPERT_FEED_FORWARD_LENGTH: &str = "expert_feed_forward_length";
    /// `{arch}.expert_shared_count` — number of always-active shared experts (default 1).
    pub const EXPERT_SHARED_COUNT: &str = "expert_shared_count";
    /// `{arch}.expert_shared_feed_forward_length` — shared expert FFN intermediate width.
    pub const EXPERT_SHARED_FEED_FORWARD_LENGTH: &str = "expert_shared_feed_forward_length";
    /// `{arch}.expert_gating_func` — router gating function id (softmax/sigmoid).
    pub const EXPERT_GATING_FUNC: &str = "expert_gating_func";

    // --- SSM / Gated DeltaNet ---
    /// `{arch}.ssm.conv_kernel` — GDN causal conv1d kernel width.
    pub const SSM_CONV_KERNEL: &str = "ssm.conv_kernel";
    /// `{arch}.ssm.inner_size` — GDN inner state projection width.
    pub const SSM_INNER_SIZE: &str = "ssm.inner_size";
    /// `{arch}.ssm.state_size` — GDN per-head state size.
    pub const SSM_STATE_SIZE: &str = "ssm.state_size";
    /// `{arch}.ssm.time_step_rank` — GDN value-head count.
    pub const SSM_TIME_STEP_RANK: &str = "ssm.time_step_rank";
    /// `{arch}.ssm.group_count` — GDN key-head group count.
    pub const SSM_GROUP_COUNT: &str = "ssm.group_count";

    // --- Hyper-Connections & PLE ---
    /// `{arch}.hyper_connection.count` — multi-stream residual count.
    pub const HC_COUNT: &str = "hyper_connection.count";
    /// `{arch}.hyper_connection.low_rank` — low-rank mixer dimension.
    pub const HC_LOW_RANK: &str = "hyper_connection.low_rank";
    /// `{arch}.ple.layers` — layer indices carrying per-layer embeddings.
    pub const PLE_LAYERS: &str = "ple.layers";
    /// `{arch}.ple.ngram_size` — n-gram order for engram lookup.
    pub const PLE_NGRAM_SIZE: &str = "ple.ngram_size";
    /// `{arch}.ple.heads_per_ngram` — hash heads per n-gram order.
    pub const PLE_HEADS_PER_NGRAM: &str = "ple.heads_per_ngram";
    /// `{arch}.ple.conv_kernel` — PLE conv1d kernel size.
    pub const PLE_CONV_KERNEL: &str = "ple.conv_kernel";
    /// `{arch}.ple.eos_token_id` — EOS token id for PLE boundary masking.
    pub const PLE_EOS_TOKEN_ID: &str = "ple.eos_token_id";
    /// `{arch}.embedding_length_per_layer_input` — PLE engram row width.
    pub const EMBEDDING_LENGTH_PER_LAYER_INPUT: &str = "embedding_length_per_layer_input";

    /// Required metadata key suffixes that MUST be present in every Qwen4 GGUF.
    pub const REQUIRED_KEY_SUFFIXES: &[&str] = &[
        BLOCK_COUNT,
        CONTEXT_LENGTH,
        EMBEDDING_LENGTH,
        ATTENTION_HEAD_COUNT,
        ATTENTION_HEAD_COUNT_KV,
        ATTENTION_KEY_LENGTH,
        ATTENTION_VALUE_LENGTH,
        ATTENTION_RMS_EPS,
        ROPE_FREQ_BASE,
        EXPERT_COUNT,
        EXPERT_USED_COUNT,
        EXPERT_FEED_FORWARD_LENGTH,
    ];

    /// Optional metadata key suffixes recognized for Qwen4-35B-A3B variants.
    pub const OPTIONAL_KEY_SUFFIXES: &[&str] = &[
        VOCAB_SIZE,
        FEED_FORWARD_LENGTH,
        FULL_ATTENTION_INTERVAL,
        NEXTN_PREDICT_LAYERS,
        ATTENTION_RECURRENT_LAYERS,
        ATTENTION_INDEXER_HEAD_COUNT,
        ATTENTION_INDEXER_KEY_LENGTH,
        ATTENTION_INDEXER_TOP_K,
        ROPE_DIMENSION_COUNT,
        ROPE_SCALING_TYPE,
        ROPE_SCALING_FACTOR,
        ROPE_SCALING_ORIG_CTX,
        EXPERT_SHARED_COUNT,
        EXPERT_SHARED_FEED_FORWARD_LENGTH,
        EXPERT_GATING_FUNC,
        SSM_CONV_KERNEL,
        SSM_INNER_SIZE,
        SSM_STATE_SIZE,
        SSM_TIME_STEP_RANK,
        SSM_GROUP_COUNT,
        HC_COUNT,
        HC_LOW_RANK,
        PLE_LAYERS,
        PLE_NGRAM_SIZE,
        PLE_HEADS_PER_NGRAM,
        PLE_CONV_KERNEL,
        PLE_EOS_TOKEN_ID,
        EMBEDDING_LENGTH_PER_LAYER_INPUT,
    ];
}

/// Format an architecture-prefixed GGUF metadata key: `"{arch}.{suffix}"`.
#[must_use]
pub fn arch_key(arch: &str, suffix: &str) -> String {
    format!("{arch}.{suffix}")
}

// ============================================================================
// Structured Architecture Metadata
// ============================================================================

/// Grouped-Query Attention (GQA) and QK-norm hyperparameters.
#[derive(Debug, Clone, PartialEq)]
pub struct GqaConfig {
    /// Number of query attention heads (`attention.head_count`).
    pub head_count: u64,
    /// Number of KV attention heads (`attention.head_count_kv`).
    pub head_count_kv: u64,
    /// Per-head key/query dimension (`attention.key_length`).
    pub key_length: u64,
    /// Per-head value dimension (`attention.value_length`).
    pub value_length: u64,
    /// RMSNorm epsilon (`attention.layer_norm_rms_epsilon`).
    pub rms_norm_eps: f32,
    /// Qwen4 uses per-head QK RMSNorm on full-attention layers.
    pub has_qk_norm: bool,
}

impl GqaConfig {
    /// Number of query heads sharing each KV head (`head_count / head_count_kv`).
    #[must_use]
    pub const fn group_size(&self) -> u64 {
        if self.head_count_kv == 0 {
            0
        } else {
            self.head_count / self.head_count_kv
        }
    }

    /// Validate GQA invariants (positive counts, exact head divisibility, finite eps).
    pub fn validate(&self) -> Result<()> {
        if self.head_count == 0 || self.head_count_kv == 0 {
            return Err(invalid_arch("GQA head_count and head_count_kv must be > 0"));
        }
        if self.head_count % self.head_count_kv != 0 {
            return Err(invalid_arch(format!(
                "GQA head_count ({}) must be divisible by head_count_kv ({})",
                self.head_count, self.head_count_kv
            )));
        }
        if self.key_length == 0 || self.value_length == 0 {
            return Err(invalid_arch("GQA key_length and value_length must be > 0"));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(invalid_arch(format!(
                "attention.layer_norm_rms_epsilon must be positive and finite, got {}",
                self.rms_norm_eps
            )));
        }
        Ok(())
    }
}

/// Rotary Position Embedding (RoPE) hyperparameters.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeConfig {
    /// RoPE base frequency (`rope.freq_base`, 1e7 for Qwen4-35B-A3B).
    pub freq_base: f32,
    /// Number of rotated dimensions per head (`rope.dimension_count`).
    pub dimension_count: u64,
    /// Fraction of `key_length` rotated (`dimension_count / key_length`).
    pub partial_rotary_factor: f32,
    /// RoPE layout code (`QWEN4_ROPE_TYPE_NEOX` = 2).
    pub rope_type: u32,
    /// Optional RoPE scaling scheme (`rope.scaling.type`).
    pub scaling_type: Option<String>,
    /// Optional RoPE scaling factor (`rope.scaling.factor`).
    pub scaling_factor: Option<f32>,
}

impl RopeConfig {
    /// Validate RoPE invariants against `head_dim`.
    pub fn validate(&self, head_dim: u64) -> Result<()> {
        if !self.freq_base.is_finite() || self.freq_base <= 0.0 {
            return Err(invalid_arch(format!(
                "rope.freq_base must be positive and finite, got {}",
                self.freq_base
            )));
        }
        if self.dimension_count == 0 || self.dimension_count % 2 != 0 {
            return Err(invalid_arch(format!(
                "rope.dimension_count must be a positive even integer, got {}",
                self.dimension_count
            )));
        }
        if self.dimension_count > head_dim {
            return Err(invalid_arch(format!(
                "rope.dimension_count ({}) exceeds attention.key_length ({head_dim})",
                self.dimension_count
            )));
        }
        if let Some(factor) = self.scaling_factor {
            if !factor.is_finite() || factor <= 0.0 {
                return Err(invalid_arch(format!(
                    "rope.scaling.factor must be positive and finite, got {factor}"
                )));
            }
        }
        Ok(())
    }
}

/// Mixture-of-Experts (routed + shared experts) hyperparameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeConfig {
    /// Total routed experts (`expert_count`, 256 for Qwen4-35B-A3B).
    pub expert_count: u64,
    /// Active routed experts per token (`expert_used_count`, 8 for Qwen4-35B-A3B).
    pub expert_used_count: u64,
    /// Intermediate FFN dimension per routed expert (`expert_feed_forward_length`).
    pub expert_ffn_length: u64,
    /// Number of shared experts (`expert_shared_count`, default 1).
    pub shared_expert_count: u64,
    /// Intermediate FFN dimension of shared expert (`expert_shared_feed_forward_length`).
    pub shared_expert_ffn_length: u64,
}

impl MoeConfig {
    /// Validate MoE invariants.
    pub fn validate(&self) -> Result<()> {
        if self.expert_count == 0 {
            return Err(invalid_arch("expert_count must be > 0"));
        }
        if self.expert_used_count == 0 || self.expert_used_count > self.expert_count {
            return Err(invalid_arch(format!(
                "expert_used_count ({}) must be in 1..={}",
                self.expert_used_count, self.expert_count
            )));
        }
        if self.expert_ffn_length == 0 {
            return Err(invalid_arch("expert_feed_forward_length must be > 0"));
        }
        if self.shared_expert_count > 0 && self.shared_expert_ffn_length == 0 {
            return Err(invalid_arch(
                "expert_shared_feed_forward_length must be > 0 when shared experts are present",
            ));
        }
        Ok(())
    }
}

/// Parsed and validated GGUF architecture metadata for Qwen4-35B-A3B.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4ArchMeta {
    /// Raw `general.architecture` string (`qwen4`, `qwen4exp`, or `qwen4moe`).
    pub architecture: String,
    /// Total block count (`block_count`: trunk + optional MTP layers).
    pub block_count: u64,
    /// Trailing MTP layer count (`nextn_predict_layers`, 0 when absent).
    pub nextn_predict_layers: u64,
    /// Decoder trunk layer count (`block_count - nextn_predict_layers`).
    pub trunk_layers: u64,
    /// Maximum context length (`context_length`).
    pub context_length: u64,
    /// Hidden embedding dimension (`embedding_length`).
    pub embedding_length: u64,
    /// Vocabulary size (from `{arch}.vocab_size` or `token_embd.weight`).
    pub vocab_size: u64,
    /// Full-attention stride (`full_attention_interval`, default 4).
    pub full_attention_interval: u64,
    /// GQA attention and QK-norm parameters.
    pub gqa: GqaConfig,
    /// RoPE parameters.
    pub rope: RopeConfig,
    /// MoE routed and shared expert parameters.
    pub moe: MoeConfig,
    /// Per-layer mask: `true` for Gated DeltaNet linear attention, `false` for full GQA.
    pub recurrent_layers: Vec<bool>,
}

impl Qwen4ArchMeta {
    /// Parse and validate Qwen4 metadata from a [`GGUFModel`].
    pub fn from_model(model: &GGUFModel) -> Result<Self> {
        Self::from_gguf_metadata(&model.metadata, &model.tensors)
    }

    /// Parse and validate Qwen4 metadata from raw metadata map and tensor headers.
    pub fn from_gguf_metadata(
        metadata: &HashMap<String, GGUFValue>,
        tensors: &[TensorInfo],
    ) -> Result<Self> {
        let arch = read_architecture(metadata)?;
        let reader = MetaReader::new(metadata, &arch);

        let block_count = reader.req_nonzero_u64(metadata_keys::BLOCK_COUNT)?;
        let nextn_predict_layers = reader
            .opt_u64(metadata_keys::NEXTN_PREDICT_LAYERS)?
            .unwrap_or(0);
        if nextn_predict_layers >= block_count {
            return Err(invalid_arch(format!(
                "{arch}.nextn_predict_layers ({nextn_predict_layers}) >= block_count ({block_count})"
            )));
        }
        let trunk_layers = block_count - nextn_predict_layers;
        let context_length = reader.req_nonzero_u64(metadata_keys::CONTEXT_LENGTH)?;
        let embedding_length = reader.req_nonzero_u64(metadata_keys::EMBEDDING_LENGTH)?;
        let vocab_size = resolve_vocab_size(&reader, tensors)?;

        let gqa = read_gqa_config(&reader)?;
        let rope = read_rope_config(&reader, gqa.key_length)?;
        let moe = read_moe_config(&reader)?;
        let (full_attention_interval, recurrent_layers) =
            read_layer_schedule(&reader, block_count, trunk_layers)?;

        Ok(Self {
            architecture: arch,
            block_count,
            nextn_predict_layers,
            trunk_layers,
            context_length,
            embedding_length,
            vocab_size,
            full_attention_interval,
            gqa,
            rope,
            moe,
            recurrent_layers,
        })
    }

    /// Returns `true` if `layer` is a Gated DeltaNet linear-attention trunk layer.
    #[must_use]
    pub fn is_recurrent_layer(&self, layer: u64) -> bool {
        usize::try_from(layer)
            .ok()
            .and_then(|idx| self.recurrent_layers.get(idx))
            .copied()
            .unwrap_or(false)
    }

    /// Returns `true` if `layer` is a full GQA attention trunk layer.
    #[must_use]
    pub fn is_full_attention_layer(&self, layer: u64) -> bool {
        layer < self.trunk_layers && !self.is_recurrent_layer(layer)
    }

    /// Returns `true` if `layer` is a trailing MTP (`nextn`) layer.
    #[must_use]
    pub const fn is_mtp_layer(&self, layer: u64) -> bool {
        layer >= self.trunk_layers && layer < self.block_count
    }

    /// Returns `true` when this metadata matches the canonical Qwen4-35B-A3B shape.
    #[must_use]
    pub fn is_qwen4_35b_a3b(&self) -> bool {
        self.trunk_layers == QWEN4_35B_A3B_BLOCK_COUNT
            && self.embedding_length == QWEN4_35B_A3B_HIDDEN_SIZE
            && self.moe.expert_count == QWEN4_35B_A3B_EXPERT_COUNT
            && self.moe.expert_used_count == QWEN4_35B_A3B_EXPERT_USED_COUNT
            && self.full_attention_interval == QWEN4_35B_A3B_FULL_ATTENTION_INTERVAL
            && (self.rope.freq_base - QWEN4_35B_A3B_ROPE_FREQ_BASE).abs() < 1.0
    }
}

// ============================================================================
// Metadata Parsing Helpers (Small, Bounded, Zero-Default)
// ============================================================================

fn invalid_arch(reason: impl Into<String>) -> RealizarError {
    RealizarError::InvalidShape {
        reason: format!("qwen4_arch: {}", reason.into()),
    }
}

fn value_as_u64(v: &GGUFValue) -> Option<u64> {
    match v {
        GGUFValue::UInt8(x) => Some(u64::from(*x)),
        GGUFValue::UInt16(x) => Some(u64::from(*x)),
        GGUFValue::UInt32(x) => Some(u64::from(*x)),
        GGUFValue::UInt64(x) => Some(*x),
        GGUFValue::Int8(x) => u64::try_from(*x).ok(),
        GGUFValue::Int16(x) => u64::try_from(*x).ok(),
        GGUFValue::Int32(x) => u64::try_from(*x).ok(),
        GGUFValue::Int64(x) => u64::try_from(*x).ok(),
        _ => None,
    }
}

fn value_as_f32(v: &GGUFValue) -> Option<f32> {
    match v {
        GGUFValue::Float32(x) => Some(*x),
        GGUFValue::Float64(x) => Some(*x as f32),
        other => value_as_u64(other).map(|u| u as f32),
    }
}

struct MetaReader<'a> {
    md: &'a HashMap<String, GGUFValue>,
    arch: &'a str,
}

impl<'a> MetaReader<'a> {
    const fn new(md: &'a HashMap<String, GGUFValue>, arch: &'a str) -> Self {
        Self { md, arch }
    }

    fn full_key(&self, suffix: &str) -> String {
        arch_key(self.arch, suffix)
    }

    fn opt_u64(&self, suffix: &str) -> Result<Option<u64>> {
        let key = self.full_key(suffix);
        let Some(v) = self.md.get(&key) else {
            return Ok(None);
        };
        let n = value_as_u64(v).ok_or_else(|| {
            invalid_arch(format!("metadata key {key} is not a non-negative integer"))
        })?;
        if n > MAX_HEADER_VALUE {
            return Err(invalid_arch(format!(
                "metadata key {key} = {n} exceeds MAX_HEADER_VALUE ({MAX_HEADER_VALUE})"
            )));
        }
        Ok(Some(n))
    }

    fn req_nonzero_u64(&self, suffix: &str) -> Result<u64> {
        let key = self.full_key(suffix);
        let n = self
            .opt_u64(suffix)?
            .ok_or_else(|| invalid_arch(format!("missing required metadata key {key}")))?;
        if n == 0 {
            return Err(invalid_arch(format!("metadata key {key} must be non-zero")));
        }
        Ok(n)
    }

    fn opt_f32(&self, suffix: &str) -> Result<Option<f32>> {
        let key = self.full_key(suffix);
        let Some(v) = self.md.get(&key) else {
            return Ok(None);
        };
        value_as_f32(v)
            .map(Some)
            .ok_or_else(|| invalid_arch(format!("metadata key {key} is not a numeric value")))
    }

    fn req_f32(&self, suffix: &str) -> Result<f32> {
        let key = self.full_key(suffix);
        self.opt_f32(suffix)?
            .ok_or_else(|| invalid_arch(format!("missing required metadata key {key}")))
    }

    fn opt_string(&self, suffix: &str) -> Result<Option<String>> {
        let key = self.full_key(suffix);
        match self.md.get(&key) {
            None => Ok(None),
            Some(GGUFValue::String(s)) => Ok(Some(s.clone())),
            Some(_) => Err(invalid_arch(format!("metadata key {key} is not a string"))),
        }
    }

    fn opt_u64_or_uniform_array(&self, suffix: &str) -> Result<Option<u64>> {
        let key = self.full_key(suffix);
        let Some(v) = self.md.get(&key) else {
            return Ok(None);
        };
        if let GGUFValue::Array(items) = v {
            let parsed: Option<Vec<u64>> = items.iter().map(value_as_u64).collect();
            let vals = parsed.ok_or_else(|| {
                invalid_arch(format!(
                    "metadata key {key} is not an unsigned integer array"
                ))
            })?;
            return match vals.as_slice() {
                [first, rest @ ..]
                    if *first > 0
                        && *first <= MAX_HEADER_VALUE
                        && rest.iter().all(|x| x == first) =>
                {
                    Ok(Some(*first))
                },
                _ => Err(invalid_arch(format!(
                    "metadata key {key} must be a uniform non-zero array <= {MAX_HEADER_VALUE}"
                ))),
            };
        }
        self.opt_u64(suffix)
    }

    fn opt_bool_array(&self, suffix: &str) -> Result<Option<Vec<bool>>> {
        let key = self.full_key(suffix);
        let Some(v) = self.md.get(&key) else {
            return Ok(None);
        };
        let GGUFValue::Array(items) = v else {
            return Err(invalid_arch(format!("metadata key {key} must be an array")));
        };
        let parsed: Option<Vec<bool>> = items
            .iter()
            .map(|item| match item {
                GGUFValue::Bool(b) => Some(*b),
                other => value_as_u64(other).map(|n| n != 0),
            })
            .collect();
        parsed
            .map(Some)
            .ok_or_else(|| invalid_arch(format!("metadata key {key} has invalid bool/int entry")))
    }
}

fn read_architecture(metadata: &HashMap<String, GGUFValue>) -> Result<String> {
    let arch = match metadata.get(GENERAL_ARCHITECTURE) {
        Some(GGUFValue::String(s)) => s.as_str(),
        _ => "",
    };
    if !is_qwen4_arch(arch) {
        return Err(invalid_arch(format!(
            "general.architecture is {arch:?}, expected one of {SUPPORTED_ARCH_NAMES:?}"
        )));
    }
    Ok(arch.to_string())
}

fn resolve_vocab_size(reader: &MetaReader<'_>, tensors: &[TensorInfo]) -> Result<u64> {
    if let Some(v) = reader.opt_u64(metadata_keys::VOCAB_SIZE)? {
        if v == 0 {
            return Err(invalid_arch("vocab_size must be non-zero"));
        }
        return Ok(v);
    }
    if let Some(embd) = tensors.iter().find(|t| t.name == "token_embd.weight") {
        if let [rows, _] = embd.dims.as_slice() {
            if *rows > 0 {
                return Ok(*rows);
            }
        }
        return Err(invalid_arch(format!(
            "token_embd.weight has invalid shape {:?}; expected [vocab_size > 0, embedding_length]",
            embd.dims
        )));
    }
    Err(invalid_arch(format!(
        "missing {} and token_embd.weight; cannot determine vocab_size",
        reader.full_key(metadata_keys::VOCAB_SIZE)
    )))
}

fn read_gqa_config(reader: &MetaReader<'_>) -> Result<GqaConfig> {
    let gqa = GqaConfig {
        head_count: reader.req_nonzero_u64(metadata_keys::ATTENTION_HEAD_COUNT)?,
        head_count_kv: reader.req_nonzero_u64(metadata_keys::ATTENTION_HEAD_COUNT_KV)?,
        key_length: reader.req_nonzero_u64(metadata_keys::ATTENTION_KEY_LENGTH)?,
        value_length: reader.req_nonzero_u64(metadata_keys::ATTENTION_VALUE_LENGTH)?,
        rms_norm_eps: reader.req_f32(metadata_keys::ATTENTION_RMS_EPS)?,
        has_qk_norm: true,
    };
    gqa.validate()?;
    Ok(gqa)
}

fn read_rope_config(reader: &MetaReader<'_>, head_dim: u64) -> Result<RopeConfig> {
    let freq_base = reader.req_f32(metadata_keys::ROPE_FREQ_BASE)?;
    let dimension_count = match reader.opt_u64(metadata_keys::ROPE_DIMENSION_COUNT)? {
        Some(d) => d,
        None => head_dim,
    };
    let partial_rotary_factor = (dimension_count as f32) / (head_dim as f32);
    let scaling_type = reader.opt_string(metadata_keys::ROPE_SCALING_TYPE)?;
    let scaling_factor = reader.opt_f32(metadata_keys::ROPE_SCALING_FACTOR)?;
    let rope = RopeConfig {
        freq_base,
        dimension_count,
        partial_rotary_factor,
        rope_type: QWEN4_ROPE_TYPE_NEOX,
        scaling_type,
        scaling_factor,
    };
    rope.validate(head_dim)?;
    Ok(rope)
}

fn read_moe_config(reader: &MetaReader<'_>) -> Result<MoeConfig> {
    let expert_count = reader.req_nonzero_u64(metadata_keys::EXPERT_COUNT)?;
    let expert_used_count = reader.req_nonzero_u64(metadata_keys::EXPERT_USED_COUNT)?;
    let expert_ffn_length = reader
        .opt_u64_or_uniform_array(metadata_keys::EXPERT_FEED_FORWARD_LENGTH)?
        .ok_or_else(|| {
            invalid_arch(format!(
                "missing required metadata key {}",
                reader.full_key(metadata_keys::EXPERT_FEED_FORWARD_LENGTH)
            ))
        })?;
    let shared_expert_count = reader
        .opt_u64(metadata_keys::EXPERT_SHARED_COUNT)?
        .unwrap_or(1);
    let shared_expert_ffn_length =
        match reader.opt_u64(metadata_keys::EXPERT_SHARED_FEED_FORWARD_LENGTH)? {
            Some(v) if v > 0 => v,
            _ => match reader.opt_u64(metadata_keys::FEED_FORWARD_LENGTH)? {
                Some(v) if v > 0 => v,
                _ => expert_ffn_length,
            },
        };
    let moe = MoeConfig {
        expert_count,
        expert_used_count,
        expert_ffn_length,
        shared_expert_count,
        shared_expert_ffn_length,
    };
    moe.validate()?;
    Ok(moe)
}

fn read_layer_schedule(
    reader: &MetaReader<'_>,
    block_count: u64,
    trunk_layers: u64,
) -> Result<(u64, Vec<bool>)> {
    let interval = reader
        .opt_u64(metadata_keys::FULL_ATTENTION_INTERVAL)?
        .unwrap_or(QWEN4_35B_A3B_FULL_ATTENTION_INTERVAL);
    if interval == 0 {
        return Err(invalid_arch(format!(
            "metadata key {} must be non-zero",
            reader.full_key(metadata_keys::FULL_ATTENTION_INTERVAL)
        )));
    }
    if let Some(flags) = reader.opt_bool_array(metadata_keys::ATTENTION_RECURRENT_LAYERS)? {
        if flags.len() as u64 != block_count {
            return Err(invalid_arch(format!(
                "{} has {} entries, expected block_count ({block_count})",
                reader.full_key(metadata_keys::ATTENTION_RECURRENT_LAYERS),
                flags.len()
            )));
        }
        return Ok((interval, flags));
    }
    let recurrent = (0..block_count)
        .map(|il| il < trunk_layers && (il + 1) % interval != 0)
        .collect();
    Ok((interval, recurrent))
}

// ============================================================================
// Tensor-Name Mapping & Validation Table
// ============================================================================

/// Where a tensor role may appear in a Qwen4 GGUF file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerScope {
    /// Top-level tensor (no `blk.{il}.` prefix).
    Global,
    /// Present on every decoder trunk block (`0..trunk_layers`).
    EveryTrunkLayer,
    /// Present only on full GQA attention blocks.
    FullAttentionOnly,
    /// Present only on Gated DeltaNet linear-attention blocks.
    LinearAttentionOnly,
    /// Present only on trailing MTP (`nextn`) blocks.
    MtpOnly,
}

/// Functional subsystem category for a Qwen4 GGUF tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorCategory {
    /// Global token embedding, LM head, final norm, and engram table.
    GlobalEmbedding,
    /// Block-level RMSNorm weights (`attn_norm`, `post_attention_norm`, `ffn_norm`).
    AttnNorm,
    /// Full GQA attention projections (`attn_q`, `attn_k`, `attn_v`, `attn_qkv`, `attn_output`).
    GqaAttention,
    /// Per-head Q/K RMSNorm weights (`attn_q_norm`, `attn_k_norm`).
    QkNorm,
    /// Gated DeltaNet linear-attention & SSM weights.
    LinearAttention,
    /// MoE router projection (`ffn_gate_inp.weight`).
    MoeRouter,
    /// Stacked routed-expert projections (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, `ffn_gate_up_exps`).
    MoeRoutedExpert,
    /// Shared-expert FFN projections (`ffn_*_shexp.weight`).
    MoeSharedExpert,
    /// Multi-stream hyper-connection residual weights (`hc_*`, `output_hc_*`).
    HyperConnection,
    /// Sparse-attention lightning indexer weights (`indexer.*`).
    SparseIndexer,
    /// Per-layer embedding (PLE) weights (`ple_*`).
    PerLayerEmbedding,
    /// Multi-token prediction (MTP / `nextn.*`) head weights.
    MtpHead,
}

/// One row of the canonical Qwen4 tensor-name mapping & validation table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorRoleSpec {
    /// Exact global name (when `Global`) or suffix after `blk.{il}.`.
    pub suffix: &'static str,
    /// Functional subsystem category.
    pub category: TensorCategory,
    /// Whether the tensor is strictly required (ignoring merged-alternative pairs
    /// which are checked jointly by [`validate_tensors`]).
    pub required: bool,
    /// Which layer scope this tensor belongs to.
    pub layer_scope: LayerScope,
}

/// Single-source-of-truth tensor-name mapping table for Qwen4-35B-A3B GGUFs.
pub const TENSOR_MAPPING_TABLE: &[TensorRoleSpec] = &[
    // --- Global tensors ---
    TensorRoleSpec {
        suffix: "token_embd.weight",
        category: TensorCategory::GlobalEmbedding,
        required: true,
        layer_scope: LayerScope::Global,
    },
    TensorRoleSpec {
        suffix: "output.weight",
        category: TensorCategory::GlobalEmbedding,
        required: false,
        layer_scope: LayerScope::Global,
    },
    TensorRoleSpec {
        suffix: "output_norm.weight",
        category: TensorCategory::GlobalEmbedding,
        required: false,
        layer_scope: LayerScope::Global,
    },
    TensorRoleSpec {
        suffix: "output_hc_norm.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::Global,
    },
    TensorRoleSpec {
        suffix: "output_hc_down.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::Global,
    },
    TensorRoleSpec {
        suffix: "output_hc_up.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::Global,
    },
    TensorRoleSpec {
        suffix: "per_layer_token_embd.weight",
        category: TensorCategory::GlobalEmbedding,
        required: false,
        layer_scope: LayerScope::Global,
    },
    TensorRoleSpec {
        suffix: "per_layer_token_embd.scale",
        category: TensorCategory::GlobalEmbedding,
        required: false,
        layer_scope: LayerScope::Global,
    },
    // --- Block norms ---
    TensorRoleSpec {
        suffix: "attn_norm.weight",
        category: TensorCategory::AttnNorm,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "post_attention_norm.weight",
        category: TensorCategory::AttnNorm,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "ffn_norm.weight",
        category: TensorCategory::AttnNorm,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    // --- Full GQA attention & QK-norm ---
    TensorRoleSpec {
        suffix: "attn_q.weight",
        category: TensorCategory::GqaAttention,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_k.weight",
        category: TensorCategory::GqaAttention,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_v.weight",
        category: TensorCategory::GqaAttention,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_qkv.weight",
        category: TensorCategory::GqaAttention,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_q.bias",
        category: TensorCategory::GqaAttention,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_k.bias",
        category: TensorCategory::GqaAttention,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_v.bias",
        category: TensorCategory::GqaAttention,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_qkv.bias",
        category: TensorCategory::GqaAttention,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_output.weight",
        category: TensorCategory::GqaAttention,
        required: true,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_q_norm.weight",
        category: TensorCategory::QkNorm,
        required: true,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_k_norm.weight",
        category: TensorCategory::QkNorm,
        required: true,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    // --- Sparse-attention lightning indexer ---
    TensorRoleSpec {
        suffix: "indexer.q_proj.weight",
        category: TensorCategory::SparseIndexer,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "indexer.k_proj.weight",
        category: TensorCategory::SparseIndexer,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "indexer.q_norm.weight",
        category: TensorCategory::SparseIndexer,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "indexer.k_norm.weight",
        category: TensorCategory::SparseIndexer,
        required: false,
        layer_scope: LayerScope::FullAttentionOnly,
    },
    // --- Gated DeltaNet linear attention ---
    TensorRoleSpec {
        suffix: "attn_qkv_gate.weight",
        category: TensorCategory::LinearAttention,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_qkv.weight",
        category: TensorCategory::LinearAttention,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "attn_gate.weight",
        category: TensorCategory::LinearAttention,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ssm_conv1d.weight",
        category: TensorCategory::LinearAttention,
        required: true,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ssm_dt.bias",
        category: TensorCategory::LinearAttention,
        required: true,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ssm_a",
        category: TensorCategory::LinearAttention,
        required: true,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ssm_beta_alpha.weight",
        category: TensorCategory::LinearAttention,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ssm_beta.weight",
        category: TensorCategory::LinearAttention,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ssm_alpha.weight",
        category: TensorCategory::LinearAttention,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ssm_norm.weight",
        category: TensorCategory::LinearAttention,
        required: true,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ssm_out.weight",
        category: TensorCategory::LinearAttention,
        required: true,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    // --- MoE router, routed experts & shared experts ---
    TensorRoleSpec {
        suffix: "ffn_gate_inp.weight",
        category: TensorCategory::MoeRouter,
        required: true,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "ffn_gate_exps.weight",
        category: TensorCategory::MoeRoutedExpert,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "ffn_up_exps.weight",
        category: TensorCategory::MoeRoutedExpert,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "ffn_gate_up_exps.weight",
        category: TensorCategory::MoeRoutedExpert,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "ffn_down_exps.weight",
        category: TensorCategory::MoeRoutedExpert,
        required: true,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "ffn_gate_inp_shexp.weight",
        category: TensorCategory::MoeSharedExpert,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "ffn_gate_shexp.weight",
        category: TensorCategory::MoeSharedExpert,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "ffn_up_shexp.weight",
        category: TensorCategory::MoeSharedExpert,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "ffn_down_shexp.weight",
        category: TensorCategory::MoeSharedExpert,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    // --- Hyper-connections ---
    TensorRoleSpec {
        suffix: "hc_attn_norm.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "hc_attn_up.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "hc_attn_down_inject.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "hc_attn_down.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "hc_attn_inject.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "hc_ffn_norm.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "hc_ffn_up.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "hc_ffn_down_inject.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "hc_ffn_down.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    TensorRoleSpec {
        suffix: "hc_ffn_inject.weight",
        category: TensorCategory::HyperConnection,
        required: false,
        layer_scope: LayerScope::EveryTrunkLayer,
    },
    // --- Per-layer embeddings (PLE) ---
    TensorRoleSpec {
        suffix: "ple_key.weight",
        category: TensorCategory::PerLayerEmbedding,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ple_value.weight",
        category: TensorCategory::PerLayerEmbedding,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ple_norm_key.weight",
        category: TensorCategory::PerLayerEmbedding,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ple_norm_query.weight",
        category: TensorCategory::PerLayerEmbedding,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ple_norm_conv.weight",
        category: TensorCategory::PerLayerEmbedding,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    TensorRoleSpec {
        suffix: "ple_conv1d.weight",
        category: TensorCategory::PerLayerEmbedding,
        required: false,
        layer_scope: LayerScope::LinearAttentionOnly,
    },
    // --- Multi-token prediction (MTP) ---
    TensorRoleSpec {
        suffix: "nextn.eh_proj.weight",
        category: TensorCategory::MtpHead,
        required: false,
        layer_scope: LayerScope::MtpOnly,
    },
    TensorRoleSpec {
        suffix: "nextn.enorm.weight",
        category: TensorCategory::MtpHead,
        required: false,
        layer_scope: LayerScope::MtpOnly,
    },
    TensorRoleSpec {
        suffix: "nextn.hnorm.weight",
        category: TensorCategory::MtpHead,
        required: false,
        layer_scope: LayerScope::MtpOnly,
    },
    TensorRoleSpec {
        suffix: "nextn.hc_head_norm.weight",
        category: TensorCategory::MtpHead,
        required: false,
        layer_scope: LayerScope::MtpOnly,
    },
    TensorRoleSpec {
        suffix: "nextn.hc_head_down.weight",
        category: TensorCategory::MtpHead,
        required: false,
        layer_scope: LayerScope::MtpOnly,
    },
    TensorRoleSpec {
        suffix: "nextn.hc_head_up.weight",
        category: TensorCategory::MtpHead,
        required: false,
        layer_scope: LayerScope::MtpOnly,
    },
];

/// Split `"blk.{il}.{suffix}"` into `(il, suffix)`.
///
/// Rejects empty or non-ASCII-digit layer indices.
#[must_use]
pub fn parse_block_tensor(name: &str) -> Option<(u64, &str)> {
    let tail = name.strip_prefix("blk.")?;
    let (idx_str, suffix) = tail.split_once('.')?;
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((idx_str.parse().ok()?, suffix))
}

/// Classify a GGUF tensor name into its [`TensorCategory`] given `meta`.
///
/// Returns `None` if the tensor is unknown, out of layer range, or placed on an
/// incompatible layer type (e.g., `attn_q_norm.weight` on a linear-attention layer).
#[must_use]
pub fn classify_tensor(name: &str, meta: &Qwen4ArchMeta) -> Option<TensorCategory> {
    if let Some(spec) = TENSOR_MAPPING_TABLE
        .iter()
        .find(|s| s.layer_scope == LayerScope::Global && s.suffix == name)
    {
        return Some(spec.category);
    }
    let (il, suffix) = parse_block_tensor(name)?;
    if il >= meta.block_count {
        return None;
    }
    if meta.is_mtp_layer(il) {
        let recognized = TENSOR_MAPPING_TABLE
            .iter()
            .any(|s| s.layer_scope != LayerScope::Global && s.suffix == suffix);
        return recognized.then_some(TensorCategory::MtpHead);
    }
    let is_recurrent = meta.is_recurrent_layer(il);
    TENSOR_MAPPING_TABLE
        .iter()
        .find(|s| {
            s.suffix == suffix
                && match s.layer_scope {
                    LayerScope::EveryTrunkLayer => true,
                    LayerScope::LinearAttentionOnly => is_recurrent,
                    LayerScope::FullAttentionOnly => !is_recurrent,
                    LayerScope::Global | LayerScope::MtpOnly => false,
                }
        })
        .map(|s| s.category)
}

/// Convert ggml disk dimensions (`ne0` fastest) to row-major dimensions stored in [`TensorInfo::dims`].
#[must_use]
pub fn expected_row_major_shape(ggml_dims: &[u64]) -> Vec<u64> {
    ggml_dims.iter().rev().copied().collect()
}

/// One shape mismatch discovered during tensor validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeMismatch {
    /// Full tensor name.
    pub tensor: String,
    /// Expected row-major dimensions.
    pub expected_row_major: Vec<u64>,
    /// Actual dimensions found on [`TensorInfo::dims`].
    pub actual_row_major: Vec<u64>,
}

/// Result of validating a GGUF tensor table against [`Qwen4ArchMeta`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TensorValidationReport {
    /// Count of tensors recognized by [`classify_tensor`].
    pub matched: usize,
    /// Required tensor names missing from the model.
    pub missing_required: Vec<String>,
    /// Tensor names present in the model that are not part of Qwen4 at that layer.
    pub unexpected: Vec<String>,
    /// Tensors present with dimensions disagreeing with the LAYOUT-001 shape contract.
    pub shape_mismatches: Vec<ShapeMismatch>,
}

impl TensorValidationReport {
    /// Returns `true` when there are no missing, unexpected, or misshapen tensors.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.missing_required.is_empty()
            && self.unexpected.is_empty()
            && self.shape_mismatches.is_empty()
    }
}

/// Validate all tensors of a Qwen4-35B-A3B GGUF against `meta`.
#[must_use]
pub fn validate_tensors(tensors: &[TensorInfo], meta: &Qwen4ArchMeta) -> TensorValidationReport {
    let mut report = TensorValidationReport::default();
    let by_name: HashMap<&str, &TensorInfo> =
        tensors.iter().map(|t| (t.name.as_str(), t)).collect();

    for t in tensors {
        if classify_tensor(&t.name, meta).is_some() {
            report.matched += 1;
        } else {
            report.unexpected.push(t.name.clone());
        }
    }

    validate_global_tensors(&by_name, meta, &mut report);
    for il in 0..meta.trunk_layers {
        if meta.is_full_attention_layer(il) {
            validate_full_attn_layer(&by_name, il, meta, &mut report);
        } else {
            validate_linear_attn_layer(&by_name, il, &mut report);
        }
        validate_moe_layer(&by_name, il, meta, &mut report);
    }
    report
}

/// Parse metadata and validate all tensors of a [`GGUFModel`] in one call.
pub fn validate_model(model: &GGUFModel) -> Result<Qwen4ArchMeta> {
    let meta = Qwen4ArchMeta::from_model(model)?;
    let report = validate_tensors(&model.tensors, &meta);
    if report.is_valid() {
        return Ok(meta);
    }
    Err(invalid_arch(format!(
        "tensor validation failed: missing={}, unexpected={}, shape_mismatches={} (first: {:?})",
        report.missing_required.len(),
        report.unexpected.len(),
        report.shape_mismatches.len(),
        report
            .missing_required
            .first()
            .or_else(|| report.unexpected.first())
            .or_else(|| report.shape_mismatches.first().map(|m| &m.tensor))
    )))
}

fn check_tensor_shape(
    by_name: &HashMap<&str, &TensorInfo>,
    name: &str,
    expected_ggml: &[u64],
    required: bool,
    report: &mut TensorValidationReport,
) {
    let Some(t) = by_name.get(name) else {
        if required {
            report.missing_required.push(name.to_string());
        }
        return;
    };
    let expected = expected_row_major_shape(expected_ggml);
    if t.dims != expected {
        report.shape_mismatches.push(ShapeMismatch {
            tensor: name.to_string(),
            expected_row_major: expected,
            actual_row_major: t.dims.clone(),
        });
    }
}

fn validate_global_tensors(
    by_name: &HashMap<&str, &TensorInfo>,
    meta: &Qwen4ArchMeta,
    report: &mut TensorValidationReport,
) {
    let e = meta.embedding_length;
    let v = meta.vocab_size;
    check_tensor_shape(by_name, "token_embd.weight", &[e, v], true, report);
    check_tensor_shape(by_name, "output.weight", &[e, v], false, report);
    check_tensor_shape(by_name, "output_norm.weight", &[e], false, report);
}

fn validate_full_attn_layer(
    by_name: &HashMap<&str, &TensorInfo>,
    il: u64,
    meta: &Qwen4ArchMeta,
    report: &mut TensorValidationReport,
) {
    let e = meta.embedding_length;
    let q_dim = meta.gqa.head_count * meta.gqa.key_length;
    let k_dim = meta.gqa.head_count_kv * meta.gqa.key_length;
    let v_dim = meta.gqa.head_count_kv * meta.gqa.value_length;
    let out_in = meta.gqa.head_count * meta.gqa.value_length;

    let qkv_name = format!("blk.{il}.attn_qkv.weight");
    if let Some(qkv) = by_name.get(qkv_name.as_str()) {
        // Supports both standard GQA [q+k+v, e] and gated-Q [2*q+k+v, e].
        let standard = expected_row_major_shape(&[e, q_dim + k_dim + v_dim]);
        let gated = expected_row_major_shape(&[e, 2 * q_dim + k_dim + v_dim]);
        if qkv.dims != standard && qkv.dims != gated {
            report.shape_mismatches.push(ShapeMismatch {
                tensor: qkv_name,
                expected_row_major: standard,
                actual_row_major: qkv.dims.clone(),
            });
        }
    } else {
        let q_name = format!("blk.{il}.attn_q.weight");
        if let Some(qt) = by_name.get(q_name.as_str()) {
            let standard_q = expected_row_major_shape(&[e, q_dim]);
            let gated_q = expected_row_major_shape(&[e, 2 * q_dim]);
            if qt.dims != standard_q && qt.dims != gated_q {
                report.shape_mismatches.push(ShapeMismatch {
                    tensor: q_name,
                    expected_row_major: standard_q,
                    actual_row_major: qt.dims.clone(),
                });
            }
        } else {
            report.missing_required.push(q_name);
        }
        check_tensor_shape(
            by_name,
            &format!("blk.{il}.attn_k.weight"),
            &[e, k_dim],
            true,
            report,
        );
        check_tensor_shape(
            by_name,
            &format!("blk.{il}.attn_v.weight"),
            &[e, v_dim],
            true,
            report,
        );
    }

    check_tensor_shape(
        by_name,
        &format!("blk.{il}.attn_output.weight"),
        &[out_in, e],
        true,
        report,
    );
    check_tensor_shape(
        by_name,
        &format!("blk.{il}.attn_q_norm.weight"),
        &[meta.gqa.key_length],
        true,
        report,
    );
    check_tensor_shape(
        by_name,
        &format!("blk.{il}.attn_k_norm.weight"),
        &[meta.gqa.key_length],
        true,
        report,
    );
}

fn validate_linear_attn_layer(
    by_name: &HashMap<&str, &TensorInfo>,
    il: u64,
    report: &mut TensorValidationReport,
) {
    let required_suffixes = [
        "ssm_conv1d.weight",
        "ssm_dt.bias",
        "ssm_a",
        "ssm_norm.weight",
        "ssm_out.weight",
    ];
    for suffix in required_suffixes {
        let name = format!("blk.{il}.{suffix}");
        if !by_name.contains_key(name.as_str()) {
            report.missing_required.push(name);
        }
    }
    let has_fused_qkv = by_name.contains_key(format!("blk.{il}.attn_qkv_gate.weight").as_str());
    if !has_fused_qkv {
        for suffix in ["attn_qkv.weight", "attn_gate.weight"] {
            let name = format!("blk.{il}.{suffix}");
            if !by_name.contains_key(name.as_str()) {
                report.missing_required.push(name);
            }
        }
    }
    let has_fused_ba = by_name.contains_key(format!("blk.{il}.ssm_beta_alpha.weight").as_str());
    if !has_fused_ba {
        for suffix in ["ssm_beta.weight", "ssm_alpha.weight"] {
            let name = format!("blk.{il}.{suffix}");
            if !by_name.contains_key(name.as_str()) {
                report.missing_required.push(name);
            }
        }
    }
}

fn validate_moe_layer(
    by_name: &HashMap<&str, &TensorInfo>,
    il: u64,
    meta: &Qwen4ArchMeta,
    report: &mut TensorValidationReport,
) {
    let e = meta.embedding_length;
    let x = meta.moe.expert_count;
    let ff = meta.moe.expert_ffn_length;
    let sh = meta.moe.shared_expert_ffn_length;

    check_tensor_shape(
        by_name,
        &format!("blk.{il}.ffn_gate_inp.weight"),
        &[e, x],
        true,
        report,
    );
    check_tensor_shape(
        by_name,
        &format!("blk.{il}.ffn_down_exps.weight"),
        &[ff, e, x],
        true,
        report,
    );

    let fused_gu = format!("blk.{il}.ffn_gate_up_exps.weight");
    if by_name.contains_key(fused_gu.as_str()) {
        check_tensor_shape(by_name, &fused_gu, &[e, 2 * ff, x], true, report);
    } else {
        check_tensor_shape(
            by_name,
            &format!("blk.{il}.ffn_gate_exps.weight"),
            &[e, ff, x],
            true,
            report,
        );
        check_tensor_shape(
            by_name,
            &format!("blk.{il}.ffn_up_exps.weight"),
            &[e, ff, x],
            true,
            report,
        );
    }

    if meta.moe.shared_expert_count > 0 {
        check_tensor_shape(
            by_name,
            &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[e],
            false,
            report,
        );
        check_tensor_shape(
            by_name,
            &format!("blk.{il}.ffn_gate_shexp.weight"),
            &[e, sh],
            true,
            report,
        );
        check_tensor_shape(
            by_name,
            &format!("blk.{il}.ffn_up_shexp.weight"),
            &[e, sh],
            true,
            report,
        );
        check_tensor_shape(
            by_name,
            &format!("blk.{il}.ffn_down_shexp.weight"),
            &[sh, e],
            true,
            report,
        );
    }
}

/// Return the deduplicated set of all tensor suffixes registered in [`TENSOR_MAPPING_TABLE`].
#[must_use]
pub fn registered_tensor_suffixes() -> HashSet<&'static str> {
    TENSOR_MAPPING_TABLE.iter().map(|s| s.suffix).collect()
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::types::{
        GGUFHeader, GGUF_MAGIC, GGUF_TYPE_F32, GGUF_TYPE_Q4_K, GGUF_VERSION_V3,
    };

    fn make_tensor(name: impl Into<String>, ggml_dims: &[u64], qtype: u32) -> TensorInfo {
        let dims = expected_row_major_shape(ggml_dims);
        TensorInfo {
            name: name.into(),
            n_dims: dims.len() as u32,
            dims,
            qtype,
            offset: 0,
        }
    }

    fn canonical_35b_metadata(arch: &str) -> HashMap<String, GGUFValue> {
        let mut md = HashMap::new();
        md.insert(
            GENERAL_ARCHITECTURE.to_string(),
            GGUFValue::String(arch.to_string()),
        );
        md.insert(
            arch_key(arch, metadata_keys::BLOCK_COUNT),
            GGUFValue::UInt32(40),
        );
        md.insert(
            arch_key(arch, metadata_keys::CONTEXT_LENGTH),
            GGUFValue::UInt32(32_768),
        );
        md.insert(
            arch_key(arch, metadata_keys::EMBEDDING_LENGTH),
            GGUFValue::UInt32(2048),
        );
        md.insert(
            arch_key(arch, metadata_keys::VOCAB_SIZE),
            GGUFValue::UInt32(151_936),
        );
        md.insert(
            arch_key(arch, metadata_keys::FULL_ATTENTION_INTERVAL),
            GGUFValue::UInt32(4),
        );
        md.insert(
            arch_key(arch, metadata_keys::ATTENTION_HEAD_COUNT),
            GGUFValue::UInt32(16),
        );
        md.insert(
            arch_key(arch, metadata_keys::ATTENTION_HEAD_COUNT_KV),
            GGUFValue::UInt32(4),
        );
        md.insert(
            arch_key(arch, metadata_keys::ATTENTION_KEY_LENGTH),
            GGUFValue::UInt32(128),
        );
        md.insert(
            arch_key(arch, metadata_keys::ATTENTION_VALUE_LENGTH),
            GGUFValue::UInt32(128),
        );
        md.insert(
            arch_key(arch, metadata_keys::ATTENTION_RMS_EPS),
            GGUFValue::Float32(1e-6),
        );
        md.insert(
            arch_key(arch, metadata_keys::ROPE_FREQ_BASE),
            GGUFValue::Float32(10_000_000.0),
        );
        md.insert(
            arch_key(arch, metadata_keys::ROPE_DIMENSION_COUNT),
            GGUFValue::UInt32(32),
        );
        md.insert(
            arch_key(arch, metadata_keys::EXPERT_COUNT),
            GGUFValue::UInt32(256),
        );
        md.insert(
            arch_key(arch, metadata_keys::EXPERT_USED_COUNT),
            GGUFValue::UInt32(8),
        );
        md.insert(
            arch_key(arch, metadata_keys::EXPERT_FEED_FORWARD_LENGTH),
            GGUFValue::UInt32(512),
        );
        md.insert(
            arch_key(arch, metadata_keys::EXPERT_SHARED_COUNT),
            GGUFValue::UInt32(1),
        );
        md.insert(
            arch_key(arch, metadata_keys::EXPERT_SHARED_FEED_FORWARD_LENGTH),
            GGUFValue::UInt32(512),
        );
        md
    }

    fn small_qwen4_metadata() -> HashMap<String, GGUFValue> {
        let arch = QWEN4_ARCH;
        let mut md = HashMap::new();
        md.insert(
            GENERAL_ARCHITECTURE.to_string(),
            GGUFValue::String(arch.to_string()),
        );
        md.insert(
            arch_key(arch, metadata_keys::BLOCK_COUNT),
            GGUFValue::UInt32(4),
        );
        md.insert(
            arch_key(arch, metadata_keys::CONTEXT_LENGTH),
            GGUFValue::UInt32(4096),
        );
        md.insert(
            arch_key(arch, metadata_keys::EMBEDDING_LENGTH),
            GGUFValue::UInt32(64),
        );
        md.insert(
            arch_key(arch, metadata_keys::VOCAB_SIZE),
            GGUFValue::UInt32(256),
        );
        md.insert(
            arch_key(arch, metadata_keys::FULL_ATTENTION_INTERVAL),
            GGUFValue::UInt32(4),
        );
        md.insert(
            arch_key(arch, metadata_keys::ATTENTION_HEAD_COUNT),
            GGUFValue::UInt32(8),
        );
        md.insert(
            arch_key(arch, metadata_keys::ATTENTION_HEAD_COUNT_KV),
            GGUFValue::UInt32(2),
        );
        md.insert(
            arch_key(arch, metadata_keys::ATTENTION_KEY_LENGTH),
            GGUFValue::UInt32(16),
        );
        md.insert(
            arch_key(arch, metadata_keys::ATTENTION_VALUE_LENGTH),
            GGUFValue::UInt32(16),
        );
        md.insert(
            arch_key(arch, metadata_keys::ATTENTION_RMS_EPS),
            GGUFValue::Float32(1e-6),
        );
        md.insert(
            arch_key(arch, metadata_keys::ROPE_FREQ_BASE),
            GGUFValue::Float32(10_000_000.0),
        );
        md.insert(
            arch_key(arch, metadata_keys::ROPE_DIMENSION_COUNT),
            GGUFValue::UInt32(4),
        );
        md.insert(
            arch_key(arch, metadata_keys::EXPERT_COUNT),
            GGUFValue::UInt32(8),
        );
        md.insert(
            arch_key(arch, metadata_keys::EXPERT_USED_COUNT),
            GGUFValue::UInt32(2),
        );
        md.insert(
            arch_key(arch, metadata_keys::EXPERT_FEED_FORWARD_LENGTH),
            GGUFValue::UInt32(32),
        );
        md.insert(
            arch_key(arch, metadata_keys::EXPERT_SHARED_COUNT),
            GGUFValue::UInt32(1),
        );
        md.insert(
            arch_key(arch, metadata_keys::EXPERT_SHARED_FEED_FORWARD_LENGTH),
            GGUFValue::UInt32(32),
        );
        md
    }

    fn build_valid_small_tensors(
        meta: &Qwen4ArchMeta,
        fused_qkv: bool,
        fused_experts: bool,
    ) -> Vec<TensorInfo> {
        let e = meta.embedding_length;
        let v = meta.vocab_size;
        let q = meta.gqa.head_count * meta.gqa.key_length;
        let k = meta.gqa.head_count_kv * meta.gqa.key_length;
        let val = meta.gqa.head_count_kv * meta.gqa.value_length;
        let out_in = meta.gqa.head_count * meta.gqa.value_length;
        let x = meta.moe.expert_count;
        let ff = meta.moe.expert_ffn_length;
        let sh = meta.moe.shared_expert_ffn_length;

        let mut tensors = vec![
            make_tensor("token_embd.weight", &[e, v], GGUF_TYPE_Q4_K),
            make_tensor("output.weight", &[e, v], GGUF_TYPE_Q4_K),
            make_tensor("output_norm.weight", &[e], GGUF_TYPE_F32),
        ];

        for il in 0..meta.trunk_layers {
            tensors.push(make_tensor(
                format!("blk.{il}.attn_norm.weight"),
                &[e],
                GGUF_TYPE_F32,
            ));
            if meta.is_full_attention_layer(il) {
                if fused_qkv {
                    tensors.push(make_tensor(
                        format!("blk.{il}.attn_qkv.weight"),
                        &[e, q + k + val],
                        GGUF_TYPE_Q4_K,
                    ));
                } else {
                    tensors.push(make_tensor(
                        format!("blk.{il}.attn_q.weight"),
                        &[e, q],
                        GGUF_TYPE_Q4_K,
                    ));
                    tensors.push(make_tensor(
                        format!("blk.{il}.attn_k.weight"),
                        &[e, k],
                        GGUF_TYPE_Q4_K,
                    ));
                    tensors.push(make_tensor(
                        format!("blk.{il}.attn_v.weight"),
                        &[e, val],
                        GGUF_TYPE_Q4_K,
                    ));
                }
                tensors.push(make_tensor(
                    format!("blk.{il}.attn_output.weight"),
                    &[out_in, e],
                    GGUF_TYPE_Q4_K,
                ));
                tensors.push(make_tensor(
                    format!("blk.{il}.attn_q_norm.weight"),
                    &[meta.gqa.key_length],
                    GGUF_TYPE_F32,
                ));
                tensors.push(make_tensor(
                    format!("blk.{il}.attn_k_norm.weight"),
                    &[meta.gqa.key_length],
                    GGUF_TYPE_F32,
                ));
            } else {
                tensors.push(make_tensor(
                    format!("blk.{il}.attn_qkv.weight"),
                    &[e, e * 3],
                    GGUF_TYPE_Q4_K,
                ));
                tensors.push(make_tensor(
                    format!("blk.{il}.attn_gate.weight"),
                    &[e, e],
                    GGUF_TYPE_Q4_K,
                ));
                tensors.push(make_tensor(
                    format!("blk.{il}.ssm_conv1d.weight"),
                    &[4, e * 3],
                    GGUF_TYPE_F32,
                ));
                tensors.push(make_tensor(
                    format!("blk.{il}.ssm_dt.bias"),
                    &[8],
                    GGUF_TYPE_F32,
                ));
                tensors.push(make_tensor(format!("blk.{il}.ssm_a"), &[8], GGUF_TYPE_F32));
                tensors.push(make_tensor(
                    format!("blk.{il}.ssm_beta.weight"),
                    &[e, 8],
                    GGUF_TYPE_Q4_K,
                ));
                tensors.push(make_tensor(
                    format!("blk.{il}.ssm_alpha.weight"),
                    &[e, 8],
                    GGUF_TYPE_Q4_K,
                ));
                tensors.push(make_tensor(
                    format!("blk.{il}.ssm_norm.weight"),
                    &[16],
                    GGUF_TYPE_F32,
                ));
                tensors.push(make_tensor(
                    format!("blk.{il}.ssm_out.weight"),
                    &[e, e],
                    GGUF_TYPE_Q4_K,
                ));
            }

            tensors.push(make_tensor(
                format!("blk.{il}.ffn_gate_inp.weight"),
                &[e, x],
                GGUF_TYPE_F32,
            ));
            if fused_experts {
                tensors.push(make_tensor(
                    format!("blk.{il}.ffn_gate_up_exps.weight"),
                    &[e, 2 * ff, x],
                    GGUF_TYPE_Q4_K,
                ));
            } else {
                tensors.push(make_tensor(
                    format!("blk.{il}.ffn_gate_exps.weight"),
                    &[e, ff, x],
                    GGUF_TYPE_Q4_K,
                ));
                tensors.push(make_tensor(
                    format!("blk.{il}.ffn_up_exps.weight"),
                    &[e, ff, x],
                    GGUF_TYPE_Q4_K,
                ));
            }
            tensors.push(make_tensor(
                format!("blk.{il}.ffn_down_exps.weight"),
                &[ff, e, x],
                GGUF_TYPE_Q4_K,
            ));
            tensors.push(make_tensor(
                format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                &[e],
                GGUF_TYPE_F32,
            ));
            tensors.push(make_tensor(
                format!("blk.{il}.ffn_gate_shexp.weight"),
                &[e, sh],
                GGUF_TYPE_Q4_K,
            ));
            tensors.push(make_tensor(
                format!("blk.{il}.ffn_up_shexp.weight"),
                &[e, sh],
                GGUF_TYPE_Q4_K,
            ));
            tensors.push(make_tensor(
                format!("blk.{il}.ffn_down_shexp.weight"),
                &[sh, e],
                GGUF_TYPE_Q4_K,
            ));
        }
        tensors
    }

    #[test]
    fn arch_detection_accepts_qwen4_variants_only() {
        assert!(is_qwen4_arch("qwen4"));
        assert!(is_qwen4_arch("qwen4exp"));
        assert!(is_qwen4_arch("qwen4moe"));
        assert!(!is_qwen4_arch("qwen3"));
        assert!(!is_qwen4_arch("qwen3_moe"));
        assert!(!is_qwen4_arch("llama"));
        assert!(!is_qwen4_arch("QWEN4"));
        assert!(!is_qwen4_arch(""));
    }

    #[test]
    fn metadata_key_lists_are_disjoint_and_nonempty() {
        let req: HashSet<&str> = metadata_keys::REQUIRED_KEY_SUFFIXES
            .iter()
            .copied()
            .collect();
        let opt: HashSet<&str> = metadata_keys::OPTIONAL_KEY_SUFFIXES
            .iter()
            .copied()
            .collect();
        assert_eq!(req.len(), metadata_keys::REQUIRED_KEY_SUFFIXES.len());
        assert_eq!(opt.len(), metadata_keys::OPTIONAL_KEY_SUFFIXES.len());
        assert!(
            req.is_disjoint(&opt),
            "required and optional key sets must not overlap"
        );
        assert_eq!(
            arch_key(QWEN4_ARCH, metadata_keys::EXPERT_COUNT),
            "qwen4.expert_count"
        );
        assert_eq!(
            arch_key(QWEN4_EXP_ARCH, metadata_keys::ROPE_FREQ_BASE),
            "qwen4exp.rope.freq_base"
        );
    }

    #[test]
    fn parse_canonical_qwen4_35b_a3b_metadata() {
        for arch in SUPPORTED_ARCH_NAMES {
            let md = canonical_35b_metadata(arch);
            let meta = Qwen4ArchMeta::from_gguf_metadata(&md, &[]).expect("valid 35B-A3B metadata");
            assert_eq!(meta.architecture, *arch);
            assert_eq!(meta.block_count, 40);
            assert_eq!(meta.trunk_layers, 40);
            assert_eq!(meta.embedding_length, 2048);
            assert_eq!(meta.vocab_size, 151_936);
            assert_eq!(meta.gqa.group_size(), 4);
            assert!(meta.gqa.has_qk_norm);
            assert_eq!(meta.rope.dimension_count, 32);
            assert!((meta.rope.partial_rotary_factor - 0.25).abs() < 1e-6);
            assert_eq!(meta.rope.rope_type, QWEN4_ROPE_TYPE_NEOX);
            assert_eq!(meta.moe.expert_count, 256);
            assert_eq!(meta.moe.expert_used_count, 8);
            assert!(meta.is_qwen4_35b_a3b());

            // 3 GDN + 1 full GQA repeating pattern: 30 recurrent, 10 full attention
            let full_count = (0..40)
                .filter(|&il| meta.is_full_attention_layer(il))
                .count();
            let rec_count = (0..40).filter(|&il| meta.is_recurrent_layer(il)).count();
            assert_eq!(full_count, 10);
            assert_eq!(rec_count, 30);
            assert!(meta.is_recurrent_layer(0));
            assert!(meta.is_recurrent_layer(2));
            assert!(meta.is_full_attention_layer(3));
            assert!(meta.is_full_attention_layer(39));
        }
    }

    #[test]
    fn missing_required_key_is_refused_by_name() {
        for &suffix in metadata_keys::REQUIRED_KEY_SUFFIXES {
            let mut md = canonical_35b_metadata(QWEN4_ARCH);
            let removed = arch_key(QWEN4_ARCH, suffix);
            md.remove(&removed);
            let err = Qwen4ArchMeta::from_gguf_metadata(&md, &[])
                .expect_err(&format!("missing {removed} must fail"));
            assert!(
                err.to_string().contains(&removed),
                "error {err} should name missing key {removed}"
            );
        }
    }

    #[test]
    fn vocab_size_falls_back_to_token_embd_tensor() {
        let mut md = canonical_35b_metadata(QWEN4_ARCH);
        md.remove(&arch_key(QWEN4_ARCH, metadata_keys::VOCAB_SIZE));
        let tensors = vec![make_tensor(
            "token_embd.weight",
            &[2048, 151_936],
            GGUF_TYPE_Q4_K,
        )];
        let meta = Qwen4ArchMeta::from_gguf_metadata(&md, &tensors).expect("vocab from tensor");
        assert_eq!(meta.vocab_size, 151_936);
    }

    #[test]
    fn invalid_gqa_divisibility_is_refused() {
        let mut md = canonical_35b_metadata(QWEN4_ARCH);
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::ATTENTION_HEAD_COUNT_KV),
            GGUFValue::UInt32(5),
        );
        let err = Qwen4ArchMeta::from_gguf_metadata(&md, &[]).expect_err("16 % 5 != 0");
        assert!(err.to_string().contains("divisible"));
    }

    #[test]
    fn invalid_rope_dimension_and_freq_base_are_refused() {
        // Odd RoPE dimension
        let mut md = canonical_35b_metadata(QWEN4_ARCH);
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::ROPE_DIMENSION_COUNT),
            GGUFValue::UInt32(31),
        );
        assert!(Qwen4ArchMeta::from_gguf_metadata(&md, &[]).is_err());

        // RoPE dimension > key_length
        let mut md = canonical_35b_metadata(QWEN4_ARCH);
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::ROPE_DIMENSION_COUNT),
            GGUFValue::UInt32(256),
        );
        assert!(Qwen4ArchMeta::from_gguf_metadata(&md, &[]).is_err());

        // Non-positive freq_base
        let mut md = canonical_35b_metadata(QWEN4_ARCH);
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::ROPE_FREQ_BASE),
            GGUFValue::Float32(0.0),
        );
        assert!(Qwen4ArchMeta::from_gguf_metadata(&md, &[]).is_err());

        // NaN freq_base
        let mut md = canonical_35b_metadata(QWEN4_ARCH);
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::ROPE_FREQ_BASE),
            GGUFValue::Float32(f32::NAN),
        );
        assert!(Qwen4ArchMeta::from_gguf_metadata(&md, &[]).is_err());
    }

    #[test]
    fn invalid_moe_counts_and_uniform_array_expert_ffn() {
        // expert_used_count > expert_count
        let mut md = canonical_35b_metadata(QWEN4_ARCH);
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::EXPERT_USED_COUNT),
            GGUFValue::UInt32(300),
        );
        assert!(Qwen4ArchMeta::from_gguf_metadata(&md, &[]).is_err());

        // Uniform array for expert_feed_forward_length is accepted
        let mut md = canonical_35b_metadata(QWEN4_ARCH);
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::EXPERT_FEED_FORWARD_LENGTH),
            GGUFValue::Array(vec![GGUFValue::UInt32(512); 40]),
        );
        let meta = Qwen4ArchMeta::from_gguf_metadata(&md, &[]).expect("uniform array accepted");
        assert_eq!(meta.moe.expert_ffn_length, 512);

        // Non-uniform array is refused
        let mut md = canonical_35b_metadata(QWEN4_ARCH);
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::EXPERT_FEED_FORWARD_LENGTH),
            GGUFValue::Array(vec![GGUFValue::UInt32(512), GGUFValue::UInt32(1024)]),
        );
        assert!(Qwen4ArchMeta::from_gguf_metadata(&md, &[]).is_err());
    }

    #[test]
    fn overflow_bound_and_mtp_layer_split() {
        let mut md = canonical_35b_metadata(QWEN4_ARCH);
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::EMBEDDING_LENGTH),
            GGUFValue::UInt64(MAX_HEADER_VALUE + 1),
        );
        assert!(Qwen4ArchMeta::from_gguf_metadata(&md, &[]).is_err());

        // Valid MTP layer: 41 total blocks, 1 nextn -> 40 trunk + layer 40 MTP
        let mut md = canonical_35b_metadata(QWEN4_ARCH);
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::BLOCK_COUNT),
            GGUFValue::UInt32(41),
        );
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::NEXTN_PREDICT_LAYERS),
            GGUFValue::UInt32(1),
        );
        let meta = Qwen4ArchMeta::from_gguf_metadata(&md, &[]).expect("valid MTP split");
        assert_eq!(meta.trunk_layers, 40);
        assert!(!meta.is_mtp_layer(39));
        assert!(meta.is_mtp_layer(40));
        assert!(!meta.is_mtp_layer(41));

        // nextn >= block_count is refused
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::NEXTN_PREDICT_LAYERS),
            GGUFValue::UInt32(41),
        );
        assert!(Qwen4ArchMeta::from_gguf_metadata(&md, &[]).is_err());
    }

    #[test]
    fn explicit_recurrent_layers_mask_overrides_interval() {
        let mut md = small_qwen4_metadata();
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::ATTENTION_RECURRENT_LAYERS),
            GGUFValue::Array(vec![
                GGUFValue::Bool(false),
                GGUFValue::Bool(true),
                GGUFValue::Bool(false),
                GGUFValue::Bool(true),
            ]),
        );
        let meta = Qwen4ArchMeta::from_gguf_metadata(&md, &[]).expect("explicit mask");
        assert!(meta.is_full_attention_layer(0));
        assert!(meta.is_recurrent_layer(1));
        assert!(meta.is_full_attention_layer(2));
        assert!(meta.is_recurrent_layer(3));

        // Wrong mask length is refused
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::ATTENTION_RECURRENT_LAYERS),
            GGUFValue::Array(vec![GGUFValue::Bool(true)]),
        );
        assert!(Qwen4ArchMeta::from_gguf_metadata(&md, &[]).is_err());
    }

    #[test]
    fn classify_tensor_maps_all_subsystems_and_rejects_mismatches() {
        let mut md = small_qwen4_metadata();
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::BLOCK_COUNT),
            GGUFValue::UInt32(5),
        );
        md.insert(
            arch_key(QWEN4_ARCH, metadata_keys::NEXTN_PREDICT_LAYERS),
            GGUFValue::UInt32(1),
        );
        let meta = Qwen4ArchMeta::from_gguf_metadata(&md, &[]).expect("valid meta");
        // Layer 0..=2 are recurrent (linear), layer 3 is full GQA, layer 4 is MTP.

        assert_eq!(
            classify_tensor("token_embd.weight", &meta),
            Some(TensorCategory::GlobalEmbedding)
        );
        assert_eq!(
            classify_tensor("output_hc_down.weight", &meta),
            Some(TensorCategory::HyperConnection)
        );
        assert_eq!(
            classify_tensor("blk.3.attn_q.weight", &meta),
            Some(TensorCategory::GqaAttention)
        );
        assert_eq!(
            classify_tensor("blk.3.attn_q_norm.weight", &meta),
            Some(TensorCategory::QkNorm)
        );
        assert_eq!(
            classify_tensor("blk.3.attn_k_norm.weight", &meta),
            Some(TensorCategory::QkNorm)
        );
        assert_eq!(
            classify_tensor("blk.3.indexer.q_proj.weight", &meta),
            Some(TensorCategory::SparseIndexer)
        );
        assert_eq!(
            classify_tensor("blk.0.ssm_conv1d.weight", &meta),
            Some(TensorCategory::LinearAttention)
        );
        assert_eq!(
            classify_tensor("blk.2.ple_key.weight", &meta),
            Some(TensorCategory::PerLayerEmbedding)
        );
        assert_eq!(
            classify_tensor("blk.1.ffn_gate_inp.weight", &meta),
            Some(TensorCategory::MoeRouter)
        );
        assert_eq!(
            classify_tensor("blk.1.ffn_gate_exps.weight", &meta),
            Some(TensorCategory::MoeRoutedExpert)
        );
        assert_eq!(
            classify_tensor("blk.1.ffn_gate_shexp.weight", &meta),
            Some(TensorCategory::MoeSharedExpert)
        );
        assert_eq!(
            classify_tensor("blk.4.nextn.eh_proj.weight", &meta),
            Some(TensorCategory::MtpHead)
        );

        // Cross-layer mismatches must return None
        assert_eq!(classify_tensor("blk.0.attn_q_norm.weight", &meta), None);
        assert_eq!(classify_tensor("blk.3.ssm_conv1d.weight", &meta), None);
        assert_eq!(classify_tensor("blk.5.ffn_gate_inp.weight", &meta), None);
        assert_eq!(classify_tensor("blk.bad.ffn_gate_inp.weight", &meta), None);
        assert_eq!(classify_tensor("v.patch_embd.weight", &meta), None);
    }

    #[test]
    fn validate_tensors_accepts_split_and_fused_layouts() {
        let md = small_qwen4_metadata();
        let meta = Qwen4ArchMeta::from_gguf_metadata(&md, &[]).expect("meta");

        for (fused_qkv, fused_exps) in [(false, false), (true, false), (false, true), (true, true)]
        {
            let tensors = build_valid_small_tensors(&meta, fused_qkv, fused_exps);
            let report = validate_tensors(&tensors, &meta);
            assert!(
                report.is_valid(),
                "expected valid report for fused_qkv={fused_qkv}, fused_exps={fused_exps}: {report:?}"
            );
            assert_eq!(report.matched, tensors.len());
        }
    }

    #[test]
    fn validate_tensors_accepts_gated_q_projection() {
        let md = small_qwen4_metadata();
        let meta = Qwen4ArchMeta::from_gguf_metadata(&md, &[]).expect("meta");
        let mut tensors = build_valid_small_tensors(&meta, false, false);
        // Replace blk.3.attn_q.weight with gated-Q [2 * q_dim, e]
        let e = meta.embedding_length;
        let q = meta.gqa.head_count * meta.gqa.key_length;
        for t in &mut tensors {
            if t.name == "blk.3.attn_q.weight" {
                t.dims = expected_row_major_shape(&[e, 2 * q]);
            }
        }
        let report = validate_tensors(&tensors, &meta);
        assert!(
            report.is_valid(),
            "gated Q projection should be accepted: {report:?}"
        );
    }

    #[test]
    fn validate_tensors_catches_missing_qk_norm_and_shared_expert() {
        let md = small_qwen4_metadata();
        let meta = Qwen4ArchMeta::from_gguf_metadata(&md, &[]).expect("meta");
        let mut tensors = build_valid_small_tensors(&meta, false, false);
        tensors.retain(|t| {
            t.name != "blk.3.attn_q_norm.weight" && t.name != "blk.0.ffn_down_shexp.weight"
        });
        let report = validate_tensors(&tensors, &meta);
        assert!(!report.is_valid());
        assert!(report
            .missing_required
            .contains(&"blk.3.attn_q_norm.weight".to_string()));
        assert!(report
            .missing_required
            .contains(&"blk.0.ffn_down_shexp.weight".to_string()));
    }

    #[test]
    fn validate_tensors_catches_shape_mismatch_and_unexpected_tensor() {
        let md = small_qwen4_metadata();
        let meta = Qwen4ArchMeta::from_gguf_metadata(&md, &[]).expect("meta");
        let mut tensors = build_valid_small_tensors(&meta, false, false);
        // Corrupt router shape
        for t in &mut tensors {
            if t.name == "blk.0.ffn_gate_inp.weight" {
                t.dims = vec![999, 64];
            }
        }
        // Inject unknown tensor
        tensors.push(make_tensor(
            "blk.0.unknown_foo.weight",
            &[64],
            GGUF_TYPE_F32,
        ));

        let report = validate_tensors(&tensors, &meta);
        assert!(!report.is_valid());
        assert_eq!(report.unexpected, vec!["blk.0.unknown_foo.weight"]);
        assert_eq!(report.shape_mismatches.len(), 1);
        assert_eq!(
            report.shape_mismatches[0].tensor,
            "blk.0.ffn_gate_inp.weight"
        );
    }

    #[test]
    fn validate_model_round_trip() {
        let md = small_qwen4_metadata();
        let meta = Qwen4ArchMeta::from_gguf_metadata(&md, &[]).expect("meta");
        let tensors = build_valid_small_tensors(&meta, false, false);
        let model = GGUFModel {
            header: GGUFHeader {
                magic: GGUF_MAGIC,
                version: GGUF_VERSION_V3,
                tensor_count: tensors.len() as u64,
                metadata_count: md.len() as u64,
            },
            metadata: md,
            tensors,
            tensor_data_start: 0,
        };
        let validated = validate_model(&model).expect("valid model");
        assert_eq!(validated.block_count, 4);
        assert!(registered_tensor_suffixes().contains("attn_q_norm.weight"));
        assert!(registered_tensor_suffixes().contains("ffn_gate_shexp.weight"));
    }
}
