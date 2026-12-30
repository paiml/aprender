//! GGUF metadata key schema — GH-322
//!
//! Central definition of all GGUF metadata keys used by realizar.
//! All GGUF key construction MUST go through this module.
//!
//! Architecture-parameterized keys follow the GGUF spec pattern:
//!   `{arch}.{suffix}` where `arch` = `general.architecture` value
//!
//! Reference: <https://github.com/ggerganov/ggml/blob/master/docs/gguf.md>

// ─── Fixed keys (no architecture prefix) ─────────────────────────────────────

/// `general.architecture` — the model architecture string
pub(crate) const GENERAL_ARCHITECTURE: &str = "general.architecture";

/// `tokenizer.ggml.model` — tokenizer type (e.g. "gpt2", "llama", "bpe")
pub(crate) const TOKENIZER_MODEL: &str = "tokenizer.ggml.model";

/// `tokenizer.ggml.tokens` — vocabulary token array
pub(crate) const TOKENIZER_TOKENS: &str = "tokenizer.ggml.tokens";

/// `tokenizer.ggml.bos_token_id` — beginning-of-sentence token ID
pub(crate) const TOKENIZER_BOS_ID: &str = "tokenizer.ggml.bos_token_id";

/// `tokenizer.ggml.eos_token_id` — end-of-sentence token ID
pub(crate) const TOKENIZER_EOS_ID: &str = "tokenizer.ggml.eos_token_id";

/// `tokenizer.ggml.add_bos_token` — whether to prepend BOS token
pub(crate) const TOKENIZER_ADD_BOS: &str = "tokenizer.ggml.add_bos_token";

/// `tokenizer.ggml.vocab_size` — vocabulary size (alternative location)
pub(crate) const TOKENIZER_VOCAB_SIZE: &str = "tokenizer.ggml.vocab_size";

/// `tokenizer.ggml.tokens.size` — vocabulary size (test factory location)
#[allow(dead_code)]
pub(crate) const TOKENIZER_TOKENS_SIZE: &str = "tokenizer.ggml.tokens.size";

// ─── Architecture-parameterized key suffixes ─────────────────────────────────
//
// Use with `arch_key(arch, SUFFIX)` to get the full `{arch}.{suffix}` key.

/// `{arch}.embedding_length` — hidden dimension / embedding size
pub(crate) const EMBEDDING_LENGTH: &str = "embedding_length";

/// `{arch}.block_count` — number of transformer layers
pub(crate) const BLOCK_COUNT: &str = "block_count";

/// `{arch}.attention.head_count` — number of attention heads
pub(crate) const ATTENTION_HEAD_COUNT: &str = "attention.head_count";

/// `{arch}.attention.head_count_kv` — number of key-value heads (GQA)
pub(crate) const ATTENTION_HEAD_COUNT_KV: &str = "attention.head_count_kv";

/// `{arch}.attention.key_length` — per-head key dimension
pub(crate) const ATTENTION_KEY_LENGTH: &str = "attention.key_length";

/// `{arch}.attention.value_length` — per-head value dimension
pub(crate) const ATTENTION_VALUE_LENGTH: &str = "attention.value_length";

/// `{arch}.attention.layer_norm_rms_epsilon` — RMSNorm epsilon
pub(crate) const ATTENTION_LAYER_NORM_RMS_EPSILON: &str = "attention.layer_norm_rms_epsilon";

/// `{arch}.attention.layer_norm_epsilon` — LayerNorm epsilon (GPT-2/Phi-2)
pub(crate) const ATTENTION_LAYER_NORM_EPSILON: &str = "attention.layer_norm_epsilon";

/// `{arch}.context_length` — maximum sequence length
pub(crate) const CONTEXT_LENGTH: &str = "context_length";

/// `{arch}.rope.freq_base` — RoPE frequency base (LLaMA: 10000, Qwen2: 1000000)
pub(crate) const ROPE_FREQ_BASE: &str = "rope.freq_base";

/// `{arch}.rope.scaling.type` — RoPE scaling type (none, linear, yarn, neox)
pub(crate) const ROPE_SCALING_TYPE: &str = "rope.scaling.type";

/// `{arch}.feed_forward_length` — FFN intermediate dimension
pub(crate) const FEED_FORWARD_LENGTH: &str = "feed_forward_length";

/// `{arch}.vocab_size` — vocabulary size (architecture-specific location)
pub(crate) const VOCAB_SIZE: &str = "vocab_size";

/// `{arch}.expert_count` — total expert count for Mixture-of-Experts
/// (e.g. 128 for Qwen3-Coder-30B-A3B-Instruct).
pub(crate) const EXPERT_COUNT: &str = "expert_count";

/// `{arch}.expert_used_count` — top-k experts selected per token
/// (e.g. 8 for Qwen3-Coder-30B-A3B-Instruct).
pub(crate) const EXPERT_USED_COUNT: &str = "expert_used_count";

/// `{arch}.expert_feed_forward_length` — per-expert FFN intermediate dim
/// (e.g. 768 for Qwen3-Coder-30B-A3B-Instruct).
pub(crate) const EXPERT_FEED_FORWARD_LENGTH: &str = "expert_feed_forward_length";

/// PMAT-810: `{arch}.attn_logit_softcapping` — Gemma2 attention-logit tanh
/// softcap constant (50.0 for gemma-2-*). Applied as `cap*tanh(scores/cap)`
/// before the attention softmax.
pub(crate) const ATTN_LOGIT_SOFTCAPPING: &str = "attn_logit_softcapping";

/// PMAT-810: `{arch}.final_logit_softcapping` — Gemma2 final lm_head tanh
/// softcap constant (30.0 for gemma-2-*). Applied as `cap*tanh(logits/cap)`
/// after the output projection.
pub(crate) const FINAL_LOGIT_SOFTCAPPING: &str = "final_logit_softcapping";

/// PMAT-810: `{arch}.attention.query_pre_attn_scalar` — Gemma2 pre-attention
/// query scale denominator. The attention scale is `1/sqrt(query_pre_attn_scalar)`
/// instead of the usual `1/sqrt(head_dim)`. Equals `head_dim` (256) for
/// gemma-2-2b but differs for 9b/27b (224). llama.cpp defaults it to
/// `n_embd_head_k` (= key_length = head_dim) when this key is absent.
pub(crate) const QUERY_PRE_ATTN_SCALAR: &str = "attention.query_pre_attn_scalar";

// ─── Key construction ────────────────────────────────────────────────────────

/// Construct an architecture-parameterized GGUF metadata key.
///
/// Returns `"{arch}.{suffix}"` where `suffix` is one of the constants above.
///
/// # Examples
///
/// ```rust,ignore
/// use realizar::gguf::keys;
/// let key = keys::arch_key("llama", keys::EMBEDDING_LENGTH);
/// assert_eq!(key, "llama.embedding_length");
/// ```
#[must_use]
pub(crate) fn arch_key(arch: &str, suffix: &str) -> String {
    format!("{arch}.{suffix}")
}

/// Build an injective CUDA layer-weight cache key encoding `(layer_idx, role, ptr)`.
#[must_use]
pub(crate) fn cuda_layer_weight_cache_key(layer_idx: usize, role: &str, ptr: usize) -> String {
    format!("l{layer_idx}_{role}_{ptr:016x}")
}
/// Build an injective CUDA LM-head weight cache key disjoint from all layer keys.
#[must_use]
pub(crate) fn cuda_lm_head_cache_key(ptr: usize) -> String {
    format!("lm_head_{ptr:016x}")
}

#[cfg(test)]
mod cache_key_tests {
    use super::{cuda_layer_weight_cache_key as lkey, cuda_lm_head_cache_key as lmkey};
    use std::collections::HashSet;
    #[test]
    fn test_cuda_layer_weight_cache_key_injectivity() {
        let k = lkey(3, "q", 0x1a2b);
        assert_eq!(k, "l3_q_0000000000001a2b");
        assert_ne!(k, lkey(4, "q", 0x1a2b));
        assert_ne!(k, lkey(3, "q", 0x1a2c));
        let ks: HashSet<_> = [
            "qkv", "q", "k", "v", "attn_out", "ffn_up", "ffn_down", "gate",
        ]
        .into_iter()
        .map(|r| lkey(3, r, 0x1a2b))
        .collect();
        assert_eq!(ks.len(), 8);
        assert_eq!(lmkey(0x1a2b), "lm_head_0000000000001a2b");
        assert!(!ks.contains(&lmkey(0x1a2b)));
    }
}
