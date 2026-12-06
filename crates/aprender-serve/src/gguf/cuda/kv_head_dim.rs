//! Shape the GPU attention path runs at, read from the model config.
//!
//! Qwen3-0.6B has `hidden_dim = 1024` and 16 heads, but its GGUF carries an explicit
//! `attention.key_length = 128`. Deriving the head dimension as `hidden_dim / num_heads`
//! gives 64, so the GPU KV cache and Flash Decoding are sized for the wrong head width.
//! The parity gate then rejects the model (cosine 0.45) and apr falls back to CPU.

use crate::gguf::GGUFConfig;

/// `(num_heads, num_kv_heads, head_dim)` for the GPU KV cache and attention kernels.
///
/// `head_dim` is the config's explicit head dimension when present, else `hidden_dim / num_heads`.
pub(super) fn gpu_attention_dims(config: &GGUFConfig) -> (usize, usize, usize) {
    (config.num_heads, config.num_kv_heads, config.head_dim())
}

#[cfg(test)]
mod tests {
    use super::gpu_attention_dims;
    use crate::gguf::GGUFConfig;

    fn qwen3_06b_config(explicit_head_dim: Option<usize>) -> GGUFConfig {
        GGUFConfig {
            architecture: "qwen3".to_string(),
            constraints: crate::gguf::ArchConstraints::from_architecture("qwen3"),
            hidden_dim: 1024,
            intermediate_dim: 3072,
            num_layers: 28,
            num_heads: 16,
            num_kv_heads: 8,
            vocab_size: 151_936,
            context_length: 40_960,
            rope_theta: 1_000_000.0,
            eps: 1e-6,
            rope_type: 2,
            explicit_head_dim,
            query_pre_attn_scalar: None,
            bos_token_id: None,
            eos_token_id: None,
        }
    }

    #[test]
    fn explicit_head_dim_wins_over_hidden_div_heads() {
        // Qwen3-0.6B: head_dim 128, not 1024 / 16 = 64.
        let cfg = qwen3_06b_config(Some(128));
        assert_eq!(gpu_attention_dims(&cfg), (16, 8, 128));
    }

    #[test]
    fn derives_head_dim_when_no_explicit_value() {
        let cfg = qwen3_06b_config(None);
        assert_eq!(gpu_attention_dims(&cfg), (16, 8, 64));
    }
}
