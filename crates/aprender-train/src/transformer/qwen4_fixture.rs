//! Small deterministic seeded Qwen4 (`qwen4_exp`) fixture model (#8638 G8a).
//!
//! Sized to fit constrained Jetson runners and NF4 block quantization (`NF4_BLOCK_SIZE = 64`).

#[cfg(not(target_arch = "wasm32"))]
use crate::finetune::instruct_pipeline::{InstructConfig, InstructPipeline};
use crate::lora::Qwen4ModelSpec;

use super::config::{ModelArchitecture, TransformerConfig};
use super::init::lock_init_seed;
use super::model::Transformer;

/// Default deterministic seed for the Qwen4 Jetson fixture model.
pub const QWEN4_FIXTURE_DEFAULT_SEED: u64 = 0x8638_0001;

/// Compact Jetson-sized `qwen4_exp` transformer configuration.
///
/// Dimensions (`hidden_size = 64`, `num_attention_heads = 2`, `num_kv_heads = 1`,
/// `intermediate_size = 128`, `num_hidden_layers = 4`, `vocab_size = 256`) mirror
/// `qwen4_exp` conventions (`attention_bias = false`, `rope_theta = 10_000_000.0`,
/// 4-layer hybrid cycle) while ensuring every projection weight matrix is divisible
/// by `NF4_BLOCK_SIZE` (64).
#[must_use]
pub fn qwen4_fixture_config() -> TransformerConfig {
    TransformerConfig {
        hidden_size: 64,
        num_attention_heads: 2,
        num_kv_heads: 1,
        intermediate_size: 128,
        num_hidden_layers: 4,
        vocab_size: 256,
        max_position_embeddings: 128,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000_000.0,
        use_bias: false,
        head_dim_override: None,
        architecture: ModelArchitecture::Decoder,
        hf_architecture: Some("Qwen4ExpForConditionalGeneration".into()),
        hf_model_type: Some("qwen4_exp".into()),
        tie_word_embeddings: true,
    }
}

/// Companion [`Qwen4ModelSpec`] matching the compact Qwen4 fixture geometry.
#[must_use]
pub const fn qwen4_fixture_spec() -> Qwen4ModelSpec {
    Qwen4ModelSpec {
        num_hidden_layers: 4,
        hidden_size: 64,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 32,
        full_attention_interval: 4,
        q_gate_mult: 2,
        linear_num_key_heads: 2,
        linear_num_value_heads: 4,
        linear_key_head_dim: 16,
        linear_value_head_dim: 16,
        num_experts: 8,
        moe_intermediate_size: 64,
        shared_expert_intermediate_size: 64,
    }
}

/// Estimated training VRAM footprint (bytes) for the fixture at `max_seq_len`.
#[must_use]
pub fn qwen4_fixture_vram_budget_bytes(max_seq_len: usize) -> usize {
    qwen4_fixture_config().total_training_vram_bytes_shared(max_seq_len)
}

/// Construct a deterministic seeded Qwen4 fixture [`Transformer`].
#[must_use]
pub fn build_seeded_qwen4_transformer(seed: u64) -> Transformer {
    let _guard = lock_init_seed(seed);
    Transformer::new(&qwen4_fixture_config())
}

/// Deterministic FNV-1a checksum over all named parameter bits of a fixture model.
#[must_use]
pub fn qwen4_fixture_weight_checksum(model: &Transformer) -> u64 {
    let mut params = model.named_parameters();
    params.sort_by(|(a, _), (b, _)| a.cmp(b));
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let prime: u64 = 0x0100_0000_01b3;
    for (name, tensor) in params {
        for &byte in name.as_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(prime);
        }
        for &val in tensor.data() {
            for byte in val.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(prime);
            }
        }
    }
    hash
}

/// Construct a deterministic seeded Qwen4 [`InstructPipeline`] ready for CPU or CUDA fine-tuning.
///
/// # Errors
/// Returns an error if `instruct_config` uses unsupported LoRA targets.
#[cfg(not(target_arch = "wasm32"))]
pub fn build_seeded_qwen4_pipeline(
    seed: u64,
    instruct_config: InstructConfig,
) -> crate::Result<InstructPipeline> {
    let _guard = lock_init_seed(seed);
    InstructPipeline::new(&qwen4_fixture_config(), instruct_config)
}
