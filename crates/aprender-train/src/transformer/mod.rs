//! Transformer module with full model implementation and weight loading
//!
//! This module provides:
//! - `Transformer` - Complete transformer model for language modeling
//! - `TransformerConfig` - Model architecture configuration
//! - `load_safetensors_weights` - Load weights from SafeTensors files
//! - `Architecture` - Model architecture type for weight mapping
//! - `MultiHeadAttentionWithLoRA` - Attention with deep LoRA injection
//! - `LoRAProjection` - Linear projection with LoRA adapters

mod attention;
mod block;
mod config;
pub(crate) mod cuda_block;
mod embedding;
mod encoder;
mod encoder_block;
mod feedforward;
pub mod init;
#[cfg(test)]
mod lora_attention_gradient_tests;
mod model;
mod norm;
mod ple;
#[cfg(test)]
mod proj_lora_qv_gradient_tests;
pub mod qsa;
pub mod qwen4_fixture;
pub mod qwen4_gated_residual;
pub mod qwen4_gdn_ops;
pub mod qwen4_hybrid;
#[cfg(feature = "realizar")]
pub mod qwen4_moe;
#[cfg(all(test, feature = "realizar"))]
mod qwen4_moe_gradient_tests;
#[cfg(feature = "realizar")]
pub mod qwen4_qsa_attn;
#[cfg(feature = "realizar")]
pub mod qwen4_qsa_ops;
#[cfg(feature = "realizar")]
pub mod qwen4_real_gdn_block;
#[cfg(feature = "realizar")]
pub mod qwen4_real_gdn_load;
#[cfg(feature = "realizar")]
pub mod qwen4_real_load;
#[cfg(feature = "realizar")]
pub mod qwen4_real_qsa_block;
#[cfg(feature = "realizar")]
pub mod qwen4_real_qsa_load;
#[cfg(feature = "realizar")]
pub mod qwen4_receipt;
pub(crate) mod weights;
#[cfg(feature = "gpu")]
pub mod wgpu_block;

pub use attention::{LoRAProjection, MultiHeadAttention, MultiHeadAttentionWithLoRA};
pub use config::{ModelArchitecture, TransformerConfig};
#[cfg(feature = "cuda")]
pub use cuda_block::{
    BlockWeights, CudaBlock, CudaGradWorkspace, CudaNf4TransformerBlock, CudaTransformerBlock,
    GpuBlockOptimizerState,
};
#[cfg(not(feature = "cuda"))]
pub use cuda_block::{CudaBlock, CudaTransformerBlock};
#[cfg(feature = "cuda")]
pub(crate) use cuda_block::{CudaBlockScratch, CudaLoraGradWorkspace, GpuLoraOptimizerState};
pub use embedding::LearnedPositionEmbedding;
pub use encoder::EncoderModel;
pub use encoder_block::EncoderBlock;
pub use feedforward::EncoderFeedForward;
pub use model::Transformer;
pub use norm::LayerNorm;
pub use ple::{FrozenNgramTable, PleLayer};
#[cfg(not(target_arch = "wasm32"))]
pub use qwen4_fixture::build_seeded_qwen4_pipeline;
pub use qwen4_fixture::{
    build_seeded_qwen4_transformer, qwen4_fixture_config, qwen4_fixture_spec,
    qwen4_fixture_vram_budget_bytes, qwen4_fixture_weight_checksum, QWEN4_FIXTURE_DEFAULT_SEED,
};
pub use weights::{load_safetensors_weights, validate_weights, Architecture};
#[cfg(feature = "gpu")]
pub use wgpu_block::WgpuForwardPass;
pub mod deltanet;
