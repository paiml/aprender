//! LoRA (Low-Rank Adaptation) implementation
//!
//! LoRA enables parameter-efficient fine-tuning of large pretrained models
//! by adding trainable low-rank decomposition matrices to frozen weights.

mod adapter;
mod config;
mod dora;
mod layer;
mod loftq;
mod loftq_quant;
mod loftq_svd;
mod lora_plus;
mod lora_plus_config;
mod multi_adapter;
mod neftune;
mod paged_optim;
mod pissa;
mod prng;
mod qlora;
mod qwen4_targets;
mod rs_scale;

#[cfg(test)]
mod benchmarks;
#[cfg(test)]
mod fd_gradient_tests;
#[cfg(test)]
mod gradient_tests;
#[cfg(test)]
mod rs_scale_tests;
#[cfg(test)]
mod train_to_loss_tests;

pub use adapter::{
    load_adapter, load_adapter_peft, merge_and_collect, merge_qlora_and_collect, save_adapter,
    save_adapter_peft, AdapterError, AdapterFormat, AdapterMetadata, LoRAAdapter, MergedModel,
    PeftAdapterBundle, PeftAdapterConfig,
};
#[cfg(feature = "hub-publish")]
pub use adapter::{
    merge_export_publish, merge_qlora_export_publish, MergePublishError, MergePublishResult,
};
pub use config::LoRAConfig;
pub use dora::DoRALayer;
pub use layer::{LoRALayer, LoRAScaling};
pub use loftq::{loftq_initialize, LoftQConfig, LoftQInitResult};
pub use loftq_quant::QuantizedBlockMatrix;
pub use lora_plus::{LoRaPlusAdamWState, LoRaPlusScheduler};
pub use lora_plus_config::{
    classify_lora_param, LoRaPlusConfig, LoRaPlusParamGroup, DEFAULT_BASE_LR, DEFAULT_LR_RATIO,
};
pub use multi_adapter::{MultiAdapterManager, NamedAdapter};
pub use neftune::{Neftune, NeftuneConfig, DEFAULT_NEFTUNE_ALPHA};
pub use paged_optim::{PagedOptimStates, PagedState, PagingStats, PagingStrategy, VramBudget};
pub use pissa::pissa_init;
pub use qlora::{MemoryStats, QLoRALayer};
pub use qwen4_targets::*;
pub use rs_scale::{LoraScaleError, RsLoraScale};

#[cfg(test)]
pub use benchmarks::{
    benchmark_model, run_transformer_benchmarks, BenchmarkResults, LayerMemoryStats,
};
