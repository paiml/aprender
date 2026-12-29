//! Strict `apr-pretrain/v1` YAML configuration schema structs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Required schema identifier for APR-PRETRAIN-001 YAML manifests.
pub const SCHEMA_VERSION: &str = "apr-pretrain/v1";

/// Top-level `apr-pretrain/v1` YAML manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PretrainManifest {
    pub schema: String,
    pub run_id: String,
    pub seed: u64,
    pub tokenizer: TokenizerSpec,
    pub data: DataSpec,
    pub architecture: ArchSpec,
    pub optimizer: OptimSpec,
    pub jidoka: JidokaSpec,
}

/// Tokenizer configuration block.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerSpec {
    pub artifact: String,
    pub vocab_size_aligned: usize,
}

/// Data pipeline configuration block.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataSpec {
    pub seq_len: usize,
    pub global_batch_tokens: usize,
    pub stages: Vec<StageSpec>,
}

/// Single curriculum stage with token budget and domain mixture weights.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageSpec {
    pub name: String,
    pub tokens: u64,
    pub mixture: BTreeMap<String, f64>,
}

/// Architecture specification block.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArchSpec {
    pub family: String,
    pub d_model: usize,
    pub n_layers: usize,
    #[serde(default)]
    pub layer_pattern: Vec<String>,
    #[serde(default)]
    pub qk_norm: bool,
    #[serde(default)]
    pub moe: Option<MoeSpec>,
    #[serde(default)]
    pub mtp: Option<MtpSpec>,
    #[serde(default)]
    pub z_loss_weight: f64,
}

/// Fine-grained MoE configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoeSpec {
    pub num_experts: usize,
    pub active_experts: usize,
    #[serde(default)]
    pub shared_experts: usize,
    pub routing: String,
}

/// Multi-Token Prediction auxiliary head configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MtpSpec {
    pub num_layers: usize,
    pub loss_scaling_factor: f64,
}

/// Optimizer and LR schedule configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimSpec {
    pub matrix_opt: String,
    pub matrix_lr: f64,
    #[serde(default)]
    pub newton_schulz_steps: Option<usize>,
    pub aux_opt: String,
    pub aux_lr: f64,
    pub weight_decay: f64,
    #[serde(default)]
    pub mup_base_width: Option<usize>,
    pub schedule: ScheduleSpec,
}

/// Warmup-Stable-Decay (WSD) schedule configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleSpec {
    pub kind: String,
    pub warmup_steps: u64,
    pub decay_fraction: f64,
}

/// Jidoka stop-the-line thresholds.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JidokaSpec {
    pub max_grad_norm: f64,
    pub abort_on_nan_steps: u64,
    pub max_mtp_gap: f64,
    pub min_expert_load_ratio: f64,
    pub checkpoint_every_tokens: u64,
}
