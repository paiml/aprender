//! APR-PRETRAIN-001 Phase 1 pure-Rust pre-training engine.
//!
//! Provides deterministic `.aprtok` shard loading, resumable cursor/mixture
//! scheduling (`PV-PRETRAIN-001`), causal/cross-doc masking (`PV-PRETRAIN-002`),
//! WSD learning-rate schedules, Jidoka training guards (`PV-PRETRAIN-005`/
//! `PV-PRETRAIN-006`), and atomic BLAKE3-verified checkpointing (`PV-PRETRAIN-007`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod aprtok;
mod aprtok_header;
mod aprtok_writer;
pub mod config;
mod config_validate;
pub mod cursor;
pub mod mixer;
mod mixer_types;
pub mod wsd;

pub use aprtok::{AprtokHeader, AprtokShard, TokenDtype, APRTOK_HEADER_BYTES};
pub use aprtok_writer::write_aprtok;
pub use config::{PretrainManifest, SCHEMA_VERSION};
pub use cursor::{PretrainCursor, ShardSpec, Xoshiro256PlusPlus};
pub use mixer::{can_attend, DataLoader, DomainShardSet, StageMixerLoader, TokenBatch};
pub use wsd::{DecayKind, LrSchedule, LrValues, WsdSchedule};

/// 32-byte BLAKE3 digest used for shard, vocabulary, and checkpoint integrity.
pub type Blake3Digest = [u8; 32];

/// Token identifier type across `.aprtok` shards and batches.
pub type TokenId = u32;

/// Monotonic optimization step index.
pub type StepIndex = u64;

/// Error taxonomy for `pretrain_engine` operations.
#[derive(Debug, Error)]
pub enum PretrainError {
    /// YAML schema or static configuration invariant violation.
    #[error("schema or config validation failed: {0}")]
    InvalidConfig(String),
    /// BLAKE3 digest mismatch on shard or checkpoint payload.
    #[error("integrity digest mismatch for {path}: expected {expected}, got {actual}")]
    DigestMismatch {
        /// Path of the offending file or artifact.
        path: String,
        /// Hex-encoded expected digest.
        expected: String,
        /// Hex-encoded actual digest.
        actual: String,
    },
    /// Cursor position or shard index out of valid bounds.
    #[error("cursor out of bounds: {0}")]
    CursorOutOfBounds(String),
    /// Backend computation failure.
    #[error("backend compute error: {0}")]
    Compute(String),
    /// Jidoka stop-the-line halt triggered during training.
    #[error("jidoka halt triggered at step {step}: {reason}")]
    JidokaHalt {
        /// Step at which the halt triggered.
        step: StepIndex,
        /// Human-readable cause of the halt.
        reason: String,
    },
    /// Filesystem or mmap I/O failure.
    #[error("checkpoint or shard I/O error: {0}")]
    CheckpointIo(#[from] std::io::Error),
}

/// Result alias for `pretrain_engine`.
pub type Result<T> = std::result::Result<T, PretrainError>;

/// Parameter group classification for hybrid Muon + AdamW optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParamGroupKind {
    /// 2D hidden projection/FFN matrices (Phase 1: AdamW; Phase 2+: Muon).
    HiddenMatrix2D,
    /// Embeddings, LM head, RMSNorm gains, and router gates (always AdamW).
    Aux1DOrEmbed,
}

/// Static metadata for a trainable parameter tensor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParamSpec {
    /// Deterministic canonical parameter index.
    pub id: usize,
    /// Hierarchical parameter name.
    pub name: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Optimizer group assignment.
    pub group: ParamGroupKind,
    /// μP width-scaling learning-rate multiplier (`1.0` in standard init).
    pub mup_lr_scale: f32,
    /// Whether decoupled weight decay applies to this parameter.
    pub weight_decay_eligible: bool,
}

/// Decomposition of composite pre-training loss.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LossBreakdown {
    /// Primary next-token cross-entropy loss.
    pub main_ce: f32,
    /// Auxiliary Multi-Token Prediction loss (`0.0` in dense baseline).
    pub mtp_aux: f32,
    /// Softmax partition Z-loss stabilizer.
    pub z_loss: f32,
    /// Weighted total loss.
    pub total: f32,
}

/// Forward pass telemetry emitted for μP and MoE monitoring.
#[derive(Debug, Clone)]
pub struct ForwardOutput {
    /// Composite loss breakdown.
    pub loss: LossBreakdown,
    /// Layer-wise activation RMS norms for μP coordinate checks (`PV-PRETRAIN-003`).
    pub layer_activation_rms: Vec<f32>,
    /// Optional per-expert token load ratios for MoE router monitoring (`PV-PRETRAIN-006`).
    pub expert_load_ratios: Option<Vec<f32>>,
}

/// Backend-agnostic tensor handle types.
pub trait DeviceBackend: Send + Sync + 'static {
    /// Parameter buffer handle.
    type ParamBuffer;
    /// Gradient buffer handle.
    type GradBuffer;
    /// Saved activations for backward pass.
    type ActivationCache;
}
