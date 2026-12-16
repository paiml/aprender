//! Types for `/v1/fine_tuning/jobs`, `/cancel`, `/events`, and `/checkpoints` (`#8662` PR 17–18).

use serde::{Deserialize, Serialize};

/// Lifecycle state of a fine-tuning job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FineTuningStatus {
    /// Job is queued awaiting worker pickup.
    Queued,
    /// Job is actively training.
    Running,
    /// Job finished successfully.
    Succeeded,
    /// Job terminated with an error.
    Failed,
    /// Job was cancelled before completion.
    Cancelled,
}

/// Request payload for `POST /v1/fine_tuning/jobs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateFineTuningJobRequest {
    /// Base model identifier or path.
    pub model: String,
    /// Training dataset file identifier.
    pub training_file: String,
    /// Optional held-out validation file identifier.
    #[serde(default)]
    pub validation_file: Option<String>,
}

/// Stored fine-tuning job resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FineTuningJob {
    /// Unique job identifier (`ftjob-<n>`).
    pub id: String,
    /// Base model identifier.
    pub model: String,
    /// Training dataset file identifier.
    pub training_file: String,
    /// Optional validation dataset file identifier.
    pub validation_file: Option<String>,
    /// Current lifecycle status.
    pub status: FineTuningStatus,
    /// Creation timestamp (Unix seconds).
    pub created_at: u64,
    /// Completion/cancellation timestamp (Unix seconds), if terminal.
    pub finished_at: Option<u64>,
}

/// One event row returned by `GET /v1/fine_tuning/jobs/{id}/events`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FineTuningEvent {
    /// Strictly increasing 1-based sequence number.
    pub seq: u64,
    /// Event timestamp (Unix seconds).
    pub created_at: u64,
    /// Severity level (`info`, `warn`, `error`).
    pub level: String,
    /// Human-readable event message.
    pub message: String,
}

/// One checkpoint row returned by `GET /v1/fine_tuning/jobs/{id}/checkpoints`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FineTuningCheckpoint {
    /// Unique checkpoint identifier.
    pub id: String,
    /// Optimizer step at which the checkpoint was written.
    pub step_number: u64,
    /// SHA-256 digest of the checkpoint artifact.
    pub sha256: String,
    /// Creation timestamp (Unix seconds).
    pub created_at: u64,
}
