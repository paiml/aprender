//! Deterministic `events.jsonl` WAL state reducer for live training monitors (`TVU-03`, `#8662`).

use crate::{
    AndonCode, GpuTelemetry, JobStatus, MetricF32, SequencedTrainEvent, TrainEventPayload, WalError,
};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Reduced snapshot of a training run produced by replaying `SequencedTrainEvent` records.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingMonitorState {
    pub last_seq_id: Option<u64>,
    pub status: JobStatus,
    pub step: u64,
    pub epoch: u32,
    pub train_loss: Option<MetricF32>,
    pub eval_loss: Option<MetricF32>,
    pub perplexity: Option<MetricF32>,
    pub lr: Option<MetricF32>,
    pub grad_norm: Option<MetricF32>,
    pub tokens_per_sec: Option<MetricF32>,
    pub gpu: Option<GpuTelemetry>,
    pub andon_alerts: Vec<AndonCode>,
    pub last_checkpoint_step: Option<u64>,
    pub events_applied: u64,
}

impl Default for TrainingMonitorState {
    fn default() -> Self {
        Self {
            last_seq_id: None,
            status: JobStatus::Validating,
            step: 0,
            epoch: 0,
            train_loss: None,
            eval_loss: None,
            perplexity: None,
            lr: None,
            grad_norm: None,
            tokens_per_sec: None,
            gpu: None,
            andon_alerts: Vec::new(),
            last_checkpoint_step: None,
            events_applied: 0,
        }
    }
}

impl TrainingMonitorState {
    /// Applies one sequenced event, enforcing strictly monotonic `seq_id`.
    pub fn apply(&mut self, ev: &SequencedTrainEvent) -> Result<(), WalError> {
        if let Some(prev) = self.last_seq_id {
            if ev.seq_id <= prev {
                return Err(WalError::NonMonotonicSeq(prev, ev.seq_id));
            }
        }
        self.last_seq_id = Some(ev.seq_id);
        self.events_applied += 1;
        match ev.payload {
            TrainEventPayload::StateChanged { to, .. } => self.status = to,
            TrainEventPayload::StepMetrics {
                step,
                epoch,
                train_loss,
                lr,
                grad_norm,
                tokens_per_sec,
            } => {
                self.step = step;
                self.epoch = epoch;
                self.train_loss = Some(train_loss);
                self.lr = Some(lr);
                self.grad_norm = Some(grad_norm);
                self.tokens_per_sec = Some(tokens_per_sec);
            }
            TrainEventPayload::EvalMetrics {
                step,
                eval_loss,
                perplexity,
            } => {
                self.step = self.step.max(step);
                self.eval_loss = Some(eval_loss);
                self.perplexity = Some(perplexity);
            }
            TrainEventPayload::GpuTelemetry(g) => self.gpu = Some(g),
            TrainEventPayload::AndonAlert { code, .. } => self.andon_alerts.push(code),
            TrainEventPayload::CheckpointSaved { step, .. } => {
                self.last_checkpoint_step = Some(step);
            }
        }
        Ok(())
    }

    /// Replays a slice of sequenced events into a fresh [`TrainingMonitorState`].
    pub fn from_events(events: &[SequencedTrainEvent]) -> Result<Self, WalError> {
        let mut st = Self::default();
        for ev in events {
            st.apply(ev)?;
        }
        Ok(st)
    }

    /// Recovers a WAL file (`events.jsonl`) and reduces all valid CRC-verified events.
    pub fn from_wal_path(path: &Path) -> Result<Self, WalError> {
        let rec = crate::wal::recover_events_wal(path)?;
        Self::from_events(&rec.events)
    }
}
