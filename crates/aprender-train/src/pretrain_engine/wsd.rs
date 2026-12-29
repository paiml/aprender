//! Warmup-Stable-Decay (WSD) learning-rate schedule (APR-PRETRAIN-001 §2.4).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::{PretrainError, Result, StepIndex};

/// Learning-rate pair for 2D hidden matrices and 1D/embedding/router auxiliaries.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LrValues {
    /// Learning rate for 2D matrix parameters (Muon / AdamW).
    pub matrix_lr: f32,
    /// Learning rate for 1D, embedding, and router parameters (AdamW).
    pub aux_lr: f32,
}

/// Cooldown curve shape during the WSD decay phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecayKind {
    /// Linear decay from peak LR to `min_lr_ratio * peak`.
    Linear,
    /// Cosine half-wave decay from peak LR to `min_lr_ratio * peak`.
    Cosine,
}

/// Pure deterministic learning-rate schedule enabling exact resume and WSD branching.
pub trait LrSchedule: Send + Sync {
    /// Computes the exact learning rates for `step`.
    fn lr_at(&self, step: StepIndex) -> LrValues;
}

/// Warmup-Stable-Decay (WSD) schedule: linear warmup -> flat plateau -> cooldown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WsdSchedule {
    peak: LrValues,
    total_steps: u64,
    warmup_steps: u64,
    decay_start_step: u64,
    min_lr_ratio: f64,
    decay_kind: DecayKind,
}

impl WsdSchedule {
    /// Constructs a validated WSD schedule, rejecting non-finite or non-positive peak LRs.
    pub fn new(
        peak: LrValues,
        total_steps: u64,
        warmup_steps: u64,
        decay_fraction: f64,
        min_lr_ratio: f64,
        decay_kind: DecayKind,
    ) -> Result<Self> {
        if !peak.matrix_lr.is_finite()
            || peak.matrix_lr <= 0.0
            || !peak.aux_lr.is_finite()
            || peak.aux_lr <= 0.0
        {
            return Err(PretrainError::InvalidConfig(
                "WSD peak learning rates must be finite and positive".into(),
            ));
        }
        if total_steps == 0 {
            return Err(PretrainError::InvalidConfig("WSD total_steps must be > 0".into()));
        }
        if !decay_fraction.is_finite() || !(0.0..=1.0).contains(&decay_fraction) {
            return Err(PretrainError::InvalidConfig(format!(
                "WSD decay_fraction ({decay_fraction}) must be in [0.0, 1.0]"
            )));
        }
        if !min_lr_ratio.is_finite() || !(0.0..=1.0).contains(&min_lr_ratio) {
            return Err(PretrainError::InvalidConfig(format!(
                "WSD min_lr_ratio ({min_lr_ratio}) must be in [0.0, 1.0]"
            )));
        }
        let decay_steps = ((total_steps as f64) * decay_fraction).round() as u64;
        let decay_start_step = total_steps.saturating_sub(decay_steps).max(warmup_steps);
        Ok(Self { peak, total_steps, warmup_steps, decay_start_step, min_lr_ratio, decay_kind })
    }

    /// Returns the step index where cooldown begins.
    #[must_use]
    pub const fn decay_start_step(&self) -> u64 {
        self.decay_start_step
    }

    fn scale_at(&self, step: StepIndex) -> f64 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return ((step + 1) as f64) / (self.warmup_steps as f64);
        }
        if step < self.decay_start_step || self.decay_start_step >= self.total_steps {
            return 1.0;
        }
        let decay_len = (self.total_steps - self.decay_start_step).max(1) as f64;
        let progress = ((step - self.decay_start_step) as f64 / decay_len).clamp(0.0, 1.0);
        let factor = match self.decay_kind {
            DecayKind::Linear => 1.0 - progress,
            DecayKind::Cosine => 0.5 * (1.0 + (PI * progress).cos()),
        };
        self.min_lr_ratio + (1.0 - self.min_lr_ratio) * factor
    }
}

impl LrSchedule for WsdSchedule {
    fn lr_at(&self, step: StepIndex) -> LrValues {
        let s = self.scale_at(step) as f32;
        LrValues { matrix_lr: self.peak.matrix_lr * s, aux_lr: self.peak.aux_lr * s }
    }
}

#[cfg(test)]
#[path = "wsd_tests.rs"]
mod tests;
