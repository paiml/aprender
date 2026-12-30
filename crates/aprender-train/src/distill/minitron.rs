//! Minitron prune-then-distill pipeline (Muralidharan et al., 2024).

use super::loss::DistillationLoss;
use ndarray::{Array2, Axis};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum MinitronError {
    #[error("width_keep_ratio must be finite and in (0.0, 1.0], got {0}")]
    InvalidWidthKeepRatio(f32),
    #[error("depth_keep_layers ({keep}) must be in 1..={total}")]
    InvalidDepthSelection { keep: usize, total: usize },
    #[error("temperature must be finite and > 0.0, got {0}")]
    InvalidTemperature(f32),
    #[error("alpha must be finite and in [0.0, 1.0], got {0}")]
    InvalidAlpha(f32),
    #[error("learning_rate must be finite and > 0.0, got {0}")]
    InvalidLearningRate(f32),
    #[error("invalid minitron input: {0}")]
    InvalidInput(&'static str),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinitronConfig {
    pub width_keep_ratio: f32,
    pub depth_keep_layers: usize,
    pub total_layers: usize,
    pub temperature: f32,
    pub alpha: f32,
    pub recovery_steps: usize,
    pub learning_rate: f32,
}

impl MinitronConfig {
    pub fn validate(&self) -> Result<(), MinitronError> {
        let (r, keep, total) = (self.width_keep_ratio, self.depth_keep_layers, self.total_layers);
        if !r.is_finite() || r <= 0.0 || r > 1.0 {
            return Err(MinitronError::InvalidWidthKeepRatio(r));
        }
        if total == 0 || keep == 0 || keep > total {
            return Err(MinitronError::InvalidDepthSelection { keep, total });
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(MinitronError::InvalidTemperature(self.temperature));
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 || self.alpha > 1.0 {
            return Err(MinitronError::InvalidAlpha(self.alpha));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(MinitronError::InvalidLearningRate(self.learning_rate));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinitronPlan {
    pub total_width: usize,
    pub kept_width: usize,
    pub width_mask: Vec<bool>,
    pub kept_width_indices: Vec<usize>,
    pub total_layers: usize,
    pub kept_layer_indices: Vec<usize>,
}

impl MinitronPlan {
    #[must_use]
    pub fn compression_ratio(&self) -> f32 {
        (self.total_width * self.total_layers) as f32
            / (self.kept_width * self.kept_layer_indices.len()).max(1) as f32
    }
    #[must_use]
    pub fn parameter_reduction_ratio(&self) -> f32 {
        1.0 - (1.0 / self.compression_ratio().max(1.0))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinitronRecoveryMetrics {
    pub initial_kl_loss: f32,
    pub final_kl_loss: f32,
    pub step_losses: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinitronReport {
    pub plan: MinitronPlan,
    pub recovery: MinitronRecoveryMetrics,
    pub parameter_reduction_ratio: f32,
    pub kept_width: usize,
    pub kept_layers: usize,
}

/// Per-channel L2 activation importance scores across `[samples, width]`.
pub fn l2_channel_importance(activations: &Array2<f32>) -> Result<Vec<f32>, MinitronError> {
    if activations.is_empty() || activations.iter().any(|v| !v.is_finite()) {
        return Err(MinitronError::InvalidInput("activations must be non-empty and finite"));
    }
    let cols = activations.axis_iter(Axis(1));
    Ok(cols.map(|c| c.iter().map(|&v| v * v).sum::<f32>().sqrt()).collect())
}

#[derive(Debug, Clone)]
pub struct MinitronPipeline {
    pub config: MinitronConfig,
}

impl MinitronPipeline {
    pub fn new(config: MinitronConfig) -> Result<Self, MinitronError> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn plan(&self, width: &[f32], layers: &[f32]) -> Result<MinitronPlan, MinitronError> {
        if width.is_empty()
            || layers.len() != self.config.total_layers
            || width.iter().chain(layers).any(|v| !v.is_finite())
        {
            return Err(MinitronError::InvalidInput("invalid or non-finite importance scores"));
        }
        let n = width.len();
        let kept_width = ((n as f32 * self.config.width_keep_ratio).round() as usize).clamp(1, n);
        let kept_width_indices = select_top_k(width, kept_width);
        let width_mask = (0..n).map(|i| kept_width_indices.binary_search(&i).is_ok()).collect();
        let kept_layer_indices = select_top_k(layers, self.config.depth_keep_layers);
        Ok(MinitronPlan {
            total_width: n,
            kept_width,
            width_mask,
            kept_width_indices,
            total_layers: self.config.total_layers,
            kept_layer_indices,
        })
    }

    pub fn run_recovery(
        &self,
        plan: &MinitronPlan,
        student: &mut Array2<f32>,
        teacher: &Array2<f32>,
        labels: &[usize],
    ) -> Result<MinitronReport, MinitronError> {
        let (batch, classes) = student.dim();
        let bad_shape = batch == 0 || classes == 0 || student.shape() != teacher.shape();
        let bad_labels = labels.len() != batch || labels.iter().any(|&l| l >= classes);
        if bad_shape || bad_labels || student.iter().chain(teacher.iter()).any(|v| !v.is_finite()) {
            return Err(MinitronError::InvalidInput("invalid or non-finite logits/labels"));
        }
        let (a, t) = (self.config.alpha, self.config.temperature);
        let loss_fn = DistillationLoss::new(t, a);
        let initial_kl_loss = loss_fn.forward(student, teacher, labels);
        let (t_soft, step) = (softmax_rows(teacher, t), self.config.learning_rate / batch as f32);
        let mut step_losses = Vec::with_capacity(self.config.recovery_steps);
        for _ in 0..self.config.recovery_steps {
            let (s_soft, s_hard) = (softmax_rows(student, t), softmax_rows(student, 1.0));
            for (i, &target) in labels.iter().enumerate() {
                for j in 0..classes {
                    let kd = a * t * (s_soft[[i, j]] - t_soft[[i, j]]);
                    let ce = (1.0 - a) * (s_hard[[i, j]] - f32::from(u8::from(j == target)));
                    student[[i, j]] -= step * (kd + ce);
                }
            }
            step_losses.push(loss_fn.forward(student, teacher, labels));
        }
        let final_kl_loss = step_losses.last().copied().unwrap_or(initial_kl_loss);
        Ok(MinitronReport {
            parameter_reduction_ratio: plan.parameter_reduction_ratio(),
            kept_width: plan.kept_width,
            kept_layers: plan.kept_layer_indices.len(),
            plan: plan.clone(),
            recovery: MinitronRecoveryMetrics { initial_kl_loss, final_kl_loss, step_losses },
        })
    }
}

fn select_top_k(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    idx.truncate(k);
    idx.sort_unstable();
    idx
}

fn softmax_rows(logits: &Array2<f32>, temperature: f32) -> Array2<f32> {
    let mut probs = logits / temperature;
    for mut row in probs.axis_iter_mut(Axis(0)) {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        row.mapv_inplace(|v| (v - m).exp());
        let inv = 1.0 / row.sum().max(f32::MIN_POSITIVE);
        row.mapv_inplace(|v| v * inv);
    }
    probs
}
