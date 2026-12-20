//! ML-Tuner Evolution (Phase 14)
//!
//! Online learning, calibration, and bandit-based kernel selection.

mod bandit;
mod online;

pub use bandit::{KernelArm, KernelBandit};
pub use online::OnlineLearner;

use serde::{Deserialize, Serialize};

use super::brick_tuner::BrickTuner;
use super::features::TunerFeatures;
use super::hardware_identity::HardwareIdentity;
use super::models::KernelRecommendation;
use super::pretrained;

// ============================================================================
// CalibrationResult
// ============================================================================

/// Calibration result from first-run auto-tuning (MLT-11)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationResult {
    /// Calibrated throughput regressor weights
    pub throughput_weights: Vec<f32>,
    /// Local MAPE achieved
    pub local_mape: f32,
    /// Improvement over pretrained (percentage)
    pub improvement_pct: f32,
    /// Hardware fingerprint
    pub hardware_id: String,
    /// Calibration duration in seconds
    pub duration_secs: f32,
    /// Number of micro-benchmarks run
    pub num_benchmarks: usize,
}

// ============================================================================
// BrickTuner Evolution Methods
// ============================================================================

impl BrickTuner {
    // =========================================================================
    // MLT-10: Pre-trained Weights
    // =========================================================================

    /// Create tuner with pre-trained weights from benchmark corpus
    ///
    /// This is the recommended initialization for production use.
    /// Pre-trained on 10,000+ samples from CI benchmark runs.
    pub fn with_pretrained() -> Self {
        let mut tuner = Self::new();

        // Override heuristic weights with pretrained
        tuner.throughput.weights = pretrained::THROUGHPUT_WEIGHTS.to_vec();
        tuner.throughput.mape = 0.082; // 8.2% MAPE from training
        tuner.throughput.sample_count = 10_000;

        // Update feature importance
        tuner.throughput.feature_importance = pretrained::FEATURE_IMPORTANCE
            .iter()
            .map(|(_, name, importance)| (name.to_string(), *importance))
            .collect();

        tuner.version = format!("{}-pretrained", Self::VERSION);
        tuner
    }

    // =========================================================================
    // MLT-11: First-Run Calibration
    // =========================================================================

    /// Synthetic calibration is forbidden (F-DS-05); use [`Self::calibrate_with_observations`].
    pub fn calibrate(&mut self) -> Result<CalibrationResult, super::error::TunerError> {
        Err(super::error::TunerError::TrainingFailed(
            "Synthetic calibration is disabled (F-DS-05): supply real BrickProfiler observations via calibrate_with_observations()".into(),
        ))
    }

    /// Calibrate throughput weights from real `BrickProfiler` observations for `hardware`.
    #[allow(clippy::cast_precision_loss)]
    pub fn calibrate_with_observations(
        &mut self,
        hardware: &HardwareIdentity,
        observations: &[(TunerFeatures, f32)],
    ) -> Result<CalibrationResult, super::error::TunerError> {
        hardware.validate()?;
        if observations.is_empty() {
            return Err(super::error::TunerError::InsufficientData(0));
        }
        for (f, tps) in observations {
            if !tps.is_finite() || *tps <= 0.0 {
                return Err(super::error::TunerError::InvalidFeature(format!(
                    "calibration throughput must be finite and > 0, got {tps}"
                )));
            }
            if f.to_vector().iter().any(|v| !v.is_finite()) {
                return Err(super::error::TunerError::InvalidFeature(
                    "calibration features must be finite".into(),
                ));
            }
        }
        let start = std::time::Instant::now();
        let mut learner = OnlineLearner::new().with_learning_rate(0.01);
        for _ in 0..10 {
            observations.iter().for_each(|(f, t)| learner.observe(&f.to_vector(), *t));
        }
        let prev = self.throughput.mape;
        self.throughput.weights = learner.weights().to_vec();
        let err: f32 = observations
            .iter()
            .map(|(f, t)| ((learner.predict(&f.to_vector()) - t) / t).abs())
            .sum();
        let local_mape = err / observations.len() as f32;
        self.throughput.mape = local_mape;
        self.sample_count = observations.len();
        self.hardware_identity = Some(hardware.clone());
        let improvement_pct =
            if prev > 0.0 { ((prev - local_mape) / prev * 100.0).max(0.0) } else { 0.0 };
        self.version = format!("{}-calibrated", Self::VERSION);
        Ok(CalibrationResult {
            throughput_weights: self.throughput.weights.clone(),
            local_mape,
            improvement_pct,
            hardware_id: hardware.key(),
            duration_secs: start.elapsed().as_secs_f32(),
            num_benchmarks: observations.len(),
        })
    }

    // =========================================================================
    // MLT-12: Online Learning
    // =========================================================================

    /// Create an online learner for continuous improvement
    pub fn online_learner(&self) -> OnlineLearner {
        let mut learner = OnlineLearner::new();
        learner.weights = self.throughput.weights.clone();
        learner
    }

    /// Update tuner with observations from online learner
    pub fn apply_online_updates(&mut self, learner: &OnlineLearner) {
        if learner.num_updates() > 0 {
            self.throughput.weights = learner.weights().to_vec();
            self.throughput.sample_count += learner.num_updates();
            self.version = format!("{}-online-{}", Self::VERSION, learner.num_updates());
        }
    }

    // =========================================================================
    // MLT-13: Bandit Kernel Selection
    // =========================================================================

    /// Create a bandit for kernel exploration
    pub fn kernel_bandit(&self) -> KernelBandit {
        KernelBandit::new()
    }

    /// Get kernel recommendation using bandit (exploration mode)
    #[allow(clippy::cast_precision_loss)] // Hash modulo 1000 ensures value fits in f32
    pub fn recommend_kernel_with_exploration(
        &self,
        features: &TunerFeatures,
        bandit: &KernelBandit,
        explore_prob: f32,
    ) -> KernelRecommendation {
        // Decide: explore or exploit?
        let do_explore = {
            use std::collections::hash_map::DefaultHasher;
            use std::hash::{Hash, Hasher};
            let mut hasher = DefaultHasher::new();
            bandit.total_pulls.hash(&mut hasher);
            features.batch_size_norm.to_bits().hash(&mut hasher);
            (hasher.finish() % 1000) as f32 / 1000.0 < explore_prob
        };

        if do_explore {
            // Explore: use bandit selection
            let kernel = bandit.select();
            KernelRecommendation {
                top_kernel: kernel,
                confidence: 0.5, // Lower confidence for exploration
                alternatives: vec![],
            }
        } else {
            // Exploit: use model prediction
            self.kernel.predict(features)
        }
    }
}
