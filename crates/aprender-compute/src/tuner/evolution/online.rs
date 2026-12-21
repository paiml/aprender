//! Online learning with SGD updates (MLT-12)
//!
//! Momentum SGD with replay buffer for catastrophic forgetting prevention.

use super::super::pretrained;

/// Online learning state for SGD updates (MLT-12)
#[derive(Debug, Clone, Default)]
pub struct OnlineLearner {
    /// Current weights
    pub(super) weights: Vec<f32>,
    /// Learning rate
    learning_rate: f32,
    /// Momentum term
    momentum: f32,
    /// Velocity for momentum SGD
    velocity: Vec<f32>,
    /// Number of updates
    num_updates: usize,
    /// Exponential moving average of loss
    ema_loss: f32,
    /// Replay buffer for catastrophic forgetting prevention
    replay_buffer: Vec<(Vec<f32>, f32)>,
    /// Max replay buffer size
    replay_buffer_size: usize,
}

impl OnlineLearner {
    /// Create new online learner with pretrained weights
    pub fn new() -> Self {
        let weights = pretrained::THROUGHPUT_WEIGHTS.to_vec();
        let velocity = vec![0.0; weights.len()];
        Self {
            weights,
            learning_rate: 0.001,
            momentum: 0.9,
            velocity,
            num_updates: 0,
            ema_loss: 0.0,
            replay_buffer: Vec::new(),
            replay_buffer_size: 100,
        }
    }

    /// Create learner with custom learning rate (non-positive or non-finite values are ignored)
    pub fn with_learning_rate(mut self, lr: f32) -> Self {
        if lr.is_finite() && lr > 0.0 {
            self.learning_rate = lr;
        }
        self
    }

    /// Observe a new sample and update weights (SGD step).
    ///
    /// Ignores non-finite inputs and updates that would produce non-finite
    /// weights, leaving learner state untouched.
    pub fn observe(&mut self, features: &[f32], actual_throughput: f32) {
        if features.len() + 1 != self.weights.len()
            || !actual_throughput.is_finite()
            || !features.iter().all(|x| x.is_finite())
        {
            return;
        }

        // Forward pass: predict
        let predicted = self.predict(features);
        let error = predicted - actual_throughput;

        // Compute candidate EMA loss and momentum SGD update atomically
        let alpha = 0.1;
        let next_ema = alpha * error.abs() + (1.0 - alpha) * self.ema_loss;
        let mut next_velocity = self.velocity.clone();
        let mut next_weights = self.weights.clone();
        next_velocity[0] = self.momentum * next_velocity[0] - self.learning_rate * (2.0 * error);
        next_weights[0] += next_velocity[0];
        for (i, &x) in features.iter().enumerate() {
            let grad = 2.0 * error * x;
            next_velocity[i + 1] = self.momentum * next_velocity[i + 1] - self.learning_rate * grad;
            next_weights[i + 1] += next_velocity[i + 1];
        }
        if !next_weights.iter().all(|w| w.is_finite()) {
            return;
        }
        self.ema_loss = next_ema;
        self.velocity = next_velocity;
        self.weights = next_weights;

        // Add to replay buffer
        if self.replay_buffer.len() >= self.replay_buffer_size {
            // Remove oldest
            self.replay_buffer.remove(0);
        }
        self.replay_buffer.push((features.to_vec(), actual_throughput));

        self.num_updates += 1;

        // Periodic replay to prevent catastrophic forgetting
        if self.num_updates % 10 == 0 && !self.replay_buffer.is_empty() {
            self.replay_step();
        }
    }

    /// Replay a random sample from buffer
    fn replay_step(&mut self) {
        if self.replay_buffer.is_empty() {
            return;
        }

        // Simple: replay oldest sample
        let (features, target) = self.replay_buffer[0].clone();

        let predicted = self.predict(&features);
        let error = predicted - target;

        // Smaller learning rate for replay
        let replay_lr = self.learning_rate * 0.1;
        let mut next_weights = self.weights.clone();
        next_weights[0] -= replay_lr * 2.0 * error;
        for (i, &x) in features.iter().enumerate() {
            next_weights[i + 1] -= replay_lr * 2.0 * error * x;
        }
        if next_weights.iter().all(|w| w.is_finite()) {
            self.weights = next_weights;
        }
    }

    /// Predict throughput
    pub fn predict(&self, features: &[f32]) -> f32 {
        let Some(&bias) = self.weights.first() else {
            return 0.0;
        };
        if features.is_empty() {
            return bias; // bias-only prediction
        }
        contract_pre_predict!(features);
        let mut result = bias;
        for (i, &x) in features.iter().enumerate() {
            if i + 1 < self.weights.len() {
                result += self.weights[i + 1] * x;
            }
        }
        result.max(0.0) // Throughput must be non-negative
    }

    /// Get current weights
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Get number of updates
    pub fn num_updates(&self) -> usize {
        self.num_updates
    }

    /// Get current EMA loss
    pub fn ema_loss(&self) -> f32 {
        self.ema_loss
    }

    /// Check if model is converging (loss decreasing)
    pub fn is_converging(&self) -> bool {
        self.ema_loss < 0.15 // 15% MAPE threshold
    }
}

#[cfg(test)]
#[path = "online_tests.rs"]
mod tests;
