//! LoRA+ (Differential Learning Rates for LoRA Adapters)
//!
//! Standard LoRA uses the same learning rate for both low-rank matrices `A` and `B`.
//! LoRA+ shows that for wide networks, using a larger learning rate for `B` than `A`
//! (`eta_B = lambda * eta_A`, typically `lambda = 16`) yields optimal feature learning
//! and significantly faster convergence.
//!
//! Reference: Hayou, S., Ghosh, N., & Yu, B. (2024).
//! "LoRA+: Efficient Low Rank Adaptation of Large Models." ICML 2024.

use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// Default learning-rate ratio `eta_B / eta_A` recommended by Hayou et al. (2024).
pub const DEFAULT_LR_RATIO: f32 = 16.0;

/// Default base learning rate `eta_A`.
pub const DEFAULT_BASE_LR: f32 = 1e-4;

/// Configuration for LoRA+ differential learning rates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoRaPlusConfig {
    /// Base learning rate applied to LoRA matrix `A` (and non-LoRA base parameters).
    pub base_lr: f32,
    /// Multiplicative ratio `eta_B / eta_A` applied to LoRA matrix `B` (default: `16.0`).
    pub lr_ratio: f32,
    /// Decoupled weight decay coefficient (default: `0.0`).
    pub weight_decay: f32,
}

impl Default for LoRaPlusConfig {
    fn default() -> Self {
        Self { base_lr: DEFAULT_BASE_LR, lr_ratio: DEFAULT_LR_RATIO, weight_decay: 0.0 }
    }
}

impl LoRaPlusConfig {
    /// Create a new LoRA+ configuration with the given base learning rate and ratio.
    pub fn new(base_lr: f32, lr_ratio: f32) -> Self {
        Self { base_lr, lr_ratio, weight_decay: 0.0 }
    }

    /// Set the decoupled weight decay coefficient.
    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Validate that all hyperparameters are finite and within valid domains.
    ///
    /// Requires `base_lr > 0`, `lr_ratio > 0`, `weight_decay >= 0`, and all finite.
    pub fn validate(&self) -> Result<()> {
        if !self.base_lr.is_finite() || self.base_lr <= 0.0 {
            return Err(Error::ConfigError(format!(
                "LoRA+ base_lr must be finite and > 0, got {}",
                self.base_lr
            )));
        }
        if !self.lr_ratio.is_finite() || self.lr_ratio <= 0.0 {
            return Err(Error::ConfigError(format!(
                "LoRA+ lr_ratio must be finite and > 0, got {}",
                self.lr_ratio
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(Error::ConfigError(format!(
                "LoRA+ weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        let lr_b = self.base_lr * self.lr_ratio;
        if !lr_b.is_finite() {
            return Err(Error::ConfigError(format!(
                "LoRA+ effective lr_b (base_lr * lr_ratio) overflowed: {lr_b}"
            )));
        }
        Ok(())
    }

    /// Compute the effective learning rate for a parameter group.
    ///
    /// - `MatrixA`: `base_lr`
    /// - `MatrixB`: `base_lr * lr_ratio`
    /// - `Base`: `base_lr`
    pub fn effective_lr(&self, group: LoRaPlusParamGroup) -> f32 {
        match group {
            LoRaPlusParamGroup::MatrixA | LoRaPlusParamGroup::Base => self.base_lr,
            LoRaPlusParamGroup::MatrixB => self.base_lr * self.lr_ratio,
        }
    }
}

/// Parameter group classification for LoRA+ differential learning rates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LoRaPlusParamGroup {
    /// LoRA down-projection matrix `A` (uses `base_lr`).
    MatrixA,
    /// LoRA up-projection matrix `B` (uses `base_lr * lr_ratio`).
    MatrixB,
    /// Non-LoRA / base model parameter (uses `base_lr`).
    Base,
}

/// Deterministically classify a parameter name into `MatrixA`, `MatrixB`, or `Base`.
///
/// Recognizes standard PEFT and Entrenar naming conventions (case-insensitive):
/// - Dot-separated `lora_a` / `lora_b` segments (e.g. `q_proj.lora_a.weight`, `q_proj.lora_B.default.weight`)
/// - Suffixes `_lora_a` / `_lora_b` or `_a` / `_b` on the parameter leaf (ignoring `.weight`/`.bias`/`.default`)
pub fn classify_lora_param(name: &str) -> LoRaPlusParamGroup {
    let lower = name.to_ascii_lowercase();
    if let Some(group) = classify_explicit_lora_segment(&lower) {
        return group;
    }
    let stripped = strip_param_suffix(&lower);
    let leaf = stripped.rsplit('.').next().unwrap_or(stripped);
    if leaf == "lora_a" || leaf.ends_with("_a") {
        LoRaPlusParamGroup::MatrixA
    } else if leaf == "lora_b" || leaf.ends_with("_b") {
        LoRaPlusParamGroup::MatrixB
    } else {
        LoRaPlusParamGroup::Base
    }
}

fn classify_explicit_lora_segment(lower: &str) -> Option<LoRaPlusParamGroup> {
    for segment in lower.rsplit('.') {
        if segment == "lora_a" || segment.ends_with("_lora_a") {
            return Some(LoRaPlusParamGroup::MatrixA);
        }
        if segment == "lora_b" || segment.ends_with("_lora_b") {
            return Some(LoRaPlusParamGroup::MatrixB);
        }
    }
    None
}

fn strip_param_suffix(mut s: &str) -> &str {
    for suffix in [".weight", ".bias", ".default"] {
        if let Some(trimmed) = s.strip_suffix(suffix) {
            s = trimmed;
        }
    }
    s
}

/// Per-tensor AdamW moment state used by [`LoRaPlusScheduler::adamw_step`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoRaPlusAdamWState {
    /// First-moment exponential moving average.
    pub m: Vec<f32>,
    /// Second-moment exponential moving average.
    pub v: Vec<f32>,
    /// Number of completed optimizer steps.
    pub step: usize,
}

impl LoRaPlusAdamWState {
    /// Create a zero-initialized AdamW state for a parameter slice of length `len`.
    pub fn zeros(len: usize) -> Self {
        Self { m: vec![0.0; len], v: vec![0.0; len], step: 0 }
    }
}

/// Differential learning-rate scheduler and update helper for LoRA+.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoRaPlusScheduler {
    config: LoRaPlusConfig,
    beta1: f32,
    beta2: f32,
    eps: f32,
}

impl LoRaPlusScheduler {
    /// Create a validated LoRA+ scheduler with standard AdamW defaults
    /// (`beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`).
    pub fn new(config: LoRaPlusConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config, beta1: 0.9, beta2: 0.999, eps: 1e-8 })
    }

    /// Override AdamW momentum and stability parameters.
    pub fn with_adam_params(mut self, beta1: f32, beta2: f32, eps: f32) -> Result<Self> {
        if !beta1.is_finite() || !(0.0..1.0).contains(&beta1) {
            return Err(Error::ConfigError(format!(
                "LoRA+ beta1 must be finite in [0, 1), got {beta1}"
            )));
        }
        if !beta2.is_finite() || !(0.0..1.0).contains(&beta2) {
            return Err(Error::ConfigError(format!(
                "LoRA+ beta2 must be finite in [0, 1), got {beta2}"
            )));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Error::ConfigError(format!("LoRA+ eps must be finite and > 0, got {eps}")));
        }
        self.beta1 = beta1;
        self.beta2 = beta2;
        self.eps = eps;
        Ok(self)
    }

    /// Return the underlying [`LoRaPlusConfig`].
    pub fn config(&self) -> &LoRaPlusConfig {
        &self.config
    }

    /// Effective learning rate for a given parameter group.
    pub fn lr_for_group(&self, group: LoRaPlusParamGroup) -> f32 {
        self.config.effective_lr(group)
    }

    /// Effective learning rate inferred from a parameter name.
    pub fn lr_for_param(&self, name: &str) -> f32 {
        self.config.effective_lr(classify_lora_param(name))
    }

    /// Apply a single differential SGD step (with decoupled weight decay) to `A` and `B`.
    pub fn sgd_step(
        &self,
        lora_a: &mut [f32],
        grad_a: &[f32],
        lora_b: &mut [f32],
        grad_b: &[f32],
    ) -> Result<()> {
        validate_pair(lora_a, grad_a, "lora_a")?;
        validate_pair(lora_b, grad_b, "lora_b")?;

        let lr_a = self.lr_for_group(LoRaPlusParamGroup::MatrixA);
        let lr_b = self.lr_for_group(LoRaPlusParamGroup::MatrixB);
        apply_sgd_slice(lora_a, grad_a, lr_a, self.config.weight_decay);
        apply_sgd_slice(lora_b, grad_b, lr_b, self.config.weight_decay);
        Ok(())
    }

    /// Apply a single SGD step to a named parameter using its classified group LR.
    pub fn sgd_step_named(&self, name: &str, params: &mut [f32], grads: &[f32]) -> Result<()> {
        validate_pair(params, grads, name)?;
        let lr = self.lr_for_param(name);
        apply_sgd_slice(params, grads, lr, self.config.weight_decay);
        Ok(())
    }

    /// Apply a single differential AdamW step to `A` and `B` using separate moment states.
    pub fn adamw_step(
        &self,
        lora_a: &mut [f32],
        grad_a: &[f32],
        state_a: &mut LoRaPlusAdamWState,
        lora_b: &mut [f32],
        grad_b: &[f32],
        state_b: &mut LoRaPlusAdamWState,
    ) -> Result<()> {
        validate_adamw_inputs(lora_a, grad_a, state_a, "lora_a")?;
        validate_adamw_inputs(lora_b, grad_b, state_b, "lora_b")?;

        let lr_a = self.lr_for_group(LoRaPlusParamGroup::MatrixA);
        let lr_b = self.lr_for_group(LoRaPlusParamGroup::MatrixB);
        self.apply_adamw_slice(lora_a, grad_a, state_a, lr_a);
        self.apply_adamw_slice(lora_b, grad_b, state_b, lr_b);
        Ok(())
    }

    fn apply_adamw_slice(
        &self,
        params: &mut [f32],
        grads: &[f32],
        state: &mut LoRaPlusAdamWState,
        lr: f32,
    ) {
        state.step = state.step.saturating_add(1);
        let t = state.step as i32;
        let bias_corr1 = 1.0 - self.beta1.powi(t);
        let bias_corr2 = 1.0 - self.beta2.powi(t);
        let decay_factor = 1.0 - lr * self.config.weight_decay;

        for (((w, &g), m), v) in
            params.iter_mut().zip(grads.iter()).zip(state.m.iter_mut()).zip(state.v.iter_mut())
        {
            *m = self.beta1 * *m + (1.0 - self.beta1) * g;
            *v = self.beta2 * *v + (1.0 - self.beta2) * g * g;
            let m_hat = *m / bias_corr1;
            let v_hat = *v / bias_corr2;
            *w = *w * decay_factor - lr * m_hat / (v_hat.sqrt() + self.eps);
        }
    }
}

fn validate_pair(params: &[f32], grads: &[f32], label: &str) -> Result<()> {
    if params.len() != grads.len() {
        return Err(Error::ShapeMismatch { expected: vec![params.len()], got: vec![grads.len()] });
    }
    if params.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "LoRA+ {label} contains non-finite parameter values"
        )));
    }
    if grads.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidGradient(format!(
            "LoRA+ {label} contains non-finite gradient values"
        )));
    }
    Ok(())
}

fn validate_adamw_inputs(
    params: &[f32],
    grads: &[f32],
    state: &LoRaPlusAdamWState,
    label: &str,
) -> Result<()> {
    validate_pair(params, grads, label)?;
    if state.m.len() != params.len() || state.v.len() != params.len() {
        return Err(Error::ShapeMismatch {
            expected: vec![params.len()],
            got: vec![state.m.len(), state.v.len()],
        });
    }
    if state.m.iter().any(|x| !x.is_finite()) || state.v.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "LoRA+ {label} AdamW state contains non-finite values"
        )));
    }
    Ok(())
}

fn apply_sgd_slice(params: &mut [f32], grads: &[f32], lr: f32, weight_decay: f32) {
    let decay_factor = 1.0 - lr * weight_decay;
    for (w, &g) in params.iter_mut().zip(grads.iter()) {
        *w = *w * decay_factor - lr * g;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config_is_valid_with_ratio_16() {
        let cfg = LoRaPlusConfig::default();
        assert!(cfg.validate().is_ok());
        assert!((cfg.lr_ratio - 16.0).abs() < f32::EPSILON);
        assert!((cfg.base_lr - DEFAULT_BASE_LR).abs() < f32::EPSILON);
        assert!((cfg.weight_decay - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_effective_lr_exact_ratio() {
        let cfg = LoRaPlusConfig::new(2e-4, 16.0);
        let lr_a = cfg.effective_lr(LoRaPlusParamGroup::MatrixA);
        let lr_b = cfg.effective_lr(LoRaPlusParamGroup::MatrixB);
        let lr_base = cfg.effective_lr(LoRaPlusParamGroup::Base);

        assert!((lr_a - 2e-4).abs() < 1e-10);
        assert!((lr_base - lr_a).abs() < 1e-10);
        assert!((lr_b / lr_a - cfg.lr_ratio).abs() < 1e-6);
    }

    #[test]
    fn test_config_validation_rejects_invalid_values() {
        let invalid_cases = [
            LoRaPlusConfig { base_lr: 0.0, lr_ratio: 16.0, weight_decay: 0.0 },
            LoRaPlusConfig { base_lr: -1e-4, lr_ratio: 16.0, weight_decay: 0.0 },
            LoRaPlusConfig { base_lr: f32::NAN, lr_ratio: 16.0, weight_decay: 0.0 },
            LoRaPlusConfig { base_lr: f32::INFINITY, lr_ratio: 16.0, weight_decay: 0.0 },
            LoRaPlusConfig { base_lr: 1e-4, lr_ratio: 0.0, weight_decay: 0.0 },
            LoRaPlusConfig { base_lr: 1e-4, lr_ratio: -4.0, weight_decay: 0.0 },
            LoRaPlusConfig { base_lr: 1e-4, lr_ratio: f32::NAN, weight_decay: 0.0 },
            LoRaPlusConfig { base_lr: 1e-4, lr_ratio: 16.0, weight_decay: -0.01 },
            LoRaPlusConfig { base_lr: 1e-4, lr_ratio: 16.0, weight_decay: f32::INFINITY },
            LoRaPlusConfig { base_lr: f32::MAX, lr_ratio: 2.0, weight_decay: 0.0 },
        ];
        for cfg in invalid_cases {
            assert!(cfg.validate().is_err(), "expected validation failure for {cfg:?}");
        }
    }

    #[test]
    fn test_classify_lora_param_conventions() {
        let matrix_a_names = [
            "model.layers.0.self_attn.q_proj.lora_a.weight",
            "model.layers.0.self_attn.q_proj.lora_A.default.weight",
            "layers.3.v_proj.lora_a",
            "q_proj_lora_a",
            "q_proj_a",
            "q_proj_a.weight",
            "lora_a",
        ];
        for name in matrix_a_names {
            assert_eq!(
                classify_lora_param(name),
                LoRaPlusParamGroup::MatrixA,
                "expected MatrixA for {name}"
            );
        }

        let matrix_b_names = [
            "model.layers.0.self_attn.q_proj.lora_b.weight",
            "model.layers.0.self_attn.q_proj.lora_B.default.weight",
            "layers.3.v_proj.lora_b",
            "q_proj_lora_b",
            "q_proj_b",
            "q_proj_b.weight",
            "lora_b",
        ];
        for name in matrix_b_names {
            assert_eq!(
                classify_lora_param(name),
                LoRaPlusParamGroup::MatrixB,
                "expected MatrixB for {name}"
            );
        }

        let base_names = [
            "model.layers.0.self_attn.q_proj.weight",
            "model.embed_tokens.weight",
            "lm_head.weight",
            "layers.0.input_layernorm.weight",
            "",
        ];
        for name in base_names {
            assert_eq!(
                classify_lora_param(name),
                LoRaPlusParamGroup::Base,
                "expected Base for {name}"
            );
        }
    }

    #[test]
    fn test_sgd_step_applies_exact_differential_ratio() {
        let cfg = LoRaPlusConfig::new(1e-3, 16.0);
        let sched = LoRaPlusScheduler::new(cfg).expect("valid config");

        let mut a = vec![1.0, -2.0, 0.5, 3.0];
        let mut b = vec![1.0, -2.0, 0.5, 3.0];
        let grad = vec![0.25, -0.5, 1.0, -0.125];
        let a_init = a.clone();
        let b_init = b.clone();

        sched.sgd_step(&mut a, &grad, &mut b, &grad).expect("sgd step");

        for i in 0..a.len() {
            let delta_a = a_init[i] - a[i];
            let delta_b = b_init[i] - b[i];
            // f32 subtraction `a_init - a` has ~1 ULP (~1e-7 * |a|) error; divided by
            // |delta_a| ~ 1.25e-4 and scaled by 16 gives up to ~1.5e-2 ratio error.
            assert!(
                (delta_b / delta_a - 16.0).abs() < 2e-2,
                "expected ratio 16.0 at {i}, got {}",
                delta_b / delta_a
            );
        }
    }

    #[test]
    fn test_adamw_step_applies_exact_differential_ratio() {
        let cfg = LoRaPlusConfig::new(1e-3, 8.0);
        let sched = LoRaPlusScheduler::new(cfg).expect("valid config");

        let mut a = vec![0.5, -0.5, 1.0, -1.0];
        let mut b = a.clone();
        let grad = vec![0.2, -0.4, 0.8, -0.1];
        let mut state_a = LoRaPlusAdamWState::zeros(a.len());
        let mut state_b = LoRaPlusAdamWState::zeros(b.len());

        let a_init = a.clone();
        let b_init = b.clone();

        sched
            .adamw_step(&mut a, &grad, &mut state_a, &mut b, &grad, &mut state_b)
            .expect("adamw step");

        assert_eq!(state_a.step, 1);
        assert_eq!(state_b.step, 1);

        for i in 0..a.len() {
            let delta_a = a_init[i] - a[i];
            let delta_b = b_init[i] - b[i];
            // f32 subtraction `a_init - a` has ~1 ULP error over |delta_a| ~ 1e-3.
            assert!(
                (delta_b / delta_a - 8.0).abs() < 1e-3,
                "expected AdamW ratio 8.0 at {i}, got {}",
                delta_b / delta_a
            );
        }
    }

    #[test]
    fn test_scheduler_rejects_mismatched_and_non_finite_inputs() {
        let sched = LoRaPlusScheduler::new(LoRaPlusConfig::default()).expect("valid");
        let mut a = vec![1.0, 2.0];
        let mut b = vec![1.0, 2.0];

        assert!(sched.sgd_step(&mut a, &[0.1], &mut b, &[0.1, 0.2]).is_err());
        assert!(sched.sgd_step(&mut a, &[f32::NAN, 0.1], &mut b, &[0.1, 0.2]).is_err());

        let mut bad_a = vec![f32::INFINITY, 1.0];
        assert!(sched.sgd_step(&mut bad_a, &[0.1, 0.2], &mut b, &[0.1, 0.2]).is_err());
    }

    #[test]
    fn test_sgd_step_named_routes_by_param_name() {
        let sched = LoRaPlusScheduler::new(LoRaPlusConfig::new(1e-2, 10.0)).expect("valid");
        let mut w_a = vec![0.0];
        let mut w_b = vec![0.0];
        let mut w_base = vec![0.0];
        let g = [1.0];

        sched.sgd_step_named("layers.0.q_proj.lora_a.weight", &mut w_a, &g).expect("step a");
        sched.sgd_step_named("layers.0.q_proj.lora_b.weight", &mut w_b, &g).expect("step b");
        sched.sgd_step_named("layers.0.q_proj.weight", &mut w_base, &g).expect("step base");

        assert!((w_a[0] - (-1e-2)).abs() < 1e-7);
        assert!((w_b[0] - (-1e-1)).abs() < 1e-7);
        assert!((w_base[0] - w_a[0]).abs() < 1e-7);
    }
}
