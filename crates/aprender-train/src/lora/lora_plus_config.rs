//! LoRA+ configuration and strict parameter-group routing.
//!
//! Assigns differential learning rates `eta_B = lr_ratio * eta_A` to LoRA `B` matrices
//! while keeping `eta_A` for LoRA `A` and base parameters (Hayou et al., 2024, ICML 2024).

use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// Default learning-rate ratio `eta_B / eta_A` recommended by Hayou et al. (2024).
pub const DEFAULT_LR_RATIO: f32 = 16.0;

/// Default base learning rate `eta_A`.
pub const DEFAULT_BASE_LR: f32 = 1e-4;

#[derive(Deserialize)]
struct LoRaPlusConfigRaw {
    base_lr: f32,
    lr_ratio: f32,
    weight_decay: f32,
}

/// Configuration for LoRA+ differential learning rates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "LoRaPlusConfigRaw")]
pub struct LoRaPlusConfig {
    /// Base learning rate applied to LoRA matrix `A` and non-LoRA base parameters.
    pub base_lr: f32,
    /// Multiplicative ratio `eta_B / eta_A` applied to LoRA matrix `B` (default: `16.0`).
    pub lr_ratio: f32,
    /// Decoupled weight decay coefficient (default: `0.0`).
    pub weight_decay: f32,
}

impl TryFrom<LoRaPlusConfigRaw> for LoRaPlusConfig {
    type Error = Error;

    fn try_from(raw: LoRaPlusConfigRaw) -> Result<Self> {
        let cfg =
            Self { base_lr: raw.base_lr, lr_ratio: raw.lr_ratio, weight_decay: raw.weight_decay };
        cfg.validate()?;
        Ok(cfg)
    }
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

    /// Validate that all hyperparameters and effective decay factors are finite and in-domain.
    ///
    /// Requires `base_lr > 0`, `lr_ratio > 0`, `weight_decay >= 0`, finite `lr_b = base_lr * lr_ratio`,
    /// and `lr * weight_decay < 1.0` for both `base_lr` and `lr_b` (preventing sign inversion).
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
        if !lr_b.is_finite() || lr_b <= 0.0 {
            return Err(Error::ConfigError(format!(
                "LoRA+ effective lr_b (base_lr * lr_ratio) invalid: {lr_b}"
            )));
        }
        let decay_a = self.base_lr * self.weight_decay;
        let decay_b = lr_b * self.weight_decay;
        if !decay_a.is_finite() || decay_a >= 1.0 || !decay_b.is_finite() || decay_b >= 1.0 {
            return Err(Error::ConfigError(format!(
                "LoRA+ lr * weight_decay must be finite and < 1.0 (got a={decay_a}, b={decay_b})"
            )));
        }
        Ok(())
    }

    /// Compute the effective learning rate for a parameter group.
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

/// Strictly classify a parameter name into `MatrixA`, `MatrixB`, or `Base`.
///
/// Only explicit LoRA segments (case-insensitive, `.`-delimited) are routed to `MatrixA`/`MatrixB`:
/// - `lora_a`, `lora_embedding_a`, `*_lora_a`, `*_lora_embedding_a` -> [`LoRaPlusParamGroup::MatrixA`]
/// - `lora_b`, `lora_embedding_b`, `*_lora_b`, `*_lora_embedding_b` -> [`LoRaPlusParamGroup::MatrixB`]
///
/// Non-LoRA weights such as `proj_b.weight`, `norm_b.bias`, or `head_a.weight` always map to `Base`.
pub fn classify_lora_param(name: &str) -> LoRaPlusParamGroup {
    let lower = name.to_ascii_lowercase();
    for segment in lower.rsplit('.') {
        if is_lora_segment(segment, 'a') {
            return LoRaPlusParamGroup::MatrixA;
        }
        if is_lora_segment(segment, 'b') {
            return LoRaPlusParamGroup::MatrixB;
        }
    }
    LoRaPlusParamGroup::Base
}

fn is_lora_segment(seg: &str, matrix: char) -> bool {
    let (exact, emb, suf_exact, suf_emb) = match matrix {
        'a' => ("lora_a", "lora_embedding_a", "_lora_a", "_lora_embedding_a"),
        _ => ("lora_b", "lora_embedding_b", "_lora_b", "_lora_embedding_b"),
    };
    seg == exact || seg == emb || seg.ends_with(suf_exact) || seg.ends_with(suf_emb)
}

#[cfg(test)]
#[path = "lora_plus_config_tests.rs"]
mod tests;
