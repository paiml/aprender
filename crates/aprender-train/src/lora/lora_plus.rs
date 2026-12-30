//! LoRA+ (Efficient Low Rank Adaptation of Large Models) — differential learning rates.
//!
//! LoRA+ assigns a higher learning rate to the `B` adapter matrix than to the `A` adapter
//! matrix (`lr_b = lr_a * lr_ratio`, default `lr_ratio = 16.0`), improving feature learning
//! stability and convergence speed on wide networks.
//!
//! Reference: Hayou, Ghosh, & Yu (2024). "LoRA+: Efficient Low Rank Adaptation of Large
//! Models." ICML 2024 (arXiv:2402.12354).

use super::LoRALayer;
use serde::{Deserialize, Serialize};

/// Default LoRA+ `B`-to-`A` learning rate multiplier recommended by Hayou et al. (2024).
pub const DEFAULT_LORA_PLUS_RATIO: f64 = 16.0;

/// Errors returned by [`LoraPlusConfig`] validation and learning rate computation.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LoraPlusError {
    /// Base learning rate (`lr_a`) is non-finite or `<= 0.0`.
    #[error("invalid LoRA+ base learning rate: {lr} (must be finite and > 0.0)")]
    InvalidBaseLr { lr: f64 },
    /// Differential learning rate ratio (`lr_b / lr_a`) is non-finite or `<= 0.0`.
    #[error("invalid LoRA+ lr_ratio: {ratio} (must be finite and > 0.0)")]
    InvalidLrRatio { ratio: f64 },
    /// Computed `lr_b` overflowed or underflowed outside finite positive range.
    #[error("computed LoRA+ lr_b {value} is not finite and positive")]
    LrOutOfRange { value: f64 },
}

/// Role of a parameter tensor for LoRA+ differential learning-rate assignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AdapterRole {
    /// Down-projection adapter matrix `A` (uses `lr_a`).
    MatrixA,
    /// Up-projection adapter matrix `B` (uses `lr_b = lr_a * lr_ratio`).
    MatrixB,
    /// Any non-adapter parameter (uses `lr_a`).
    Other,
}

#[derive(Deserialize)]
struct RawLoraPlusConfig {
    base_lr: f64,
    lr_ratio: f64,
}

/// Validated LoRA+ differential learning-rate configuration.
///
/// Guarantees finite `base_lr > 0.0`, finite `lr_ratio > 0.0`, and finite positive `lr_b`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawLoraPlusConfig")]
pub struct LoraPlusConfig {
    base_lr: f64,
    lr_ratio: f64,
}

impl TryFrom<RawLoraPlusConfig> for LoraPlusConfig {
    type Error = LoraPlusError;

    fn try_from(raw: RawLoraPlusConfig) -> Result<Self, Self::Error> {
        Self::new(raw.base_lr, raw.lr_ratio)
    }
}

impl LoraPlusConfig {
    /// Constructs a validated LoRA+ configuration with explicit `base_lr` and `lr_ratio`.
    pub fn new(base_lr: f64, lr_ratio: f64) -> Result<Self, LoraPlusError> {
        if !base_lr.is_finite() || base_lr <= 0.0 {
            return Err(LoraPlusError::InvalidBaseLr { lr: base_lr });
        }
        if !lr_ratio.is_finite() || lr_ratio <= 0.0 {
            return Err(LoraPlusError::InvalidLrRatio { ratio: lr_ratio });
        }
        let lr_b = base_lr * lr_ratio;
        if !lr_b.is_finite() || lr_b <= 0.0 {
            return Err(LoraPlusError::LrOutOfRange { value: lr_b });
        }
        Ok(Self { base_lr, lr_ratio })
    }

    /// Constructs a validated LoRA+ configuration using [`DEFAULT_LORA_PLUS_RATIO`] (`16.0`).
    pub fn with_default_ratio(base_lr: f64) -> Result<Self, LoraPlusError> {
        Self::new(base_lr, DEFAULT_LORA_PLUS_RATIO)
    }

    /// Learning rate for LoRA `A` matrices (and non-adapter parameters).
    #[must_use]
    pub const fn lr_a(&self) -> f64 {
        self.base_lr
    }

    /// Learning rate for LoRA `B` matrices (`lr_a * lr_ratio`).
    #[must_use]
    pub fn lr_b(&self) -> f64 {
        self.base_lr * self.lr_ratio
    }

    /// Configured `lr_b / lr_a` ratio.
    #[must_use]
    pub const fn lr_ratio(&self) -> f64 {
        self.lr_ratio
    }

    /// Returns the learning rate for a given [`AdapterRole`].
    #[must_use]
    pub fn lr_for_role(&self, role: AdapterRole) -> f64 {
        match role {
            AdapterRole::MatrixB => self.lr_b(),
            AdapterRole::MatrixA | AdapterRole::Other => self.lr_a(),
        }
    }

    /// Returns `lr_a` as `f32`, failing closed on underflow/overflow.
    pub fn lr_a_f32(&self) -> Result<f32, LoraPlusError> {
        let v = self.lr_a() as f32;
        if !v.is_finite() || v <= 0.0 {
            return Err(LoraPlusError::LrOutOfRange { value: f64::from(v) });
        }
        Ok(v)
    }

    /// Returns `lr_b` as `f32`, failing closed on underflow/overflow.
    pub fn lr_b_f32(&self) -> Result<f32, LoraPlusError> {
        let v = self.lr_b() as f32;
        if !v.is_finite() || v <= 0.0 {
            return Err(LoraPlusError::LrOutOfRange { value: f64::from(v) });
        }
        Ok(v)
    }
}

/// Partitioned parameter indices for LoRA+ optimizer parameter groups.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoraPlusParamGroups {
    /// Indices of LoRA `A` matrices (trained at `lr_a`).
    pub group_a: Vec<usize>,
    /// Indices of LoRA `B` matrices (trained at `lr_b = lr_a * lr_ratio`).
    pub group_b: Vec<usize>,
    /// Indices of all other parameters (trained at `lr_a`).
    pub group_other: Vec<usize>,
}

/// Classifies a named parameter into [`AdapterRole`] (`lora_a`, `lora_b`, or `Other`).
#[must_use]
pub fn classify_param_role(name: &str) -> AdapterRole {
    let lower = name.to_ascii_lowercase();
    if lower.contains("lora_b") || lower.ends_with(".b") || lower.ends_with("_b") {
        AdapterRole::MatrixB
    } else if lower.contains("lora_a") || lower.ends_with(".a") || lower.ends_with("_a") {
        AdapterRole::MatrixA
    } else {
        AdapterRole::Other
    }
}

/// Partitions named parameters into LoRA+ `A`, `B`, and `Other` index groups.
#[must_use]
pub fn partition_named_params<S: AsRef<str>>(names: &[S]) -> LoraPlusParamGroups {
    let mut group_a = Vec::new();
    let mut group_b = Vec::new();
    let mut group_other = Vec::new();
    for (idx, name) in names.iter().enumerate() {
        match classify_param_role(name.as_ref()) {
            AdapterRole::MatrixA => group_a.push(idx),
            AdapterRole::MatrixB => group_b.push(idx),
            AdapterRole::Other => group_other.push(idx),
        }
    }
    LoraPlusParamGroups { group_a, group_b, group_other }
}

/// Applies one differential-LR SGD update directly to a [`LoRALayer`]'s `A` and `B`
/// adapters using `lr_a` for `A` and `lr_b = lr_a * lr_ratio` for `B`.
pub fn apply_lora_plus_sgd_step(
    layer: &mut LoRALayer,
    grad_a: &[f32],
    grad_b: &[f32],
    config: &LoraPlusConfig,
) -> Result<(), LoraPlusError> {
    let lr_a = config.lr_a_f32()?;
    let lr_b = config.lr_b_f32()?;
    for (w, &g) in layer.lora_a_mut().data_mut().iter_mut().zip(grad_a) {
        *w -= lr_a * g;
    }
    for (w, &g) in layer.lora_b_mut().data_mut().iter_mut().zip(grad_b) {
        *w -= lr_b * g;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tensor;

    #[test]
    fn test_lora_plus_default_ratio_and_roles() {
        let cfg = LoraPlusConfig::with_default_ratio(1e-4).expect("valid config");
        assert!((cfg.lr_a() - 1e-4).abs() < 1e-12);
        assert!((cfg.lr_ratio() - 16.0).abs() < 1e-12);
        assert!((cfg.lr_b() - 1.6e-3).abs() < 1e-12);
        assert!((cfg.lr_for_role(AdapterRole::MatrixA) - 1e-4).abs() < 1e-12);
        assert!((cfg.lr_for_role(AdapterRole::MatrixB) - 1.6e-3).abs() < 1e-12);
        assert!((cfg.lr_for_role(AdapterRole::Other) - 1e-4).abs() < 1e-12);
    }

    #[test]
    fn test_lora_plus_rejects_invalid_params_and_serde() {
        assert!(matches!(LoraPlusConfig::new(0.0, 16.0), Err(LoraPlusError::InvalidBaseLr { .. })));
        assert!(matches!(
            LoraPlusConfig::new(-1e-4, 16.0),
            Err(LoraPlusError::InvalidBaseLr { .. })
        ));
        assert!(matches!(
            LoraPlusConfig::new(f64::NAN, 16.0),
            Err(LoraPlusError::InvalidBaseLr { .. })
        ));
        assert!(matches!(
            LoraPlusConfig::new(1e-4, 0.0),
            Err(LoraPlusError::InvalidLrRatio { .. })
        ));
        assert!(matches!(
            LoraPlusConfig::new(1e-4, f64::INFINITY),
            Err(LoraPlusError::InvalidLrRatio { .. })
        ));
        assert!(matches!(
            LoraPlusConfig::new(1e308, 16.0),
            Err(LoraPlusError::LrOutOfRange { .. })
        ));

        let bad_json = r#"{"base_lr": 0.001, "lr_ratio": -2.0}"#;
        assert!(serde_json::from_str::<LoraPlusConfig>(bad_json).is_err());

        let ok_json = r#"{"base_lr": 0.001, "lr_ratio": 8.0}"#;
        let parsed: LoraPlusConfig = serde_json::from_str(ok_json).expect("valid json");
        assert!((parsed.lr_b() - 0.008).abs() < 1e-12);
    }

    #[test]
    fn test_lora_plus_param_partitioning() {
        let names = [
            "layers.0.q_proj.lora_a.weight",
            "layers.0.q_proj.lora_b.weight",
            "layers.0.norm.weight",
            "layers.1.v_proj.a",
            "layers.1.v_proj.b",
        ];
        let groups = partition_named_params(&names);
        assert_eq!(groups.group_a, vec![0, 3]);
        assert_eq!(groups.group_b, vec![1, 4]);
        assert_eq!(groups.group_other, vec![2]);
    }

    #[test]
    fn test_lora_plus_sgd_step_enforces_exact_ratio() {
        let base = Tensor::from_vec(vec![0.0; 16], false);
        let mut layer = LoRALayer::new(base, 4, 4, 2, 4.0);
        let a_before = layer.lora_a().data().to_vec();
        let b_before = layer.lora_b().data().to_vec();

        let grad_a = vec![1.0f32; a_before.len()];
        let grad_b = vec![1.0f32; b_before.len()];
        let cfg = LoraPlusConfig::new(1e-3, 16.0).expect("valid config");
        apply_lora_plus_sgd_step(&mut layer, &grad_a, &grad_b, &cfg).expect("step succeeds");

        let delta_a = (a_before[0] - layer.lora_a().data()[0]).abs();
        let delta_b = (b_before[0] - layer.lora_b().data()[0]).abs();
        let ratio = delta_b / delta_a;
        assert!((ratio - 16.0).abs() < 1e-4, "expected step ratio 16.0, got {ratio}");
    }
}
