//! LoRA+ differential learning-rate scaling (Hayou et al., 2024).
//!
//! Uses a higher learning rate for the `B` projection (`lr_b = lr_a * lr_ratio`,
//! default `lr_ratio = 16.0`) to improve feature learning stability and convergence speed.

use crate::lora::LoRALayer;
use crate::Tensor;
use std::fmt;

/// Default LoRA+ `lr_b / lr_a` ratio from Hayou et al. (2024).
pub const DEFAULT_LORA_PLUS_RATIO: f32 = 16.0;

/// Validation error for [`LoRAPlusConfig`].
#[derive(Debug, Clone, PartialEq)]
pub enum LoRAPlusError {
    /// `base_lr` must be finite and strictly positive.
    InvalidBaseLr(f32),
    /// `lr_ratio` must be finite and strictly positive.
    InvalidLrRatio(f32),
    /// `base_lr * lr_ratio` overflowed to a non-finite `f32`.
    OverflowedLrB { base_lr: f32, lr_ratio: f32 },
    /// `base_lr * lr_ratio` underflowed to zero in `f32`.
    UnderflowedLrB { base_lr: f32, lr_ratio: f32 },
}

impl fmt::Display for LoRAPlusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBaseLr(v) => write!(f, "LoRA+ base_lr must be finite and > 0, got {v}"),
            Self::InvalidLrRatio(v) => write!(f, "LoRA+ lr_ratio must be finite and > 0, got {v}"),
            Self::OverflowedLrB { base_lr, lr_ratio } => {
                write!(f, "LoRA+ lr_b overflowed f32: {base_lr} * {lr_ratio}")
            }
            Self::UnderflowedLrB { base_lr, lr_ratio } => {
                write!(f, "LoRA+ lr_b underflowed f32 to 0: {base_lr} * {lr_ratio}")
            }
        }
    }
}

impl std::error::Error for LoRAPlusError {}

/// Parameter group classification for LoRA+ differential learning rates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoRAPlusParamGroup {
    /// Down-projection adapter `A` (`lr_a = base_lr`).
    AdapterA,
    /// Up-projection adapter `B` (`lr_b = base_lr * lr_ratio`).
    AdapterB,
    /// Non-LoRA parameter (`base_lr`).
    Other,
}

/// Configuration for LoRA+ differential learning rates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoRAPlusConfig {
    base_lr: f32,
    lr_ratio: f32,
}

impl Default for LoRAPlusConfig {
    fn default() -> Self {
        Self { base_lr: 1e-4, lr_ratio: DEFAULT_LORA_PLUS_RATIO }
    }
}

impl LoRAPlusConfig {
    /// Construct and validate a LoRA+ configuration (fail-closed on non-finite or `<= 0`).
    pub fn new(base_lr: f32, lr_ratio: f32) -> Result<Self, LoRAPlusError> {
        if !base_lr.is_finite() || base_lr <= 0.0 {
            return Err(LoRAPlusError::InvalidBaseLr(base_lr));
        }
        if !lr_ratio.is_finite() || lr_ratio <= 0.0 {
            return Err(LoRAPlusError::InvalidLrRatio(lr_ratio));
        }
        let lr_b = base_lr * lr_ratio;
        if !lr_b.is_finite() {
            return Err(LoRAPlusError::OverflowedLrB { base_lr, lr_ratio });
        }
        if lr_b <= 0.0 {
            return Err(LoRAPlusError::UnderflowedLrB { base_lr, lr_ratio });
        }
        Ok(Self { base_lr, lr_ratio })
    }

    /// Base learning rate (`lr_a`).
    #[must_use]
    pub fn base_lr(&self) -> f32 {
        self.base_lr
    }

    /// Differential ratio `lr_b / lr_a`.
    #[must_use]
    pub fn lr_ratio(&self) -> f32 {
        self.lr_ratio
    }

    /// Learning rate for adapter `A` matrices.
    #[must_use]
    pub fn lr_a(&self) -> f32 {
        self.base_lr
    }

    /// Learning rate for adapter `B` matrices (`base_lr * lr_ratio`).
    #[must_use]
    pub fn lr_b(&self) -> f32 {
        self.base_lr * self.lr_ratio
    }

    /// Return the effective learning rate for a named parameter.
    #[must_use]
    pub fn lr_for_param(&self, name: &str) -> f32 {
        match classify_param(name) {
            LoRAPlusParamGroup::AdapterB => self.lr_b(),
            LoRAPlusParamGroup::AdapterA | LoRAPlusParamGroup::Other => self.lr_a(),
        }
    }
}

/// Classify a dot- or slash-separated parameter name into `AdapterA`, `AdapterB`, or `Other`.
#[must_use]
pub fn classify_param(name: &str) -> LoRAPlusParamGroup {
    for seg in name.split(['.', '/']) {
        if seg.eq_ignore_ascii_case("lora_a") {
            return LoRAPlusParamGroup::AdapterA;
        }
        if seg.eq_ignore_ascii_case("lora_b") {
            return LoRAPlusParamGroup::AdapterB;
        }
    }
    LoRAPlusParamGroup::Other
}

/// Group `LoRALayer` adapter tensors into `(adapter_a_params, adapter_b_params)`.
#[must_use]
pub fn split_layer_params(layers: &[LoRALayer]) -> (Vec<&Tensor>, Vec<&Tensor>) {
    let mut group_a = Vec::with_capacity(layers.len());
    let mut group_b = Vec::with_capacity(layers.len());
    for layer in layers {
        group_a.push(layer.lora_a());
        group_b.push(layer.lora_b());
    }
    (group_a, group_b)
}

fn sgd_update(param: &mut Tensor, lr: f32) {
    if let Some(grad) = param.grad() {
        let data = param.data_mut();
        assert_eq!(data.len(), grad.len(), "LoRA+ gradient length mismatch");
        for (w, g) in data.iter_mut().zip(grad.iter()) {
            *w -= lr * g;
        }
    }
}

/// Apply one differential SGD step (`A` at `lr_a`, `B` at `lr_b`) to every layer with grads.
pub fn apply_differential_sgd(layers: &mut [LoRALayer], cfg: &LoRAPlusConfig) {
    let lr_a = cfg.lr_a();
    let lr_b = cfg.lr_b();
    for layer in layers {
        sgd_update(layer.lora_a_mut(), lr_a);
        sgd_update(layer.lora_b_mut(), lr_b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn default_config_uses_paper_ratio() {
        let cfg = LoRAPlusConfig::default();
        assert_eq!(cfg.lr_ratio(), 16.0);
        assert_eq!(cfg.lr_a(), 1e-4);
        assert!((cfg.lr_b() - 1.6e-3).abs() < 1e-9);
    }

    #[test]
    fn rejects_invalid_base_lr_and_ratio() {
        for bad in [0.0, -1e-4, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(LoRAPlusConfig::new(bad, 16.0), Err(LoRAPlusError::InvalidBaseLr(_))));
            assert!(matches!(
                LoRAPlusConfig::new(1e-4, bad),
                Err(LoRAPlusError::InvalidLrRatio(_))
            ));
        }
        assert!(matches!(
            LoRAPlusConfig::new(f32::MAX, 2.0),
            Err(LoRAPlusError::OverflowedLrB { .. })
        ));
        assert!(matches!(
            LoRAPlusConfig::new(1e-30, 1e-30),
            Err(LoRAPlusError::UnderflowedLrB { .. })
        ));
    }

    #[test]
    fn classifies_lora_a_b_and_other_without_false_matches() {
        assert_eq!(classify_param("layers.0.q_proj.lora_a.weight"), LoRAPlusParamGroup::AdapterA);
        assert_eq!(classify_param("layers.0.q_proj.lora_b.weight"), LoRAPlusParamGroup::AdapterB);
        assert_eq!(classify_param("blocks/0/LORA_B"), LoRAPlusParamGroup::AdapterB);
        assert_eq!(classify_param("layers.0.floral_a.weight"), LoRAPlusParamGroup::Other);
        assert_eq!(classify_param("layers.0.q_proj.weight"), LoRAPlusParamGroup::Other);

        let cfg = LoRAPlusConfig::new(1e-3, 8.0).expect("valid config");
        assert_eq!(cfg.lr_for_param("m.lora_a"), 1e-3);
        assert_eq!(cfg.lr_for_param("m.lora_b"), 8e-3);
        assert_eq!(cfg.lr_for_param("m.weight"), 1e-3);
    }

    #[test]
    fn split_and_differential_sgd_match_exact_lr_ratio() {
        let base = Tensor::from_vec(vec![0.0; 16], false);
        let mut layers = vec![LoRALayer::new(base, 4, 4, 2, 4.0)];
        let (a_refs, b_refs) = split_layer_params(&layers);
        assert_eq!(a_refs.len(), 1);
        assert_eq!(b_refs.len(), 1);

        let a_before = layers[0].lora_a().data().to_vec();
        let b_before = layers[0].lora_b().data().to_vec();
        layers[0].lora_a_mut().set_grad(Array1::from_elem(a_before.len(), 1.0));
        layers[0].lora_b_mut().set_grad(Array1::from_elem(b_before.len(), 1.0));

        let cfg = LoRAPlusConfig::new(1e-3, 16.0).expect("valid config");
        apply_differential_sgd(&mut layers, &cfg);

        let delta_a = (a_before[0] - layers[0].lora_a().data()[0]).abs();
        let delta_b = (b_before[0] - layers[0].lora_b().data()[0]).abs();
        assert!((delta_a - 1e-3).abs() < 1e-7);
        assert!((delta_b - 16e-3).abs() < 1e-7);
        assert!(((delta_b / delta_a) - 16.0).abs() < 1e-4);
    }
}
