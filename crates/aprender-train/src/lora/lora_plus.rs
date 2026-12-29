//! LoRA+ differential SGD and AdamW optimizer updates (Hayou et al., 2024, ICML 2024).

use super::lora_plus_config::{classify_lora_param, LoRaPlusConfig, LoRaPlusParamGroup as Group};
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct AdamWStateRaw {
    m: Vec<f32>,
    v: Vec<f32>,
    step: usize,
}
/// Per-tensor AdamW moment state used by [`LoRaPlusScheduler`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "AdamWStateRaw")]
pub struct LoRaPlusAdamWState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: usize,
}
impl TryFrom<AdamWStateRaw> for LoRaPlusAdamWState {
    type Error = Error;
    fn try_from(r: AdamWStateRaw) -> Result<Self> {
        let s = Self { m: r.m, v: r.v, step: r.step };
        s.validate()?;
        Ok(s)
    }
}
impl LoRaPlusAdamWState {
    pub fn zeros(len: usize) -> Self {
        Self { m: vec![0.0; len], v: vec![0.0; len], step: 0 }
    }
    /// Validate matching moment lengths, finiteness, and `v >= 0.0`.
    pub fn validate(&self) -> Result<()> {
        let (ml, vl) = (self.m.len(), self.v.len());
        if ml != vl {
            return Err(Error::ShapeMismatch { expected: vec![ml], got: vec![vl] });
        }
        if !self.m.iter().all(|x| x.is_finite())
            || !self.v.iter().all(|&x| x.is_finite() && x >= 0.0)
        {
            return Err(Error::InvalidParameter("AdamW moments must be finite with v >= 0".into()));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct SchedulerRaw {
    config: LoRaPlusConfig,
    beta1: f32,
    beta2: f32,
    eps: f32,
}
/// Differential learning-rate scheduler and optimizer update helper for LoRA+.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SchedulerRaw")]
pub struct LoRaPlusScheduler {
    config: LoRaPlusConfig,
    beta1: f32,
    beta2: f32,
    eps: f32,
}
impl TryFrom<SchedulerRaw> for LoRaPlusScheduler {
    type Error = Error;
    fn try_from(r: SchedulerRaw) -> Result<Self> {
        Self::new(r.config)?.with_adam_params(r.beta1, r.beta2, r.eps)
    }
}
impl LoRaPlusScheduler {
    /// Create a validated scheduler with AdamW defaults (`beta1=0.9`, `beta2=0.999`, `eps=1e-8`).
    pub fn new(config: LoRaPlusConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config, beta1: 0.9, beta2: 0.999, eps: 1e-8 })
    }
    /// Override AdamW momentum and stability parameters.
    pub fn with_adam_params(mut self, beta1: f32, beta2: f32, eps: f32) -> Result<Self> {
        (self.beta1, self.beta2, self.eps) = (beta1, beta2, eps);
        self.validate()?;
        Ok(self)
    }
    /// Update `base_lr` (e.g. from warmup/cosine schedule) after validating the new config.
    pub fn set_base_lr(&mut self, base_lr: f32) -> Result<()> {
        let next = LoRaPlusConfig { base_lr, ..self.config };
        next.validate()?;
        self.config = next;
        Ok(())
    }
    pub fn config(&self) -> &LoRaPlusConfig {
        &self.config
    }
    pub fn lr_for_group(&self, group: Group) -> f32 {
        self.config.effective_lr(group)
    }
    pub fn lr_for_param(&self, name: &str) -> f32 {
        self.config.effective_lr(classify_lora_param(name))
    }
    /// Apply a differential SGD step (with decoupled weight decay) to `A` and `B`.
    pub fn sgd_step(&self, a: &mut [f32], ga: &[f32], b: &mut [f32], gb: &[f32]) -> Result<()> {
        self.validate()?;
        validate_slice(a, ga, None, "lora_a")?;
        validate_slice(b, gb, None, "lora_b")?;
        self.apply_sgd(a, ga, self.lr_for_group(Group::MatrixA));
        self.apply_sgd(b, gb, self.lr_for_group(Group::MatrixB));
        Ok(())
    }
    /// Apply an SGD step to a named parameter using its classified group LR.
    pub fn sgd_step_named(&self, name: &str, p: &mut [f32], g: &[f32]) -> Result<()> {
        self.validate()?;
        validate_slice(p, g, None, name)?;
        self.apply_sgd(p, g, self.lr_for_param(name));
        Ok(())
    }
    /// Apply a differential AdamW step to `A` and `B` using separate moment states.
    pub fn adamw_step(
        &self,
        a: &mut [f32],
        ga: &[f32],
        sa: &mut LoRaPlusAdamWState,
        b: &mut [f32],
        gb: &[f32],
        sb: &mut LoRaPlusAdamWState,
    ) -> Result<()> {
        self.validate()?;
        validate_slice(a, ga, Some(sa), "lora_a")?;
        validate_slice(b, gb, Some(sb), "lora_b")?;
        self.apply_adamw(a, ga, sa, self.lr_for_group(Group::MatrixA));
        self.apply_adamw(b, gb, sb, self.lr_for_group(Group::MatrixB));
        Ok(())
    }
    /// Apply an AdamW step to a named parameter using its classified group LR.
    pub fn adamw_step_named(
        &self,
        name: &str,
        p: &mut [f32],
        g: &[f32],
        s: &mut LoRaPlusAdamWState,
    ) -> Result<()> {
        self.validate()?;
        validate_slice(p, g, Some(s), name)?;
        self.apply_adamw(p, g, s, self.lr_for_param(name));
        Ok(())
    }
    fn validate(&self) -> Result<()> {
        self.config.validate()?;
        let ok_b = |b: f32| b.is_finite() && (0.0..1.0).contains(&b);
        if !ok_b(self.beta1) || !ok_b(self.beta2) || !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(Error::ConfigError("Invalid AdamW beta/eps parameters".into()));
        }
        Ok(())
    }
    fn apply_sgd(&self, p: &mut [f32], g: &[f32], lr: f32) {
        let lr64 = f64::from(lr);
        let decay = 1.0 - lr64 * f64::from(self.config.weight_decay);
        for (w, &gi) in p.iter_mut().zip(g) {
            *w = (f64::from(*w) * decay - lr64 * f64::from(gi)) as f32;
        }
    }
    fn apply_adamw(&self, w: &mut [f32], g: &[f32], s: &mut LoRaPlusAdamWState, lr: f32) {
        s.step = s.step.saturating_add(1);
        let t = s.step.min(i32::MAX as usize) as i32;
        let (b1, b2, eps) = (f64::from(self.beta1), f64::from(self.beta2), f64::from(self.eps));
        let (bc1, bc2, lr64) = (1.0 - b1.powi(t), 1.0 - b2.powi(t), f64::from(lr));
        let decay = 1.0 - lr64 * f64::from(self.config.weight_decay);
        for (((wi, &gi), mi), vi) in w.iter_mut().zip(g).zip(&mut s.m).zip(&mut s.v) {
            let g64 = f64::from(gi);
            let m_n = b1 * f64::from(*mi) + (1.0 - b1) * g64;
            let prev_v = if b2 == 0.0 { 0.0 } else { b2 * f64::from(*vi) };
            let v_n = prev_v + (1.0 - b2) * g64 * g64;
            (*mi, *vi) = (m_n as f32, v_n as f32);
            *wi = (f64::from(*wi) * decay - lr64 * (m_n / bc1) / ((v_n / bc2).sqrt() + eps)) as f32;
        }
    }
}

fn validate_slice(p: &[f32], g: &[f32], st: Option<&LoRaPlusAdamWState>, lbl: &str) -> Result<()> {
    let n = p.len();
    if n != g.len() {
        return Err(Error::ShapeMismatch { expected: vec![n], got: vec![g.len()] });
    }
    if p.iter().any(|x| !x.is_finite()) || g.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidGradient(format!("LoRA+ {lbl} has non-finite values")));
    }
    if let Some(s) = st {
        s.validate()?;
        if s.m.len() != n {
            return Err(Error::ShapeMismatch { expected: vec![n], got: vec![s.m.len()] });
        }
        if g.iter().any(|&x| !(x * x).is_finite()) {
            return Err(Error::InvalidGradient(format!("LoRA+ {lbl} g^2 overflowed")));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "lora_plus_tests.rs"]
mod tests;
