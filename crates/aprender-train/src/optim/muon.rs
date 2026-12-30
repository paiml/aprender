//! Muon optimizer (MomentUm Orthogonalized by Newton-schulz) with 1D AdamW fallback.

use super::hybrid_util::{self as hu, AdamW1dConfig, AdamW1dState, HybridError};
use super::newton_schulz::{self as ns, MuonError};
use super::Optimizer;
use crate::Tensor;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Configuration for the [`Muon`] optimizer.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MuonConfig {
    pub lr: f32,
    pub beta: f32,
    pub nesterov: bool,
    pub ns_steps: usize,
    pub ns_eps: f32,
    pub weight_decay: f32,
    pub use_rms_scaling: bool,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self::new(0.02)
    }
}
impl MuonConfig {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            beta: 0.95,
            nesterov: true,
            ns_steps: ns::MUON_NS_DEFAULT_STEPS,
            ns_eps: ns::MUON_NS_DEFAULT_EPS,
            weight_decay: 0.01,
            use_rms_scaling: true,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }

    pub fn validate(&self) -> Result<(), MuonError> {
        [("lr", self.lr), ("ns_eps", self.ns_eps), ("eps", self.eps)]
            .into_iter()
            .try_for_each(|(n, v)| hu::check_positive(n, v))?;
        [("beta", self.beta), ("beta1", self.beta1), ("beta2", self.beta2)]
            .into_iter()
            .try_for_each(|(n, v)| hu::check_unit_interval(n, v))?;
        if self.ns_steps == 0 {
            return Err(MuonError::InvalidStepCount { ns_steps: 0 });
        }
        hu::check_non_negative("weight_decay", self.weight_decay)?;
        hu::check_decay_factor(self.lr, self.weight_decay)?;
        Ok(())
    }
}

/// Muon optimizer with hybrid 2D Newton-Schulz and 1D decoupled AdamW updates.
#[derive(Debug, Clone, Default)]
pub struct Muon {
    config: MuonConfig,
    param_shapes: HashMap<usize, (usize, usize)>,
    momentum_buffers: HashMap<usize, Vec<f32>>,
    adam_state: AdamW1dState,
    step_count: u64,
    last_error: Option<MuonError>,
}

impl Muon {
    pub fn new(config: MuonConfig) -> Result<Self, MuonError> {
        config.validate()?;
        Ok(Self { config, ..Self::default() })
    }
    pub fn config(&self) -> &MuonConfig {
        &self.config
    }
    pub fn step_count(&self) -> u64 {
        self.step_count
    }
    pub fn last_error(&self) -> Option<&MuonError> {
        self.last_error.as_ref()
    }
    pub fn matrix_shape(&self, idx: usize) -> Option<(usize, usize)> {
        self.param_shapes.get(&idx).copied()
    }
    /// Register `(r, c)` for `i`, clearing stale buffers if shape changes.
    pub fn register_matrix_shape(&mut self, i: usize, r: usize, c: usize) -> Result<(), MuonError> {
        hu::checked_matrix_len(r, c, 0, "register_matrix_shape overflow")?;
        if self.param_shapes.insert(i, (r, c)) != Some((r, c)) {
            self.momentum_buffers.remove(&i);
            self.adam_state.remove(i);
        }
        Ok(())
    }
    pub fn step_matrix_2d(
        &mut self,
        i: usize,
        w: &mut [f32],
        g: &[f32],
        r: usize,
        c: usize,
    ) -> Result<(), MuonError> {
        self.config.validate()?;
        let prev = self.momentum_buffers.get(&i).map(Vec::as_slice);
        let (nw, nb) = prepare_2d(&self.config, prev, (w, g), (r, c))?;
        w.copy_from_slice(&nw);
        self.momentum_buffers.insert(i, nb);
        Ok(())
    }
    pub fn try_step(&mut self, params: &mut [Tensor]) -> Result<(), MuonError> {
        self.try_step_refs(&mut params.iter_mut().collect::<Vec<_>>())
    }
    pub fn try_step_refs(&mut self, params: &mut [&mut Tensor]) -> Result<(), MuonError> {
        let cfg = self.config;
        let MuonConfig { lr, beta1, beta2, eps, weight_decay, .. } = cfg;
        let acfg = AdamW1dConfig { lr, beta1, beta2, eps, weight_decay };
        let res = cfg.validate().and_then(|()| {
            hu::run_hybrid_batch(
                params,
                &self.param_shapes,
                &mut self.adam_state,
                &mut self.momentum_buffers,
                acfg,
                |b, i, w, g, r, c| prepare_2d(&cfg, b.get(&i).map(Vec::as_slice), (w, g), (r, c)),
                |b, i, buf| drop(b.insert(i, buf)),
            )
        });
        self.last_error = res.as_ref().err().cloned();
        self.step_count += u64::from(res.is_ok());
        res
    }
}

fn prepare_2d(
    cfg: &MuonConfig,
    prev: Option<&[f32]>,
    (w, g): (&[f32], &[f32]),
    (r, c): (usize, usize),
) -> Result<(Vec<f32>, Vec<f32>), MuonError> {
    let exp = hu::checked_matrix_len(r, c, w.len(), "step_matrix_2d dimensions overflow")?;
    if w.len() != exp || g.len() != exp {
        return Err(HybridError::ShapeMismatch(exp, w.len().min(g.len()), "step_matrix_2d").into());
    }
    hu::validate_finite_input(w, "weights")?;
    hu::validate_finite_input(g, "grad")?;
    if let Some(p) = prev.filter(|b| b.len() != exp) {
        return Err(HybridError::ShapeMismatch(exp, p.len(), "muon momentum buffer").into());
    }
    let beta = f64::from(cfg.beta);
    let (mut nb, mut ns_in) = (vec![0.0; exp], vec![0.0; exp]);
    for k in 0..exp {
        let b = prev.map_or(0.0, |p| beta * f64::from(p[k])) + f64::from(g[k]);
        nb[k] = b as f32;
        ns_in[k] = if cfg.nesterov { (f64::from(g[k]) + beta * b) as f32 } else { b as f32 };
    }
    hu::validate_finite_output(&nb, "muon momentum buffer")?;
    hu::validate_finite_output(&ns_in, "muon nesterov momentum")?;
    let ortho = ns::newton_schulz(&ns_in, r, c, cfg.ns_steps, cfg.ns_eps)?;
    let (ss, decay) = (
        f64::from(cfg.lr) * if cfg.use_rms_scaling { f64::from(ns::rms_scale(r, c)?) } else { 1.0 },
        f64::from(hu::check_decay_factor(cfg.lr, cfg.weight_decay)?),
    );
    let nw: Vec<f32> =
        (0..exp).map(|k| (f64::from(w[k]) * decay - ss * f64::from(ortho[k])) as f32).collect();
    hu::validate_finite_output(&nw, "muon updated weights")?;
    Ok((nw, nb))
}

impl Optimizer for Muon {
    fn step(&mut self, params: &mut [Tensor]) {
        let _ = self.try_step(params);
    }
    fn step_refs(&mut self, params: &mut [&mut Tensor]) {
        let _ = self.try_step_refs(params);
    }
    fn lr(&self) -> f32 {
        self.config.lr
    }
    fn set_lr(&mut self, lr: f32) {
        let r = hu::check_positive("lr", lr)
            .and_then(|()| hu::check_decay_factor(lr, self.config.weight_decay));
        self.last_error = r.as_ref().err().cloned().map(Into::into);
        if r.is_ok() {
            self.config.lr = lr;
        }
    }
}

#[cfg(test)]
#[path = "muon_tests.rs"]
mod tests;
