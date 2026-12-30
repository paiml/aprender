//! Shared validation, atomic batch runner, and 1D AdamW fallback for hybrid 2D optimizers.

use crate::Tensor;
use std::collections::HashMap;

/// Shared validation and numerical error kind mapped into optimizer-specific errors.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum HybridError {
    InvalidHyperparameter(&'static str, f32, &'static str),
    ZeroDimension(usize, usize),
    ShapeMismatch(usize, usize, &'static str),
    NonFiniteInput(&'static str, usize, f32),
    NonFiniteOutput(&'static str, usize, f32),
}

pub(crate) fn check_positive(n: &'static str, v: f32) -> Result<(), HybridError> {
    (v.is_finite() && v > 0.0).then_some(()).ok_or(HybridError::InvalidHyperparameter(
        n,
        v,
        "must be finite and > 0.0",
    ))
}
pub(crate) fn check_unit_interval(n: &'static str, v: f32) -> Result<(), HybridError> {
    (v.is_finite() && (0.0..1.0).contains(&v))
        .then_some(())
        .ok_or(HybridError::InvalidHyperparameter(n, v, "must be finite and in [0.0, 1.0)"))
}
pub(crate) fn check_non_negative(n: &'static str, v: f32) -> Result<(), HybridError> {
    (v.is_finite() && v >= 0.0).then_some(()).ok_or(HybridError::InvalidHyperparameter(
        n,
        v,
        "must be finite and >= 0.0",
    ))
}
pub(crate) fn check_decay_factor(lr: f32, wd: f32) -> Result<f32, HybridError> {
    let prod = f64::from(lr) * f64::from(wd);
    (prod.is_finite() && prod < 1.0).then_some((1.0 - prod) as f32).ok_or(
        HybridError::InvalidHyperparameter("weight_decay", wd, "lr * weight_decay must be < 1.0"),
    )
}
pub(crate) fn checked_matrix_len(
    r: usize,
    c: usize,
    actual: usize,
    ctx: &'static str,
) -> Result<usize, HybridError> {
    if r == 0 || c == 0 {
        return Err(HybridError::ZeroDimension(r, c));
    }
    r.checked_mul(c).ok_or(HybridError::ShapeMismatch(usize::MAX, actual, ctx))
}
pub(crate) fn validate_finite_input(s: &[f32], ctx: &'static str) -> Result<(), HybridError> {
    if let Some((i, &v)) = s.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(HybridError::NonFiniteInput(ctx, i, v));
    }
    Ok(())
}
pub(crate) fn validate_finite_output(s: &[f32], ctx: &'static str) -> Result<(), HybridError> {
    if let Some((i, &v)) = s.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(HybridError::NonFiniteOutput(ctx, i, v));
    }
    Ok(())
}

/// Hyperparameters for the 1D decoupled AdamW fallback.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AdamW1dConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

/// Staged, validated 1D AdamW update ready for atomic commit.
#[derive(Debug, Clone)]
pub(crate) struct StagedAdamWUpdate {
    pub next_w: Vec<f32>,
    next_m: Vec<f32>,
    next_v: Vec<f32>,
    next_step: u64,
}

/// `HashMap`-backed per-parameter state for the 1D decoupled AdamW fallback.
#[derive(Debug, Clone, Default)]
pub(crate) struct AdamW1dState {
    params: HashMap<usize, (Vec<f32>, Vec<f32>, u64)>,
}

impl AdamW1dState {
    pub(crate) fn remove(&mut self, param_idx: usize) {
        self.params.remove(&param_idx);
    }

    /// Compute and validate a bias-corrected 1D AdamW step without mutating state.
    pub(crate) fn prepare_step(
        &self,
        param_idx: usize,
        weights: &[f32],
        grad: &[f32],
        cfg: AdamW1dConfig,
    ) -> Result<StagedAdamWUpdate, HybridError> {
        let n = weights.len();
        if n == 0 {
            return Err(HybridError::ZeroDimension(0, 0));
        }
        if grad.len() != n {
            return Err(HybridError::ShapeMismatch(n, grad.len(), "adamw fallback grad"));
        }
        validate_finite_input(weights, "adamw fallback weights")?;
        validate_finite_input(grad, "adamw fallback grad")?;
        let decay = f64::from(check_decay_factor(cfg.lr, cfg.weight_decay)?);
        let existing = self.params.get(&param_idx);
        if let Some((m, v, _)) = existing.filter(|(m, v, _)| m.len() != n || v.len() != n) {
            return Err(HybridError::ShapeMismatch(n, m.len().min(v.len()), "adamw moment buffer"));
        }
        let next_step = existing.map_or(0, |s| s.2).saturating_add(1);
        let t = i32::try_from(next_step).unwrap_or(i32::MAX);
        let (b1, b2) = (f64::from(cfg.beta1), f64::from(cfg.beta2));
        let (bc1, bc2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        let (lr, eps) = (f64::from(cfg.lr), f64::from(cfg.eps));
        let (mut next_m, mut next_v, mut next_w) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for k in 0..n {
            let g = f64::from(grad[k]);
            let m_k = b1 * existing.map_or(0.0, |s| f64::from(s.0[k])) + (1.0 - b1) * g;
            let v_k = b2 * existing.map_or(0.0, |s| f64::from(s.1[k])) + (1.0 - b2) * g * g;
            next_m[k] = m_k as f32;
            next_v[k] = v_k as f32;
            next_w[k] = (f64::from(weights[k]) * decay
                - lr * (m_k / bc1) / ((v_k / bc2).sqrt() + eps)) as f32;
        }
        validate_finite_output(&next_m, "adamw fallback first moment")?;
        validate_finite_output(&next_v, "adamw fallback second moment")?;
        validate_finite_output(&next_w, "adamw fallback updated weights")?;
        Ok(StagedAdamWUpdate { next_w, next_m, next_v, next_step })
    }

    pub(crate) fn commit_step(&mut self, param_idx: usize, u: StagedAdamWUpdate) {
        self.params.insert(param_idx, (u.next_m, u.next_v, u.next_step));
    }
}

fn check_registered_1d(shape: Option<(usize, usize)>, len: usize) -> Result<(), HybridError> {
    let Some((r, c)) = shape else { return Ok(()) };
    let exp = checked_matrix_len(r, c, len, "registered shape overflow")?;
    (exp == len).then_some(()).ok_or(HybridError::ShapeMismatch(exp, len, "reg shape"))
}

/// Atomically stage, validate, and commit a hybrid 2D/1D parameter batch.
pub(crate) fn run_hybrid_batch<S, T, E>(
    params: &mut [&mut Tensor],
    shapes: &HashMap<usize, (usize, usize)>,
    adam: &mut AdamW1dState,
    state_2d: &mut S,
    cfg: AdamW1dConfig,
    mut stage_2d: impl FnMut(&S, usize, &[f32], &[f32], usize, usize) -> Result<(Vec<f32>, T), E>,
    mut commit_2d: impl FnMut(&mut S, usize, T),
) -> Result<(), E>
where
    E: From<HybridError>,
{
    let mut staged = Vec::with_capacity(params.len());
    for (i, param) in params.iter().enumerate() {
        let Some(grad) = param.grad() else { continue };
        let (w, g) = (param.data().to_vec(), grad.to_vec());
        if w.len() != g.len() {
            return Err(HybridError::ShapeMismatch(w.len(), g.len(), "param/grad").into());
        }
        if w.is_empty() {
            return Err(HybridError::ZeroDimension(0, 0).into());
        }
        validate_finite_input(&w, "weights")?;
        validate_finite_input(&g, "grad")?;
        if let Some((r, c)) = shapes.get(&i).copied().filter(|&(r, c)| r > 1 && c > 1) {
            let (nw, st) = stage_2d(&*state_2d, i, &w, &g, r, c)?;
            staged.push((i, nw, Ok(st)));
        } else {
            check_registered_1d(shapes.get(&i).copied(), w.len())?;
            let mut u = adam.prepare_step(i, &w, &g, cfg)?;
            staged.push((i, std::mem::take(&mut u.next_w), Err(u)));
        }
    }
    for (i, nw, state) in staged {
        params[i].data_mut().iter_mut().zip(&nw).for_each(|(d, &s)| *d = s);
        match state {
            Ok(st) => commit_2d(state_2d, i, st),
            Err(u) => adam.commit_step(i, u),
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "hybrid_util_tests.rs"]
mod tests;
