//! Dion low-rank orthonormalized momentum optimizer (arXiv:2504.05295) with 1D AdamW fallback.

use super::dion_basis::{init_orthonormal_basis, DionError};
use super::dion_factor::{low_rank_orthonormalize_seeded, DionConfig};
use super::hybrid_util::{self as hu, AdamW1dConfig, AdamW1dState, HybridError};
use super::Optimizer;
use crate::Tensor;
use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
struct DionState2d {
    momentum: HashMap<usize, Vec<f32>>,
    q: HashMap<usize, Vec<f32>>,
    nonce: u64,
}
impl DionState2d {
    fn commit(&mut self, i: usize, (nm, nq): (Vec<f32>, Option<Vec<f32>>)) {
        self.momentum.insert(i, nm);
        if let Some(q) = nq {
            self.q.insert(i, q);
        }
        self.nonce = self.nonce.wrapping_add(1);
    }
}

/// Dion low-rank orthonormalized momentum optimizer with 1D decoupled AdamW fallback.
#[derive(Debug, Clone, Default)]
pub struct Dion {
    config: DionConfig,
    param_shapes: HashMap<usize, (usize, usize)>,
    state_2d: DionState2d,
    adam_state: AdamW1dState,
    step_count: u64,
    last_error: Option<DionError>,
}

impl Dion {
    pub fn new(config: DionConfig) -> Result<Self, DionError> {
        config.validate()?;
        Ok(Self { config, ..Self::default() })
    }
    pub fn config(&self) -> &DionConfig {
        &self.config
    }
    pub fn step_count(&self) -> u64 {
        self.step_count
    }
    pub fn last_error(&self) -> Option<&DionError> {
        self.last_error.as_ref()
    }
    pub fn matrix_shape(&self, idx: usize) -> Option<(usize, usize)> {
        self.param_shapes.get(&idx).copied()
    }
    /// Register `(r, c)` for `i`, clearing stale buffers if shape changes.
    pub fn register_matrix_shape(&mut self, i: usize, r: usize, c: usize) -> Result<(), DionError> {
        hu::checked_matrix_len(r, c, 0, "register_matrix_shape overflow")?;
        if r > 1 && c > 1 && self.config.rank > r.min(c) {
            return Err(DionError::RankExceedsDimension {
                rank: self.config.rank,
                rows: r,
                cols: c,
            });
        }
        if self.param_shapes.insert(i, (r, c)) != Some((r, c)) {
            self.state_2d.momentum.remove(&i);
            self.state_2d.q.remove(&i);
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
    ) -> Result<(), DionError> {
        self.config.validate()?;
        let (nw, st) = prepare_dion_2d(&self.config, &self.state_2d, i, (w, g), (r, c))?;
        w.copy_from_slice(&nw);
        self.state_2d.commit(i, st);
        Ok(())
    }
    pub fn try_step(&mut self, params: &mut [Tensor]) -> Result<(), DionError> {
        self.try_step_refs(&mut params.iter_mut().collect::<Vec<_>>())
    }
    pub fn try_step_refs(&mut self, params: &mut [&mut Tensor]) -> Result<(), DionError> {
        let cfg = self.config;
        let DionConfig { lr, beta1, beta2, adam_eps: eps, weight_decay, .. } = cfg;
        let acfg = AdamW1dConfig { lr, beta1, beta2, eps, weight_decay };
        let res = cfg.validate().and_then(|()| {
            hu::run_hybrid_batch(
                params,
                &self.param_shapes,
                &mut self.adam_state,
                &mut self.state_2d,
                acfg,
                |s, i, w, g, r, c| prepare_dion_2d(&cfg, s, i, (w, g), (r, c)),
                DionState2d::commit,
            )
        });
        self.last_error = res.as_ref().err().cloned();
        self.step_count += u64::from(res.is_ok());
        res
    }
}

fn prepare_dion_2d(
    cfg: &DionConfig,
    st: &DionState2d,
    idx: usize,
    (w, g): (&[f32], &[f32]),
    (r, c): (usize, usize),
) -> Result<(Vec<f32>, (Vec<f32>, Option<Vec<f32>>)), DionError> {
    let exp = hu::checked_matrix_len(r, c, w.len(), "step_matrix_2d dimensions overflow")?;
    if cfg.rank > r.min(c) {
        return Err(DionError::RankExceedsDimension { rank: cfg.rank, rows: r, cols: c });
    }
    if w.len() != exp || g.len() != exp {
        return Err(HybridError::ShapeMismatch(exp, w.len().min(g.len()), "step_matrix_2d").into());
    }
    hu::validate_finite_input(w, "weights")?;
    hu::validate_finite_input(g, "grad")?;
    if let Some(p) = st.momentum.get(&idx).filter(|b| b.len() != exp) {
        return Err(HybridError::ShapeMismatch(exp, p.len(), "dion momentum buffer").into());
    }
    if let Some(q) = st.q.get(&idx).filter(|b| b.len() != c * cfg.rank) {
        return Err(HybridError::ShapeMismatch(c * cfg.rank, q.len(), "dion Q buffer").into());
    }
    let b: Vec<f32> = st.momentum.get(&idx).map_or_else(
        || g.to_vec(),
        |m| (0..exp).map(|k| (f64::from(m[k]) + f64::from(g[k])) as f32).collect(),
    );
    hu::validate_finite_output(&b, "dion buffer B")?;
    let decay = f64::from(hu::check_decay_factor(cfg.lr, cfg.weight_decay)?);
    if b.iter().all(|&v| v == 0.0) {
        let nw: Vec<f32> = w.iter().map(|&v| (f64::from(v) * decay) as f32).collect();
        hu::validate_finite_output(&nw, "dion updated weights")?;
        return Ok((nw, (vec![0.0; exp], None)));
    }
    let salt = (idx as u64).wrapping_add(st.nonce.wrapping_mul(0x517C_C1B7_2722_0A95));
    let q0 =
        st.q.get(&idx)
            .cloned()
            .map_or_else(|| init_orthonormal_basis(c, cfg.rank, cfg.seed, salt, cfg.eps), Ok)?;
    let factor = |q: &[f32], s| {
        low_rank_orthonormalize_seeded(
            &b,
            (r, c),
            q,
            cfg.rank,
            cfg.power_iters,
            cfg.eps,
            (cfg.seed, s),
        )
    };
    let mut fact = factor(&q0, salt)?;
    if fact.effective_rank == 0 {
        let fresh = init_orthonormal_basis(c, cfg.rank, cfg.seed, salt.wrapping_add(1), cfg.eps)?;
        fact = factor(&fresh, salt.wrapping_add(2))?;
    }
    let (pr_t, upd) = (fact.reconstruct(), fact.orthonormal_update());
    let one_m = 1.0 - f64::from(cfg.momentum);
    let nm: Vec<f32> =
        (0..exp).map(|k| (f64::from(b[k]) - one_m * f64::from(pr_t[k])) as f32).collect();
    hu::validate_finite_output(&nm, "dion error-feedback momentum")?;
    let ss =
        f64::from(cfg.lr) * if cfg.use_dim_scaling { (r as f64 / c as f64).sqrt() } else { 1.0 };
    let nw: Vec<f32> =
        (0..exp).map(|k| (f64::from(w[k]) * decay - ss * f64::from(upd[k])) as f32).collect();
    hu::validate_finite_output(&nw, "dion updated weights")?;
    Ok((nw, (nm, (fact.effective_rank > 0).then_some(fact.q))))
}

impl Optimizer for Dion {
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
#[path = "dion_tests.rs"]
mod tests;
