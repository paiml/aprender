//! Evolutionary Model Merging (Akiba et al., arXiv:2403.13187).

use super::cma_es::{Candidate, CmaState, MAX_SIGMA};
use super::common::{validate_models_exact, SplitMix64};
use super::evolutionary_tv::materialize_task_vector;
use super::{slerp_merge, MergeError, Model, SlerpConfig};
use crate::autograd::Tensor;
use ndarray::Array1;
use std::collections::HashMap;

/// Underlying merge algorithm parameterized by the evolutionary search vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvoMergeStrategy {
    Linear,
    Ties,
    Dare,
    Slerp,
    Della,
}

/// Configuration for evolutionary model merging.
#[derive(Clone, Debug)]
pub struct EvoMergeConfig {
    pub strategy: EvoMergeStrategy,
    pub population_size: usize,
    pub generations: usize,
    /// Initial global step size `sigma` in `(0.0, 1e4]`.
    pub initial_sigma: f64,
    pub per_layer: bool,
    pub seed: u64,
}

impl Default for EvoMergeConfig {
    fn default() -> Self {
        Self {
            strategy: EvoMergeStrategy::Linear,
            population_size: 12,
            generations: 20,
            initial_sigma: 0.5,
            per_layer: false,
            seed: 42,
        }
    }
}

impl EvoMergeConfig {
    /// Create a validated evolutionary merge configuration.
    pub fn new(
        strategy: EvoMergeStrategy,
        pop: usize,
        gens: usize,
        seed: u64,
    ) -> Result<Self, MergeError> {
        let cfg =
            Self { strategy, population_size: pop, generations: gens, seed, ..Self::default() };
        cfg.validate()?;
        Ok(cfg)
    }
    /// Set the initial CMA-ES step size `sigma` in `(0.0, 1e4]`.
    pub fn with_initial_sigma(mut self, initial_sigma: f64) -> Result<Self, MergeError> {
        self.initial_sigma = initial_sigma;
        self.validate()?;
        Ok(self)
    }
    /// Enable or disable per-layer parameterization.
    pub fn with_per_layer(mut self, per_layer: bool) -> Self {
        self.per_layer = per_layer;
        self
    }
    /// Validate all configuration hyperparameters.
    pub fn validate(&self) -> Result<(), MergeError> {
        let s = self.initial_sigma;
        if self.population_size == 0 || self.generations == 0 {
            return Err(MergeError::InvalidConfig("pop/generations must be >= 1".into()));
        }
        if !s.is_finite() || s <= 0.0 || s > MAX_SIGMA {
            return Err(MergeError::InvalidConfig(format!("invalid initial_sigma: {s}")));
        }
        Ok(())
    }
}

/// Output of an evolutionary model merge run.
#[derive(Clone, Debug)]
pub struct EvoMergeResult {
    pub best_model: Model,
    pub best_score: f64,
    pub best_params: Vec<f64>,
    pub history: Vec<f64>,
}

/// Evolutionary model merging using deterministic separable CMA-ES.
pub fn evolutionary_merge<F>(
    models: &[Model],
    base: Option<&Model>,
    config: &EvoMergeConfig,
    objective: F,
) -> Result<EvoMergeResult, MergeError>
where
    F: Fn(&Model) -> Result<f64, MergeError>,
{
    config.validate()?;
    let names = validate_models_exact(models, base)?;
    validate_strategy(config.strategy, models.len(), base)?;
    let dim = search_dim(config.strategy, models.len(), names.len(), config.per_layer);
    let mut cma = CmaState::new(dim, config.population_size, config.initial_sigma);
    let mut rng = SplitMix64::new(config.seed);

    let mut best_model = materialize(models, base, &names, config, &cma.mean)?;
    let mut best_score = eval_finite(&objective, &best_model)?;
    let mut best_params = cma.mean.clone();
    let mut history = Vec::with_capacity(config.generations);

    for gen in 0..config.generations {
        let mut cands = Vec::with_capacity(config.population_size);
        for _ in 0..config.population_size {
            let params = cma.sample(&mut rng)?;
            let model = materialize(models, base, &names, config, &params)?;
            let score = eval_finite(&objective, &model)?;
            if score > best_score {
                (best_score, best_params, best_model) = (score, params.clone(), model);
            }
            cands.push(Candidate { params, score });
        }
        cands.sort_by(|a, b| b.score.total_cmp(&a.score));
        history.push(best_score);
        cma.update(&cands, gen);
    }
    Ok(EvoMergeResult { best_model, best_score, best_params, history })
}

fn eval_finite<F: Fn(&Model) -> Result<f64, MergeError>>(
    obj: &F,
    m: &Model,
) -> Result<f64, MergeError> {
    let score = obj(m)?;
    score
        .is_finite()
        .then_some(score)
        .ok_or_else(|| MergeError::InvalidConfig(format!("Non-finite objective score: {score}")))
}

fn validate_strategy(
    s: EvoMergeStrategy,
    k: usize,
    base: Option<&Model>,
) -> Result<(), MergeError> {
    match s {
        EvoMergeStrategy::Linear if k < 2 => Err(MergeError::InsufficientModels { min: 2, got: k }),
        EvoMergeStrategy::Slerp if k != 2 => {
            Err(MergeError::InvalidConfig("SLERP evolutionary merge requires 2 models".into()))
        }
        EvoMergeStrategy::Ties if base.is_none() => {
            Err(MergeError::InvalidConfig("TIES evolutionary merge requires a base model".into()))
        }
        EvoMergeStrategy::Ties if k < 2 => Err(MergeError::InsufficientModels { min: 2, got: k }),
        EvoMergeStrategy::Dare | EvoMergeStrategy::Della if base.is_none() => Err(
            MergeError::InvalidConfig(format!("{s:?} evolutionary merge requires a base model")),
        ),
        _ => Ok(()),
    }
}

fn search_dim(s: EvoMergeStrategy, k: usize, layers: usize, per_layer: bool) -> usize {
    let block = match s {
        EvoMergeStrategy::Linear => k,
        EvoMergeStrategy::Slerp => 1,
        EvoMergeStrategy::Ties | EvoMergeStrategy::Dare | EvoMergeStrategy::Della => k + 1,
    };
    if per_layer {
        block * layers
    } else {
        block
    }
}

pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        x.exp() / (1.0 + x.exp())
    }
}

fn softmax(logits: &[f64]) -> Result<Vec<f64>, MergeError> {
    let max_val = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(MergeError::InvalidConfig("Non-finite softmax weights".into()));
    }
    Ok(exps.into_iter().map(|e| e / sum).collect())
}

fn materialize(
    models: &[Model],
    base: Option<&Model>,
    names: &[String],
    cfg: &EvoMergeConfig,
    params: &[f64],
) -> Result<Model, MergeError> {
    match cfg.strategy {
        EvoMergeStrategy::Linear => materialize_linear(models, names, cfg.per_layer, params),
        EvoMergeStrategy::Slerp => materialize_slerp(models, names, cfg.per_layer, params),
        EvoMergeStrategy::Ties | EvoMergeStrategy::Dare | EvoMergeStrategy::Della => {
            let b =
                base.ok_or_else(|| MergeError::InvalidConfig("Strategy requires base".into()))?;
            materialize_task_vector(models, b, names, cfg, params)
        }
    }
}

fn materialize_linear(
    models: &[Model],
    names: &[String],
    per_layer: bool,
    params: &[f64],
) -> Result<Model, MergeError> {
    let k = models.len();
    let global = if per_layer { None } else { Some(softmax(&params[0..k])?) };
    let mut merged = HashMap::with_capacity(names.len());
    for (idx, name) in names.iter().enumerate() {
        let w = match &global {
            Some(gw) => gw.clone(),
            None => softmax(&params[idx * k..(idx + 1) * k])?,
        };
        let mut acc = vec![0.0f64; models[0][name].len()];
        for (m, &wm) in models.iter().zip(w.iter()) {
            for (slot, &val) in acc.iter_mut().zip(m[name].data().iter()) {
                *slot += wm * f64::from(val);
            }
        }
        let out = Array1::from_iter(acc.into_iter().map(|v| v as f32));
        merged.insert(name.clone(), Tensor::new(out, false));
    }
    Ok(merged)
}

fn materialize_slerp(
    models: &[Model],
    names: &[String],
    per_layer: bool,
    params: &[f64],
) -> Result<Model, MergeError> {
    if !per_layer {
        let cfg = SlerpConfig::new((sigmoid(params[0]) as f32).clamp(0.0, 1.0))?;
        return slerp_merge(&models[0], &models[1], &cfg);
    }
    let mut merged = HashMap::with_capacity(names.len());
    for (idx, name) in names.iter().enumerate() {
        let cfg = SlerpConfig::new((sigmoid(params[idx]) as f32).clamp(0.0, 1.0))?;
        let m1 = HashMap::from([(name.clone(), models[0][name].clone())]);
        let m2 = HashMap::from([(name.clone(), models[1][name].clone())]);
        merged.insert(name.clone(), slerp_merge(&m1, &m2, &cfg)?[name].clone());
    }
    Ok(merged)
}

#[cfg(test)]
#[path = "evolutionary_tests.rs"]
mod tests;
