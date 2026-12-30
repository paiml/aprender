//! Task-vector strategy materialization (TIES, DARE, DELLA) for evolutionary merging.
//!
//! Uses bounded positive per-model task-vector scales `exp(clamp(logit))` (1.0 at logit = 0)
//! rather than `k * softmax`, avoiding `k`-fold overshoot in disjoint TIES/DELLA merging
//! when weight concentrates on a subset of models.

use super::evolutionary::{sigmoid, EvoMergeConfig, EvoMergeStrategy};
use super::{
    dare_merge, della_merge, ties_merge, DareConfig, DellaConfig, MergeError, Model, TiesConfig,
};
use crate::autograd::Tensor;
use std::collections::HashMap;

const MIN_SCALE_LOGIT: f64 = -8.0;
const MAX_SCALE_LOGIT: f64 = 4.0;

/// Materialize a TIES, DARE, or DELLA merged model from continuous search parameters.
pub(crate) fn materialize_task_vector(
    models: &[Model],
    base: &Model,
    names: &[String],
    cfg: &EvoMergeConfig,
    params: &[f64],
) -> Result<Model, MergeError> {
    let (k, block) = (models.len(), models.len() + 1);
    if !cfg.per_layer {
        let scales = decode_scales(&params[0..k]);
        let scaled = scale_deltas(models, base, names, &scales)?;
        return run_tv_merge(cfg.strategy, &scaled, base, params[k], cfg.seed);
    }
    let mut merged = HashMap::with_capacity(names.len());
    for (idx, name) in names.iter().enumerate() {
        let start = idx * block;
        let scales = decode_scales(&params[start..start + k]);
        let single_names = std::slice::from_ref(name);
        let single_base = HashMap::from([(name.clone(), base[name].clone())]);
        let scaled = scale_deltas(models, &single_base, single_names, &scales)?;
        let layer_seed = cfg.seed.wrapping_add(idx as u64);
        let out = run_tv_merge(cfg.strategy, &scaled, &single_base, params[start + k], layer_seed)?;
        merged.insert(name.clone(), out[name].clone());
    }
    Ok(merged)
}

fn decode_scales(logits: &[f64]) -> Vec<f32> {
    logits.iter().map(|&v| v.clamp(MIN_SCALE_LOGIT, MAX_SCALE_LOGIT).exp() as f32).collect()
}

fn scale_deltas(
    models: &[Model],
    base: &Model,
    names: &[String],
    scales: &[f32],
) -> Result<Vec<Model>, MergeError> {
    let mut out = Vec::with_capacity(models.len());
    for (model, &scale) in models.iter().zip(scales.iter()) {
        let mut scaled = HashMap::with_capacity(names.len());
        for name in names {
            let delta = model[name].data() - base[name].data();
            let delta_non_finite = delta.iter().any(|v| !v.is_finite());
            let adj = base[name].data() + &(delta * scale);
            if delta_non_finite || adj.iter().any(|v| !v.is_finite()) {
                return Err(MergeError::InvalidConfig(format!(
                    "Non-finite scaled delta for parameter {name}"
                )));
            }
            scaled.insert(name.clone(), Tensor::new(adj, false));
        }
        out.push(scaled);
    }
    Ok(out)
}

fn run_tv_merge(
    strategy: EvoMergeStrategy,
    models: &[Model],
    base: &Model,
    hyper_logit: f64,
    seed: u64,
) -> Result<Model, MergeError> {
    match strategy {
        EvoMergeStrategy::Ties => {
            let density = (sigmoid(hyper_logit) as f32).clamp(0.05, 1.0);
            ties_merge(models, base, &TiesConfig::new(density)?)
        }
        EvoMergeStrategy::Dare => {
            let drop_prob = (sigmoid(hyper_logit) as f32).clamp(0.0, 0.95);
            let cfg = DareConfig::new(drop_prob)?.with_seed(seed);
            dare_merge(models, base, &cfg)
        }
        EvoMergeStrategy::Della => {
            let drop_rate = (sigmoid(hyper_logit) as f32).clamp(0.0, 0.90);
            let max_eps = (2.0 * drop_rate).min(2.0 * (0.95 - drop_rate)).max(0.0);
            let epsilon = 0.2f32.min(max_eps);
            della_merge(models, base, &DellaConfig::new(drop_rate, epsilon, seed)?)
        }
        EvoMergeStrategy::Linear | EvoMergeStrategy::Slerp => {
            Err(MergeError::InvalidConfig("Non-task-vector strategy dispatched".into()))
        }
    }
}
