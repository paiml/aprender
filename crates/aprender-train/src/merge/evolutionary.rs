//! Evolutionary Model Merging via Separable CMA-ES
//!
//! Reference: Akiba et al., "Evolutionary Optimization of Model Merging Recipes"
//! (Nature Machine Intelligence, arXiv:2403.13187) and Ros & Hansen (2008),
//! "A Simple Modification in CMA-ES Achieving Linear Time and Space Complexity".
//!
//! Searches continuous per-model or per-layer merge parameters using a deterministic,
//! seeded separable CMA-ES `(mu, lambda)` evolution strategy with cumulative step-size
//! adaptation (CSA) over a user-supplied objective closure `F: Fn(&Model) -> Result<f64, MergeError>`
//! (higher score is better).

use super::{
    dare_merge, della_merge, slerp_merge, ties_merge, DareConfig, DellaConfig, MergeError, Model,
    SlerpConfig, TiesConfig,
};
use crate::autograd::Tensor;
use ndarray::Array1;
use std::collections::HashMap;
use std::f64::consts::TAU;

/// Minimum diagonal variance clamp in separable CMA-ES for numerical stability.
const MIN_DIAG_VAR: f64 = 1e-12;

/// Maximum diagonal variance clamp in separable CMA-ES for numerical stability.
const MAX_DIAG_VAR: f64 = 1e12;

/// Minimum global step size `sigma`.
const MIN_SIGMA: f64 = 1e-8;

/// Maximum global step size `sigma`.
const MAX_SIGMA: f64 = 1e4;

/// Underlying merge algorithm parameterized by the evolutionary search vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvoMergeStrategy {
    /// Convex weighted linear combination of models.
    Linear,
    /// TIES (Trim, Elect Sign, Merge) with searched model weights and density.
    Ties,
    /// DARE (Drop And REscale) with searched model weights and drop probability.
    Dare,
    /// SLERP (Spherical Linear intERPolation) for 2 models with searched `t`.
    Slerp,
    /// DELLA (magnitude-based Drop And REscale) with searched model weights and drop rate.
    Della,
}

/// Configuration for evolutionary model merging.
#[derive(Clone, Debug)]
pub struct EvoMergeConfig {
    /// Underlying merge strategy to parameterize.
    pub strategy: EvoMergeStrategy,

    /// Offspring population size `lambda >= 1` per generation.
    pub population_size: usize,

    /// Number of evolutionary generations `>= 1`.
    pub generations: usize,

    /// Initial global step size `sigma > 0.0` for CMA-ES sampling.
    pub initial_sigma: f64,

    /// When `true`, optimize independent merge parameters per parameter tensor/layer.
    /// When `false`, optimize a single global set of merge parameters across all layers.
    pub per_layer: bool,

    /// Deterministic PRNG seed for reproducible optimization.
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
        population_size: usize,
        generations: usize,
        seed: u64,
    ) -> Result<Self, MergeError> {
        let cfg = Self {
            strategy,
            population_size,
            generations,
            initial_sigma: 0.5,
            per_layer: false,
            seed,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Set the initial CMA-ES step size `sigma > 0.0`.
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
        if self.population_size == 0 {
            return Err(MergeError::InvalidConfig(
                "EvoMerge population_size must be >= 1, got 0".to_string(),
            ));
        }
        if self.generations == 0 {
            return Err(MergeError::InvalidConfig(
                "EvoMerge generations must be >= 1, got 0".to_string(),
            ));
        }
        if !self.initial_sigma.is_finite() || self.initial_sigma <= 0.0 {
            return Err(MergeError::InvalidConfig(format!(
                "EvoMerge initial_sigma must be finite and > 0.0, got {}",
                self.initial_sigma
            )));
        }
        Ok(())
    }
}

/// Output of an evolutionary model merge run.
#[derive(Clone, Debug)]
pub struct EvoMergeResult {
    /// Best merged model discovered across all generations.
    pub best_model: Model,
    /// Highest objective score achieved.
    pub best_score: f64,
    /// Search parameter vector that produced `best_model`.
    pub best_params: Vec<f64>,
    /// Best-so-far objective score at the end of each generation
    /// (monotonically non-decreasing, length equals `config.generations`).
    pub history: Vec<f64>,
}

/// Deterministic SplitMix64 PRNG with Box-Muller Gaussian sampling (zero external deps).
#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
    spare_normal: Option<f64>,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed, spare_normal: None }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0.0, 1.0)` using top 53 bits of IEEE-754 mantissa precision.
    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal `N(0, 1)` sample via Box-Muller transform.
    fn next_normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare_normal = Some(radius * theta.sin());
        radius * theta.cos()
    }
}

/// Evaluated candidate in a generation.
struct Candidate {
    params: Vec<f64>,
    score: f64,
    model: Model,
}

/// Evolutionary model merging using deterministic separable CMA-ES.
///
/// # Arguments
/// * `models` - Non-empty slice of candidate models with identical architectures
/// * `base` - Optional base model (required for `Ties`, `Dare`, and `Della`)
/// * `config` - Evolutionary optimizer and strategy configuration
/// * `objective` - Objective function mapping a candidate merged `Model` to a finite `f64`
///   score (higher is better)
///
/// # Errors
/// Fails closed on empty models, invalid configuration, missing required base model,
/// incompatible architectures/shapes, non-finite tensor entries, or non-finite objective scores.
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

    if models.is_empty() {
        return Err(MergeError::InsufficientModels { min: 1, got: 0 });
    }

    let param_names = validate_models_and_base(models, base)?;
    validate_strategy_requirements(config.strategy, models.len(), base)?;

    let dim = search_dimension(config.strategy, models.len(), param_names.len(), config.per_layer);
    let dim_f = dim as f64;
    let lambda = config.population_size;
    let mu = (lambda / 2).max(1);

    // Log-linear recombination weights w_0 >= w_1 >= ... >= w_{mu-1} summing to 1.
    let raw_weights: Vec<f64> =
        (0..mu).map(|i| ((mu as f64) + 0.5).ln() - ((i + 1) as f64).ln()).collect();
    let weight_sum: f64 = raw_weights.iter().sum();
    let weights: Vec<f64> = raw_weights.into_iter().map(|w| w / weight_sum).collect();
    let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();

    // CSA and separable diagonal covariance learning rates (Ros & Hansen 2008).
    let c_sigma = (mu_eff + 2.0) / (dim_f + mu_eff + 5.0);
    let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (dim_f + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
    let chi_d = dim_f.sqrt() * (1.0 - 1.0 / (4.0 * dim_f) + 1.0 / (21.0 * dim_f * dim_f));

    let c_c = (4.0 + mu_eff / dim_f) / (dim_f + 4.0 + 2.0 * mu_eff / dim_f);
    let c_1_base = 2.0 / ((dim_f + 1.3).powi(2) + mu_eff);
    let c_mu_base = (1.0 - c_1_base)
        .min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dim_f + 2.0).powi(2) + mu_eff));
    let sep_scale = (dim_f + 2.0) / 3.0;
    let c_1 = (c_1_base * sep_scale).min(1.0);
    let c_mu = (c_mu_base * sep_scale).min(1.0 - c_1);

    let mut mean = vec![0.0f64; dim];
    let mut diag_std = vec![1.0f64; dim];
    let mut p_sigma = vec![0.0f64; dim];
    let mut p_c = vec![0.0f64; dim];
    let mut sigma = config.initial_sigma;
    let mut rng = SplitMix64::new(config.seed);

    // Evaluate initial mean (all zeros) to establish baseline incumbent.
    let init_model = materialize_model(
        models,
        base,
        &param_names,
        config.strategy,
        config.per_layer,
        &mean,
        config.seed,
    )?;
    let init_score = eval_finite(&objective, &init_model)?;

    let mut best_model = init_model;
    let mut best_score = init_score;
    let mut best_params = mean.clone();
    let mut history = Vec::with_capacity(config.generations);

    for gen in 0..config.generations {
        let mut candidates: Vec<Candidate> = Vec::with_capacity(lambda);
        for _ in 0..lambda {
            let mut params = Vec::with_capacity(dim);
            for j in 0..dim {
                let z = rng.next_normal();
                params.push(mean[j] + sigma * diag_std[j] * z);
            }

            let model = materialize_model(
                models,
                base,
                &param_names,
                config.strategy,
                config.per_layer,
                &params,
                config.seed,
            )?;
            let score = eval_finite(&objective, &model)?;
            candidates.push(Candidate { params, score, model });
        }

        // Rank descending by objective score (higher is better).
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));

        if let Some(top) = candidates.first() {
            if top.score > best_score {
                best_score = top.score;
                best_params = top.params.clone();
                best_model = top.model.clone();
            }
        }
        history.push(best_score);

        // Recombine top-mu parents into new mean.
        let mut new_mean = vec![0.0f64; dim];
        for (i, &w_i) in weights.iter().enumerate() {
            let cand_params = &candidates[i].params;
            for j in 0..dim {
                new_mean[j] += w_i * cand_params[j];
            }
        }

        // Update isotropic evolution path p_sigma.
        let c_sigma_factor = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let mut y_w = vec![0.0f64; dim];
        for j in 0..dim {
            let denom = (sigma * diag_std[j]).max(MIN_SIGMA);
            y_w[j] = (new_mean[j] - mean[j]) / denom;
            p_sigma[j] = (1.0 - c_sigma) * p_sigma[j] + c_sigma_factor * y_w[j];
        }

        let norm_p_sigma = p_sigma.iter().map(|v| v * v).sum::<f64>().sqrt();
        let gen_decay = (1.0 - (1.0 - c_sigma).powi(2 * (gen as i32 + 1))).max(1e-12);
        let h_sigma = if norm_p_sigma / gen_decay.sqrt() < (1.4 + 2.0 / (dim_f + 1.0)) * chi_d {
            1.0
        } else {
            0.0
        };

        // Update anisotropic evolution path p_c.
        let c_c_factor = h_sigma * (c_c * (2.0 - c_c) * mu_eff).sqrt();
        for j in 0..dim {
            p_c[j] = (1.0 - c_c) * p_c[j] + c_c_factor * diag_std[j] * y_w[j];
        }

        // Update diagonal covariance C_jj = diag_std[j]^2.
        let cov_params =
            DiagCovParams { sigma, c_1, c_mu, delta_h: (1.0 - h_sigma) * c_c * (2.0 - c_c) };
        update_diag_covariance(&mut diag_std, &candidates, &weights, &mean, &p_c, cov_params);

        // Cumulative step-size adaptation.
        let exponent = ((c_sigma / d_sigma) * (norm_p_sigma / chi_d - 1.0)).clamp(-2.0, 2.0);
        sigma = (sigma * exponent.exp()).clamp(MIN_SIGMA, MAX_SIGMA);
        mean = new_mean;
    }

    Ok(EvoMergeResult { best_model, best_score, best_params, history })
}

struct DiagCovParams {
    sigma: f64,
    c_1: f64,
    c_mu: f64,
    delta_h: f64,
}

fn update_diag_covariance(
    diag_std: &mut [f64],
    candidates: &[Candidate],
    weights: &[f64],
    mean: &[f64],
    p_c: &[f64],
    params: DiagCovParams,
) {
    let inv_sigma = 1.0 / params.sigma.max(MIN_SIGMA);
    for j in 0..diag_std.len() {
        let old_var = diag_std[j] * diag_std[j];
        let rank_mu_sum: f64 = weights
            .iter()
            .enumerate()
            .map(|(i, &w_i)| {
                let diff = (candidates[i].params[j] - mean[j]) * inv_sigma;
                w_i * diff * diff
            })
            .sum();
        let new_var = (1.0 - params.c_1 - params.c_mu) * old_var
            + params.c_1 * (p_c[j] * p_c[j] + params.delta_h * old_var)
            + params.c_mu * rank_mu_sum;
        diag_std[j] = new_var.clamp(MIN_DIAG_VAR, MAX_DIAG_VAR).sqrt();
    }
}

/// Evaluate objective closure and fail closed on non-finite scores.
fn eval_finite<F>(objective: &F, model: &Model) -> Result<f64, MergeError>
where
    F: Fn(&Model) -> Result<f64, MergeError>,
{
    let score = objective(model)?;
    if !score.is_finite() {
        return Err(MergeError::InvalidConfig(format!(
            "Objective function returned non-finite score: {score}"
        )));
    }
    Ok(score)
}

/// Validate models and optional base model share identical non-empty key sets,
/// matching shapes, and finite values.
fn validate_models_and_base(
    models: &[Model],
    base: Option<&Model>,
) -> Result<Vec<String>, MergeError> {
    let reference = &models[0];
    if reference.is_empty() {
        return Err(MergeError::InvalidConfig("Models must contain at least one parameter".into()));
    }

    let mut param_names: Vec<String> = reference.keys().cloned().collect();
    param_names.sort();

    for (idx, model) in models.iter().enumerate() {
        validate_single_model(reference, model, &param_names, &format!("model {idx}"))?;
    }

    if let Some(base_model) = base {
        validate_single_model(reference, base_model, &param_names, "base")?;
    }

    Ok(param_names)
}

fn validate_single_model(
    reference: &Model,
    candidate: &Model,
    param_names: &[String],
    label: &str,
) -> Result<(), MergeError> {
    if candidate.len() != reference.len() {
        return Err(MergeError::IncompatibleArchitectures(format!(
            "{label} has {} parameters, expected {}",
            candidate.len(),
            reference.len()
        )));
    }
    for name in param_names {
        let ref_tensor = reference.get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("Reference missing parameter: {name}"))
        })?;
        let tensor = candidate.get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("{label} missing parameter: {name}"))
        })?;
        if tensor.len() != ref_tensor.len() {
            return Err(MergeError::ShapeMismatch(format!(
                "{} (reference: {}, {}: {})",
                name,
                ref_tensor.len(),
                label,
                tensor.len()
            )));
        }
        if tensor.data().iter().any(|v| !v.is_finite()) {
            return Err(MergeError::InvalidConfig(format!(
                "Non-finite value (NaN/Inf) in {label} parameter {name}"
            )));
        }
    }
    Ok(())
}

/// Validate strategy-specific model count and base model requirements.
fn validate_strategy_requirements(
    strategy: EvoMergeStrategy,
    num_models: usize,
    base: Option<&Model>,
) -> Result<(), MergeError> {
    let require_base = |label: &str| {
        if base.is_none() {
            return Err(MergeError::InvalidConfig(format!(
                "{label} evolutionary merge requires a base model"
            )));
        }
        Ok(())
    };
    match strategy {
        EvoMergeStrategy::Linear => Ok(()),
        EvoMergeStrategy::Slerp if num_models != 2 => Err(MergeError::InvalidConfig(format!(
            "SLERP evolutionary merge requires exactly 2 models, got {num_models}"
        ))),
        EvoMergeStrategy::Slerp => Ok(()),
        EvoMergeStrategy::Ties => {
            require_base("TIES")?;
            if num_models < 2 {
                return Err(MergeError::InsufficientModels { min: 2, got: num_models });
            }
            Ok(())
        }
        EvoMergeStrategy::Dare => require_base("DARE"),
        EvoMergeStrategy::Della => require_base("DELLA"),
    }
}

/// Dimension of the continuous CMA-ES search vector for the chosen strategy.
fn search_dimension(
    strategy: EvoMergeStrategy,
    num_models: usize,
    num_layers: usize,
    per_layer: bool,
) -> usize {
    let block = match strategy {
        EvoMergeStrategy::Linear => num_models,
        EvoMergeStrategy::Slerp => 1,
        EvoMergeStrategy::Ties | EvoMergeStrategy::Dare | EvoMergeStrategy::Della => num_models + 1,
    };
    if per_layer {
        block * num_layers
    } else {
        block
    }
}

/// Numerically stable sigmoid `1 / (1 + exp(-x))`.
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

/// Numerically stable softmax mapping logits to convex weights summing to 1.0.
fn softmax(logits: &[f64]) -> Vec<f64> {
    let max_val = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Materialize a merged `Model` from a continuous search vector `params`.
fn materialize_model(
    models: &[Model],
    base: Option<&Model>,
    param_names: &[String],
    strategy: EvoMergeStrategy,
    per_layer: bool,
    params: &[f64],
    seed: u64,
) -> Result<Model, MergeError> {
    match strategy {
        EvoMergeStrategy::Linear => materialize_linear(models, param_names, per_layer, params),
        EvoMergeStrategy::Slerp => materialize_slerp(models, param_names, per_layer, params),
        EvoMergeStrategy::Ties | EvoMergeStrategy::Dare | EvoMergeStrategy::Della => {
            let base_model = base.ok_or_else(|| {
                MergeError::InvalidConfig(format!("Strategy {strategy:?} requires a base model"))
            })?;
            materialize_task_vector_strategy(
                models,
                base_model,
                param_names,
                strategy,
                per_layer,
                params,
                seed,
            )
        }
    }
}

fn materialize_linear(
    models: &[Model],
    param_names: &[String],
    per_layer: bool,
    params: &[f64],
) -> Result<Model, MergeError> {
    let k = models.len();
    let mut merged = HashMap::with_capacity(param_names.len());
    let global_weights = if per_layer { None } else { Some(softmax(&params[0..k])) };

    for (layer_idx, name) in param_names.iter().enumerate() {
        let layer_weights: Vec<f64> = match &global_weights {
            Some(w) => w.clone(),
            None => {
                let start = layer_idx * k;
                softmax(&params[start..start + k])
            }
        };

        let first = models[0].get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("Missing parameter {name}"))
        })?;
        let n = first.len();
        let mut acc = vec![0.0f64; n];

        for (model, &w_m) in models.iter().zip(layer_weights.iter()) {
            let data = model
                .get(name)
                .ok_or_else(|| {
                    MergeError::IncompatibleArchitectures(format!("Missing parameter {name}"))
                })?
                .data();
            for (slot, &val) in acc.iter_mut().zip(data.iter()) {
                *slot += w_m * f64::from(val);
            }
        }

        let mut out = Array1::zeros(n);
        for (i, v) in acc.into_iter().enumerate() {
            out[i] = v as f32;
        }
        merged.insert(name.clone(), Tensor::new(out, false));
    }

    Ok(merged)
}

fn materialize_slerp(
    models: &[Model],
    param_names: &[String],
    per_layer: bool,
    params: &[f64],
) -> Result<Model, MergeError> {
    if !per_layer {
        let t = (sigmoid(params[0]) as f32).clamp(0.0, 1.0);
        let cfg = SlerpConfig::new(t)?;
        return slerp_merge(&models[0], &models[1], &cfg);
    }

    let mut merged = HashMap::with_capacity(param_names.len());
    for (layer_idx, name) in param_names.iter().enumerate() {
        let t = (sigmoid(params[layer_idx]) as f32).clamp(0.0, 1.0);
        let cfg = SlerpConfig::new(t)?;

        let t1 = models[0].get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("Missing parameter {name}"))
        })?;
        let t2 = models[1].get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("Missing parameter {name}"))
        })?;

        let mut m1 = HashMap::with_capacity(1);
        m1.insert(name.clone(), t1.clone());
        let mut m2 = HashMap::with_capacity(1);
        m2.insert(name.clone(), t2.clone());

        let layer_merged = slerp_merge(&m1, &m2, &cfg)?;
        let out_tensor = layer_merged.get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("SLERP output missing {name}"))
        })?;
        merged.insert(name.clone(), out_tensor.clone());
    }

    Ok(merged)
}

fn materialize_task_vector_strategy(
    models: &[Model],
    base: &Model,
    param_names: &[String],
    strategy: EvoMergeStrategy,
    per_layer: bool,
    params: &[f64],
    seed: u64,
) -> Result<Model, MergeError> {
    let k = models.len();
    let block = k + 1;

    if !per_layer {
        let weights = softmax(&params[0..k]);
        let scales: Vec<f32> = weights.iter().map(|&w| (w * k as f64) as f32).collect();
        let scaled_models = scale_model_deltas(models, base, param_names, &scales)?;
        return run_task_vector_merge(strategy, &scaled_models, base, params[k], seed);
    }

    let mut merged = HashMap::with_capacity(param_names.len());
    for (layer_idx, name) in param_names.iter().enumerate() {
        let start = layer_idx * block;
        let weights = softmax(&params[start..start + k]);
        let scales: Vec<f32> = weights.iter().map(|&w| (w * k as f64) as f32).collect();
        let hyper_logit = params[start + k];

        let base_tensor = base.get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("Base missing parameter {name}"))
        })?;
        let mut single_base = HashMap::with_capacity(1);
        single_base.insert(name.clone(), base_tensor.clone());

        let mut single_models = Vec::with_capacity(k);
        for (model, &scale) in models.iter().zip(scales.iter()) {
            let tensor = model.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!("Model missing parameter {name}"))
            })?;
            let delta = tensor.data() - base_tensor.data();
            let scaled = base_tensor.data() + &(delta * scale);
            let mut m = HashMap::with_capacity(1);
            m.insert(name.clone(), Tensor::new(scaled, false));
            single_models.push(m);
        }

        let layer_seed = seed.wrapping_add(layer_idx as u64);
        let layer_out =
            run_task_vector_merge(strategy, &single_models, &single_base, hyper_logit, layer_seed)?;
        let out_tensor = layer_out.get(name).ok_or_else(|| {
            MergeError::IncompatibleArchitectures(format!("Merged output missing {name}"))
        })?;
        merged.insert(name.clone(), out_tensor.clone());
    }

    Ok(merged)
}

fn scale_model_deltas(
    models: &[Model],
    base: &Model,
    param_names: &[String],
    scales: &[f32],
) -> Result<Vec<Model>, MergeError> {
    let mut scaled_models = Vec::with_capacity(models.len());
    for (model, &scale) in models.iter().zip(scales.iter()) {
        let mut scaled = HashMap::with_capacity(param_names.len());
        for name in param_names {
            let base_tensor = base.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!("Base missing parameter {name}"))
            })?;
            let tensor = model.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!("Model missing parameter {name}"))
            })?;
            let delta = tensor.data() - base_tensor.data();
            let adjusted = base_tensor.data() + &(delta * scale);
            scaled.insert(name.clone(), Tensor::new(adjusted, false));
        }
        scaled_models.push(scaled);
    }
    Ok(scaled_models)
}

fn run_task_vector_merge(
    strategy: EvoMergeStrategy,
    scaled_models: &[Model],
    base: &Model,
    hyper_logit: f64,
    seed: u64,
) -> Result<Model, MergeError> {
    match strategy {
        EvoMergeStrategy::Ties => {
            let density = (sigmoid(hyper_logit) as f32).clamp(0.05, 1.0);
            let cfg = TiesConfig::new(density)?;
            ties_merge(scaled_models, base, &cfg)
        }
        EvoMergeStrategy::Dare => {
            let drop_prob = (sigmoid(hyper_logit) as f32).clamp(0.0, 0.95);
            let cfg = DareConfig::new(drop_prob)?.with_seed(seed);
            dare_merge(scaled_models, base, &cfg)
        }
        EvoMergeStrategy::Della => {
            let drop_rate = (sigmoid(hyper_logit) as f32).clamp(0.0, 0.90);
            let max_eps = (2.0 * drop_rate).min(2.0 * (0.95 - drop_rate)).max(0.0);
            let epsilon = 0.2f32.min(max_eps);
            let cfg = DellaConfig::new(drop_rate, epsilon, seed)?;
            della_merge(scaled_models, base, &cfg)
        }
        EvoMergeStrategy::Linear | EvoMergeStrategy::Slerp => Err(MergeError::InvalidConfig(
            "Internal error: non-task-vector strategy dispatched to task-vector helper".to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_model(entries: &[(&str, Vec<f32>)]) -> Model {
        let mut model = HashMap::new();
        for (name, vals) in entries {
            model.insert((*name).to_string(), Tensor::from_vec(vals.clone(), false));
        }
        model
    }

    /// Negative squared L2 distance to a synthetic target model (higher is better, max 0.0).
    fn neg_l2_score(candidate: &Model, target: &Model) -> Result<f64, MergeError> {
        let mut sq_err = 0.0f64;
        for (name, target_t) in target {
            let cand_t = candidate.get(name).ok_or_else(|| {
                MergeError::IncompatibleArchitectures(format!("Missing parameter {name}"))
            })?;
            for (&a, &b) in cand_t.data().iter().zip(target_t.data().iter()) {
                let d = f64::from(a) - f64::from(b);
                sq_err += d * d;
            }
        }
        Ok(-sq_err)
    }

    #[test]
    fn test_evo_config_validation() {
        assert!(EvoMergeConfig::new(EvoMergeStrategy::Linear, 8, 10, 42).is_ok());
        assert!(EvoMergeConfig::new(EvoMergeStrategy::Linear, 0, 10, 42).is_err());
        assert!(EvoMergeConfig::new(EvoMergeStrategy::Linear, 8, 0, 42).is_err());

        let base_cfg = EvoMergeConfig::new(EvoMergeStrategy::Linear, 8, 10, 42).expect("valid");
        assert!(base_cfg.clone().with_initial_sigma(0.0).is_err());
        assert!(base_cfg.clone().with_initial_sigma(-0.5).is_err());
        assert!(base_cfg.clone().with_initial_sigma(f64::NAN).is_err());
        assert!(base_cfg.with_initial_sigma(f64::INFINITY).is_err());
    }

    #[test]
    fn test_evo_linear_monotonic_improvement_and_target_recovery() {
        // Target is 0.8 * m1 + 0.2 * m2 on layer1 and 0.15 * m1 + 0.85 * m2 on layer2.
        let m1 = make_model(&[("l1", vec![10.0, 0.0, -5.0]), ("l2", vec![0.0, 10.0])]);
        let m2 = make_model(&[("l1", vec![0.0, 10.0, 5.0]), ("l2", vec![10.0, 0.0])]);
        let target = make_model(&[("l1", vec![8.0, 2.0, -3.0]), ("l2", vec![8.5, 1.5])]);

        let cfg = EvoMergeConfig::new(EvoMergeStrategy::Linear, 12, 30, 1234)
            .expect("valid config")
            .with_per_layer(true);

        let result = evolutionary_merge(&[m1, m2], None, &cfg, |m| neg_l2_score(m, &target))
            .expect("evo merge ok");

        assert_eq!(result.history.len(), 30);

        // History must be monotonically non-decreasing.
        for window in result.history.windows(2) {
            assert!(
                window[1] >= window[0],
                "history must be monotonically non-decreasing: {} < {}",
                window[1],
                window[0]
            );
        }

        // Final score must strictly improve over initial uniform blend and closely match target.
        let initial_score = result.history[0];
        assert!(
            result.best_score > initial_score,
            "expected strict improvement: best={} vs initial={}",
            result.best_score,
            initial_score
        );
        assert!(
            result.best_score > -0.1,
            "expected close recovery of synthetic target, got score {}",
            result.best_score
        );
    }

    #[test]
    fn test_evo_determinism_by_seed() {
        let m1 = make_model(&[("w", vec![1.0, 2.0, 3.0])]);
        let m2 = make_model(&[("w", vec![4.0, -1.0, 0.0])]);
        let target = make_model(&[("w", vec![2.0, 1.0, 2.0])]);

        let cfg = EvoMergeConfig::new(EvoMergeStrategy::Slerp, 8, 12, 777).expect("valid config");
        let r1 =
            evolutionary_merge(&[m1.clone(), m2.clone()], None, &cfg, |m| neg_l2_score(m, &target))
                .expect("run 1 ok");
        let r2 = evolutionary_merge(&[m1, m2], None, &cfg, |m| neg_l2_score(m, &target))
            .expect("run 2 ok");

        assert_eq!(r1.best_score.to_bits(), r2.best_score.to_bits());
        assert_eq!(r1.best_params, r2.best_params);
        assert_eq!(r1.history, r2.history);
        assert_eq!(r1.best_model["w"].data(), r2.best_model["w"].data());
    }

    #[test]
    fn test_evo_supports_ties_dare_della_strategies() {
        let base = make_model(&[("w", vec![0.0, 0.0, 0.0, 0.0])]);
        let m1 = make_model(&[("w", vec![2.0, 0.5, -1.0, 3.0])]);
        let m2 = make_model(&[("w", vec![1.0, -0.2, -2.0, 2.0])]);
        let target = make_model(&[("w", vec![1.5, 0.3, -1.5, 2.5])]);
        let models = vec![m1, m2];

        for strategy in [EvoMergeStrategy::Ties, EvoMergeStrategy::Dare, EvoMergeStrategy::Della] {
            let cfg = EvoMergeConfig::new(strategy, 6, 8, 99).expect("valid config");
            let res = evolutionary_merge(&models, Some(&base), &cfg, |m| neg_l2_score(m, &target))
                .expect("strategy merge ok");
            assert_eq!(res.history.len(), 8);
            assert!(res.best_score.is_finite());
        }
    }

    #[test]
    fn test_evo_rejects_invalid_inputs_and_non_finite_scores() {
        let m1 = make_model(&[("w", vec![1.0, 2.0])]);
        let m2 = make_model(&[("w", vec![3.0, 4.0])]);
        let cfg = EvoMergeConfig::new(EvoMergeStrategy::Linear, 6, 5, 1).expect("valid");

        // Empty models
        assert!(matches!(
            evolutionary_merge(&[], None, &cfg, |_| Ok(0.0)),
            Err(MergeError::InsufficientModels { min: 1, got: 0 })
        ));

        // Non-finite objective score (NaN)
        assert!(matches!(
            evolutionary_merge(&[m1.clone(), m2.clone()], None, &cfg, |_| Ok(f64::NAN)),
            Err(MergeError::InvalidConfig(_))
        ));

        // Non-finite objective score (+Inf)
        assert!(matches!(
            evolutionary_merge(&[m1.clone(), m2.clone()], None, &cfg, |_| Ok(f64::INFINITY)),
            Err(MergeError::InvalidConfig(_))
        ));

        // Missing base for DELLA
        let della_cfg = EvoMergeConfig::new(EvoMergeStrategy::Della, 6, 5, 1).expect("valid");
        assert!(matches!(
            evolutionary_merge(&[m1.clone(), m2.clone()], None, &della_cfg, |_| Ok(0.0)),
            Err(MergeError::InvalidConfig(_))
        ));

        // Wrong model count for SLERP
        let slerp_cfg = EvoMergeConfig::new(EvoMergeStrategy::Slerp, 6, 5, 1).expect("valid");
        assert!(matches!(
            evolutionary_merge(&[m1.clone()], None, &slerp_cfg, |_| Ok(0.0)),
            Err(MergeError::InvalidConfig(_))
        ));

        // NaN in model weights
        let nan_model = make_model(&[("w", vec![f32::NAN, 1.0])]);
        assert!(matches!(
            evolutionary_merge(&[nan_model, m2], None, &cfg, |_| Ok(0.0)),
            Err(MergeError::InvalidConfig(_))
        ));
    }
}
