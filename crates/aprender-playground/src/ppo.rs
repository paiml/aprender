//! Pure-Rust in-process batched Proximal Policy Optimization (PPO) trainer.
//!
//! Includes Welford observation normalization ([`RunningMeanStd`]), orthogonal-initialized
//! MLP actor-critic ([`MlpActorCritic`]), generalized advantage estimation ([`compute_gae`]),
//! clipped surrogate + clipped value objective, entropy bonus, and decoupled [`AdamW`] with
//! global gradient norm clipping.

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::deploy::DeployPolicy;
use crate::env::{PlaygroundEnv, SplitMix64, VecEnv};
use crate::error::{check_finite_scalar, check_finite_slice, PlaygroundError, PlaygroundResult};

/// Hidden-layer activation function for MLP policy and value networks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Activation {
    /// Hyperbolic tangent activation.
    Tanh,
    /// Rectified linear unit activation.
    Relu,
}

impl Activation {
    pub(crate) fn apply(self, x: f64) -> f64 {
        match self {
            Self::Tanh => x.tanh(),
            Self::Relu => x.max(0.0),
        }
    }

    pub(crate) fn derivative_from_pre_act(self, pre_act: f64) -> f64 {
        match self {
            Self::Tanh => {
                let t = pre_act.tanh();
                1.0 - t * t
            }
            Self::Relu => {
                if pre_act > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// Hyperparameters for [`PpoTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PpoConfig {
    /// Discount factor `gamma in (0, 1]`.
    pub gamma: f64,
    /// GAE smoothing factor `lambda in [0, 1]`.
    pub gae_lambda: f64,
    /// Policy ratio clipping epsilon `> 0`.
    pub clip_eps: f64,
    /// Value function clipping epsilon `> 0`.
    pub value_clip_eps: f64,
    /// Value loss coefficient `>= 0`.
    pub value_coef: f64,
    /// Entropy bonus coefficient `>= 0`.
    pub entropy_coef: f64,
    /// AdamW learning rate `> 0`.
    pub lr: f64,
    /// AdamW decoupled weight decay `>= 0`.
    pub weight_decay: f64,
    /// AdamW first moment decay `beta1 in (0, 1)`.
    pub adam_beta1: f64,
    /// AdamW second moment decay `beta2 in (0, 1)`.
    pub adam_beta2: f64,
    /// AdamW numerical stability epsilon `> 0`.
    pub adam_eps: f64,
    /// Global L2 gradient norm clipping threshold `> 0`.
    pub max_grad_norm: f64,
    /// Number of SGD epochs per rollout update `> 0`.
    pub update_epochs: usize,
    /// Number of minibatches per epoch `> 0`.
    pub minibatches: usize,
    /// Hidden layer widths for actor and critic MLPs.
    pub hidden_sizes: Vec<usize>,
    /// Hidden activation function.
    pub activation: Activation,
    /// Whether to standardize advantages per minibatch.
    pub normalize_advantages: bool,
    /// Whether to normalize observations using [`RunningMeanStd`].
    pub normalize_obs: bool,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_eps: 0.2,
            value_clip_eps: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.01,
            lr: 3e-4,
            weight_decay: 1e-4,
            adam_beta1: 0.9,
            adam_beta2: 0.999,
            adam_eps: 1e-5,
            max_grad_norm: 0.5,
            update_epochs: 4,
            minibatches: 4,
            hidden_sizes: vec![64, 64],
            activation: Activation::Tanh,
            normalize_advantages: true,
            normalize_obs: true,
        }
    }
}

impl PpoConfig {
    /// Fail-closed hyperparameter validation.
    pub fn validate(&self) -> PlaygroundResult<()> {
        self.validate_finite_scalars()?;
        check_range_oc("gamma", self.gamma, 0.0, 1.0)?;
        check_range_cc("gae_lambda", self.gae_lambda, 0.0, 1.0)?;
        check_positive("clip_eps", self.clip_eps)?;
        check_positive("value_clip_eps", self.value_clip_eps)?;
        check_non_negative("value_coef", self.value_coef)?;
        check_non_negative("entropy_coef", self.entropy_coef)?;
        check_positive("lr", self.lr)?;
        check_non_negative("weight_decay", self.weight_decay)?;
        check_range_oo("adam_beta1", self.adam_beta1, 0.0, 1.0)?;
        check_range_oo("adam_beta2", self.adam_beta2, 0.0, 1.0)?;
        check_positive("adam_eps", self.adam_eps)?;
        check_positive("max_grad_norm", self.max_grad_norm)?;
        if self.update_epochs == 0 {
            return Err(PlaygroundError::InvalidConfig(
                "update_epochs must be > 0".to_string(),
            ));
        }
        if self.minibatches == 0 {
            return Err(PlaygroundError::InvalidConfig(
                "minibatches must be > 0".to_string(),
            ));
        }
        if self.hidden_sizes.contains(&0) {
            return Err(PlaygroundError::InvalidConfig(
                "hidden_sizes entries must be > 0".to_string(),
            ));
        }
        Ok(())
    }

    fn validate_finite_scalars(&self) -> PlaygroundResult<()> {
        check_finite_scalar("gamma", self.gamma)?;
        check_finite_scalar("gae_lambda", self.gae_lambda)?;
        check_finite_scalar("clip_eps", self.clip_eps)?;
        check_finite_scalar("value_clip_eps", self.value_clip_eps)?;
        check_finite_scalar("value_coef", self.value_coef)?;
        check_finite_scalar("entropy_coef", self.entropy_coef)?;
        check_finite_scalar("lr", self.lr)?;
        check_finite_scalar("weight_decay", self.weight_decay)?;
        check_finite_scalar("adam_beta1", self.adam_beta1)?;
        check_finite_scalar("adam_beta2", self.adam_beta2)?;
        check_finite_scalar("adam_eps", self.adam_eps)?;
        check_finite_scalar("max_grad_norm", self.max_grad_norm)
    }
}

fn compute_advantage_stats(buffer: &RolloutBuffer, chunk: &[usize], normalize: bool) -> (f64, f64) {
    if !normalize || chunk.len() <= 1 {
        return (0.0, 1.0);
    }
    let inv_mb = 1.0 / (chunk.len() as f64);
    let mean = chunk.iter().map(|&i| buffer.advantages[i]).sum::<f64>() * inv_mb;
    let var = chunk
        .iter()
        .map(|&i| (buffer.advantages[i] - mean).powi(2))
        .sum::<f64>()
        * inv_mb;
    (mean, (var + 1e-8).sqrt())
}

fn clipped_value_loss(v_pred: f64, old_val: f64, ret: f64, clip_eps: f64) -> (f64, f64) {
    let v_diff = v_pred - old_val;
    let v_pred_clipped = old_val + v_diff.clamp(-clip_eps, clip_eps);
    let v_loss_unclipped = 0.5 * (v_pred - ret).powi(2);
    let v_loss_clipped = 0.5 * (v_pred_clipped - ret).powi(2);
    let value_loss = v_loss_unclipped.max(v_loss_clipped);
    let d_vloss_d_v = if v_loss_unclipped >= v_loss_clipped {
        v_pred - ret
    } else if v_diff.abs() <= clip_eps {
        v_pred_clipped - ret
    } else {
        0.0
    };
    (value_loss, d_vloss_d_v)
}

/// Online Welford running mean and standard deviation tracker for observation normalization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunningMeanStd {
    mean: Vec<f64>,
    m2: Vec<f64>,
    count: f64,
    eps: f64,
}

impl RunningMeanStd {
    /// Creates a new tracker for vectors of dimension `dim`.
    pub fn new(dim: usize) -> PlaygroundResult<Self> {
        if dim == 0 {
            return Err(PlaygroundError::InvalidConfig(
                "RunningMeanStd dimension must be > 0".to_string(),
            ));
        }
        Ok(Self {
            mean: vec![0.0; dim],
            m2: vec![1.0; dim],
            count: 1e-4,
            eps: 1e-8,
        })
    }

    /// Vector dimensionality.
    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    /// Number of observations ingested.
    pub fn count(&self) -> f64 {
        self.count
    }

    /// Current running mean.
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Current running standard deviation (strictly positive).
    pub fn std(&self) -> Vec<f64> {
        let denom = self.count.max(1.0);
        self.m2
            .iter()
            .map(|&m2| ((m2 / denom).max(0.0) + self.eps).sqrt())
            .collect()
    }

    /// Updates running statistics with a single observation vector.
    pub fn update(&mut self, obs: &[f64]) -> PlaygroundResult<()> {
        if obs.len() != self.mean.len() {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "RunningMeanStd::update len {} != {}",
                obs.len(),
                self.mean.len()
            )));
        }
        check_finite_slice("rms_obs", obs)?;
        self.count += 1.0;
        for (i, &x) in obs.iter().enumerate() {
            let delta = x - self.mean[i];
            self.mean[i] += delta / self.count;
            let delta2 = x - self.mean[i];
            self.m2[i] += delta * delta2;
        }
        Ok(())
    }

    /// Updates running statistics with a batch of observation vectors.
    pub fn update_batch(&mut self, batch: &[Vec<f64>]) -> PlaygroundResult<()> {
        for obs in batch {
            self.update(obs)?;
        }
        Ok(())
    }

    /// Normalizes `obs` using the current mean and standard deviation, clamped to `[-10, 10]`.
    pub fn normalize(&self, obs: &[f64]) -> PlaygroundResult<Vec<f64>> {
        if obs.len() != self.mean.len() {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "RunningMeanStd::normalize len {} != {}",
                obs.len(),
                self.mean.len()
            )));
        }
        check_finite_slice("rms_norm_obs", obs)?;
        let stds = self.std();
        let mut out = Vec::with_capacity(obs.len());
        for i in 0..obs.len() {
            let v = ((obs[i] - self.mean[i]) / stds[i]).clamp(-10.0, 10.0);
            out.push(v);
        }
        Ok(out)
    }
}

/// Dense affine layer (`y = W x + b`) with row-major weight matrix `[out_dim, in_dim]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearLayer {
    /// Input feature dimension.
    pub in_dim: usize,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Row-major weights of length `out_dim * in_dim`.
    pub weights: Vec<f64>,
    /// Bias vector of length `out_dim`.
    pub bias: Vec<f64>,
}

impl LinearLayer {
    /// Creates an orthogonally initialized dense layer scaled by `gain`.
    pub fn new_orthogonal(
        in_dim: usize,
        out_dim: usize,
        gain: f64,
        rng: &mut SplitMix64,
    ) -> PlaygroundResult<Self> {
        if in_dim == 0 || out_dim == 0 {
            return Err(PlaygroundError::InvalidConfig(
                "LinearLayer dimensions must be > 0".to_string(),
            ));
        }
        check_finite_scalar("gain", gain)?;
        let weights = orthogonal_matrix(out_dim, in_dim, gain, rng);
        let bias = vec![0.0; out_dim];
        Ok(Self {
            in_dim,
            out_dim,
            weights,
            bias,
        })
    }

    /// Computes `W x + b`.
    pub fn forward(&self, input: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.out_dim);
        for row in 0..self.out_dim {
            let row_start = row * self.in_dim;
            let mut acc = self.bias[row];
            for col in 0..self.in_dim {
                acc += self.weights[row_start + col] * input[col];
            }
            out.push(acc);
        }
        out
    }

    /// Number of scalar parameters in this layer.
    pub fn param_count(&self) -> usize {
        self.weights.len() + self.bias.len()
    }
}

/// Generates an orthogonally initialized `[rows, cols]` matrix scaled by `gain`
/// using modified Gram-Schmidt QR decomposition.
fn orthogonal_matrix(rows: usize, cols: usize, gain: f64, rng: &mut SplitMix64) -> Vec<f64> {
    let transposed = rows < cols;
    let (m, n) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let mut cols_data: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..m).map(|_| rng.next_normal()).collect())
        .collect();

    gram_schmidt_columns(&mut cols_data, m);

    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let val = if transposed {
                cols_data[r][c]
            } else {
                cols_data[c][r]
            };
            out[r * cols + c] = val * gain;
        }
    }
    out
}

fn gram_schmidt_columns(cols_data: &mut [Vec<f64>], m: usize) {
    let n = cols_data.len();
    for j in 0..n {
        for k in 0..j {
            let dot: f64 = cols_data[j]
                .iter()
                .zip(&cols_data[k])
                .map(|(&a, &b)| a * b)
                .sum();
            for i in 0..m {
                cols_data[j][i] -= dot * cols_data[k][i];
            }
        }
        let norm: f64 = cols_data[j].iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for v in &mut cols_data[j] {
                *v /= norm;
            }
        } else {
            for (i, v) in cols_data[j].iter_mut().enumerate() {
                *v = if i == j % m { 1.0 } else { 0.0 };
            }
        }
    }
}

fn check_positive(name: &str, v: f64) -> PlaygroundResult<()> {
    if v <= 0.0 {
        return Err(PlaygroundError::InvalidConfig(format!(
            "{name} must be > 0, got {v}"
        )));
    }
    Ok(())
}

fn check_non_negative(name: &str, v: f64) -> PlaygroundResult<()> {
    if v < 0.0 {
        return Err(PlaygroundError::InvalidConfig(format!(
            "{name} must be >= 0, got {v}"
        )));
    }
    Ok(())
}

fn check_range_oc(name: &str, v: f64, lo: f64, hi: f64) -> PlaygroundResult<()> {
    if !(v > lo && v <= hi) {
        return Err(PlaygroundError::InvalidConfig(format!(
            "{name} must be in ({lo}, {hi}], got {v}"
        )));
    }
    Ok(())
}

fn check_range_cc(name: &str, v: f64, lo: f64, hi: f64) -> PlaygroundResult<()> {
    if !(v >= lo && v <= hi) {
        return Err(PlaygroundError::InvalidConfig(format!(
            "{name} must be in [{lo}, {hi}], got {v}"
        )));
    }
    Ok(())
}

fn check_range_oo(name: &str, v: f64, lo: f64, hi: f64) -> PlaygroundResult<()> {
    if !(v > lo && v < hi) {
        return Err(PlaygroundError::InvalidConfig(format!(
            "{name} must be in ({lo}, {hi}), got {v}"
        )));
    }
    Ok(())
}

/// Feed-forward MLP backbone + head.
#[derive(Debug, Clone, PartialEq)]
struct Mlp {
    layers: Vec<LinearLayer>,
    activation: Activation,
}

impl Mlp {
    fn new(
        in_dim: usize,
        out_dim: usize,
        hidden_sizes: &[usize],
        activation: Activation,
        head_gain: f64,
        rng: &mut SplitMix64,
    ) -> PlaygroundResult<Self> {
        let hidden_gain = 2.0_f64.sqrt();
        let mut layers = Vec::with_capacity(hidden_sizes.len() + 1);
        let mut prev = in_dim;
        for &h in hidden_sizes {
            layers.push(LinearLayer::new_orthogonal(prev, h, hidden_gain, rng)?);
            prev = h;
        }
        layers.push(LinearLayer::new_orthogonal(prev, out_dim, head_gain, rng)?);
        Ok(Self { layers, activation })
    }

    fn forward(&self, input: &[f64]) -> Vec<f64> {
        let mut cur = input.to_vec();
        let last = self.layers.len().saturating_sub(1);
        for (idx, layer) in self.layers.iter().enumerate() {
            let mut next = layer.forward(&cur);
            if idx < last {
                for v in &mut next {
                    *v = self.activation.apply(*v);
                }
            }
            cur = next;
        }
        cur
    }

    /// Forward pass returning `(output, layer_inputs, pre_activations)` for backprop.
    fn forward_with_cache(&self, input: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut inputs = Vec::with_capacity(self.layers.len());
        let mut pre_acts = Vec::with_capacity(self.layers.len());
        let mut cur = input.to_vec();
        let last = self.layers.len().saturating_sub(1);
        for (idx, layer) in self.layers.iter().enumerate() {
            inputs.push(cur.clone());
            let pre = layer.forward(&cur);
            pre_acts.push(pre.clone());
            if idx < last {
                cur = pre.into_iter().map(|v| self.activation.apply(v)).collect();
            } else {
                cur = pre;
            }
        }
        (cur, inputs, pre_acts)
    }

    /// Accumulates gradients into `grad_slice` (flat parameter order matching `write_params`).
    fn backward_accumulate(
        &self,
        d_out: &[f64],
        inputs: &[Vec<f64>],
        pre_acts: &[Vec<f64>],
        grad_slice: &mut [f64],
    ) {
        let mut layer_offsets = Vec::with_capacity(self.layers.len());
        let mut offset = 0;
        for layer in &self.layers {
            layer_offsets.push(offset);
            offset += layer.param_count();
        }

        let mut delta = d_out.to_vec();
        let last = self.layers.len().saturating_sub(1);
        for idx in (0..self.layers.len()).rev() {
            let layer = &self.layers[idx];
            if idx < last {
                for (d, &pre) in delta.iter_mut().zip(&pre_acts[idx]) {
                    *d *= self.activation.derivative_from_pre_act(pre);
                }
            }
            let inp = &inputs[idx];
            let w_off = layer_offsets[idx];
            let b_off = w_off + layer.weights.len();
            for row in 0..layer.out_dim {
                let d_row = delta[row];
                grad_slice[b_off + row] += d_row;
                let row_start = w_off + row * layer.in_dim;
                for col in 0..layer.in_dim {
                    grad_slice[row_start + col] += d_row * inp[col];
                }
            }
            if idx > 0 {
                let mut prev_delta = vec![0.0; layer.in_dim];
                for row in 0..layer.out_dim {
                    let d_row = delta[row];
                    let row_start = row * layer.in_dim;
                    for col in 0..layer.in_dim {
                        prev_delta[col] += layer.weights[row_start + col] * d_row;
                    }
                }
                delta = prev_delta;
            }
        }
    }

    fn param_count(&self) -> usize {
        self.layers.iter().map(LinearLayer::param_count).sum()
    }
}

/// Actor-Critic MLP with separate policy and value networks and diagonal Gaussian exploration.
#[derive(Debug, Clone, PartialEq)]
pub struct MlpActorCritic {
    obs_dim: usize,
    action_dim: usize,
    actor: Mlp,
    critic: Mlp,
    log_std: Vec<f64>,
}

impl MlpActorCritic {
    /// Constructs a new actor-critic network with orthogonal weight initialization.
    pub fn new(
        obs_dim: usize,
        action_dim: usize,
        hidden_sizes: &[usize],
        activation: Activation,
        seed: u64,
    ) -> PlaygroundResult<Self> {
        if obs_dim == 0 || action_dim == 0 {
            return Err(PlaygroundError::InvalidConfig(
                "obs_dim and action_dim must be > 0".to_string(),
            ));
        }
        let mut rng = SplitMix64::new(seed);
        let actor = Mlp::new(
            obs_dim,
            action_dim,
            hidden_sizes,
            activation,
            0.01,
            &mut rng,
        )?;
        let critic = Mlp::new(obs_dim, 1, hidden_sizes, activation, 1.0, &mut rng)?;
        let log_std = vec![0.0; action_dim];
        Ok(Self {
            obs_dim,
            action_dim,
            actor,
            critic,
            log_std,
        })
    }

    /// Observation dimension.
    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    /// Action dimension.
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    /// Actor hidden activation.
    pub fn activation(&self) -> Activation {
        self.actor.activation
    }

    /// Read-only access to actor layers (used by [`DeployPolicy`]).
    pub fn actor_layers(&self) -> &[LinearLayer] {
        &self.actor.layers
    }

    /// Current learnable log standard deviations.
    pub fn log_std(&self) -> &[f64] {
        &self.log_std
    }

    /// Total number of trainable scalar parameters across actor, `log_std`, and critic.
    pub fn param_count(&self) -> usize {
        self.actor.param_count() + self.log_std.len() + self.critic.param_count()
    }

    /// Computes the deterministic policy mean action for `obs`.
    pub fn forward_actor(&self, obs: &[f64]) -> PlaygroundResult<Vec<f64>> {
        if obs.len() != self.obs_dim {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "obs len {} != obs_dim {}",
                obs.len(),
                self.obs_dim
            )));
        }
        check_finite_slice("actor_obs", obs)?;
        Ok(self.actor.forward(obs))
    }

    /// Computes the scalar state value estimate `V(obs)`.
    pub fn forward_critic(&self, obs: &[f64]) -> PlaygroundResult<f64> {
        if obs.len() != self.obs_dim {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "obs len {} != obs_dim {}",
                obs.len(),
                self.obs_dim
            )));
        }
        check_finite_slice("critic_obs", obs)?;
        let out = self.critic.forward(obs);
        Ok(out[0])
    }

    /// Samples an action from the diagonal Gaussian policy and returns `(action, log_prob, value)`.
    pub fn sample_action(
        &self,
        obs: &[f64],
        rng: &mut SplitMix64,
    ) -> PlaygroundResult<(Vec<f64>, f64, f64)> {
        let mean = self.forward_actor(obs)?;
        let value = self.forward_critic(obs)?;
        let mut action = Vec::with_capacity(self.action_dim);
        let mut log_prob = 0.0;
        let half_log_tau = 0.5 * TAU.ln();
        for j in 0..self.action_dim {
            let ls = self.log_std[j].clamp(-5.0, 2.0);
            let std = ls.exp();
            let eps = rng.next_normal();
            let a = mean[j] + std * eps;
            action.push(a);
            log_prob += -0.5 * eps * eps - ls - half_log_tau;
        }
        Ok((action, log_prob, value))
    }

    /// Evaluates `(log_prob, entropy, value)` for a given `(obs, action)` pair.
    pub fn evaluate_action(
        &self,
        obs: &[f64],
        action: &[f64],
    ) -> PlaygroundResult<(f64, f64, f64)> {
        if action.len() != self.action_dim {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "action len {} != action_dim {}",
                action.len(),
                self.action_dim
            )));
        }
        check_finite_slice("eval_action", action)?;
        let mean = self.forward_actor(obs)?;
        let value = self.forward_critic(obs)?;
        let half_log_tau = 0.5 * TAU.ln();
        let mut log_prob = 0.0;
        let mut entropy = 0.0;
        for j in 0..self.action_dim {
            let ls = self.log_std[j].clamp(-5.0, 2.0);
            let std = ls.exp();
            let z = (action[j] - mean[j]) / std;
            log_prob += -0.5 * z * z - ls - half_log_tau;
            entropy += 0.5 + half_log_tau + ls;
        }
        Ok((log_prob, entropy, value))
    }

    fn flatten_params(&self) -> Vec<f64> {
        let mut params = Vec::with_capacity(self.param_count());
        for layer in &self.actor.layers {
            params.extend_from_slice(&layer.weights);
            params.extend_from_slice(&layer.bias);
        }
        params.extend_from_slice(&self.log_std);
        for layer in &self.critic.layers {
            params.extend_from_slice(&layer.weights);
            params.extend_from_slice(&layer.bias);
        }
        params
    }

    fn load_flat_params(&mut self, params: &[f64]) -> PlaygroundResult<()> {
        if params.len() != self.param_count() {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "flat params len {} != {}",
                params.len(),
                self.param_count()
            )));
        }
        check_finite_slice("flat_params", params)?;
        let mut cursor = 0;
        for layer in &mut self.actor.layers {
            let wl = layer.weights.len();
            layer.weights.copy_from_slice(&params[cursor..cursor + wl]);
            cursor += wl;
            let bl = layer.bias.len();
            layer.bias.copy_from_slice(&params[cursor..cursor + bl]);
            cursor += bl;
        }
        let ll = self.log_std.len();
        for (dst, &src) in self.log_std.iter_mut().zip(&params[cursor..cursor + ll]) {
            *dst = src.clamp(-5.0, 2.0);
        }
        cursor += ll;
        for layer in &mut self.critic.layers {
            let wl = layer.weights.len();
            layer.weights.copy_from_slice(&params[cursor..cursor + wl]);
            cursor += wl;
            let bl = layer.bias.len();
            layer.bias.copy_from_slice(&params[cursor..cursor + bl]);
            cursor += bl;
        }
        Ok(())
    }
}

/// Computes Generalized Advantage Estimation (GAE-Lambda) for a single trajectory.
///
/// Returns `(advantages, returns)` where `returns[t] = advantages[t] + values[t]`.
pub fn compute_gae(
    rewards: &[f64],
    values: &[f64],
    dones: &[bool],
    last_value: f64,
    gamma: f64,
    gae_lambda: f64,
) -> PlaygroundResult<(Vec<f64>, Vec<f64>)> {
    let t_len = rewards.len();
    if values.len() != t_len || dones.len() != t_len {
        return Err(PlaygroundError::DimensionMismatch(format!(
            "compute_gae lengths mismatch: rewards={}, values={}, dones={}",
            rewards.len(),
            values.len(),
            dones.len()
        )));
    }
    check_finite_slice("rewards", rewards)?;
    check_finite_slice("values", values)?;
    check_finite_scalar("last_value", last_value)?;
    check_finite_scalar("gamma", gamma)?;
    check_finite_scalar("gae_lambda", gae_lambda)?;
    if !(gamma > 0.0 && gamma <= 1.0) {
        return Err(PlaygroundError::InvalidConfig(format!(
            "gamma must be in (0, 1], got {gamma}"
        )));
    }
    if !(gae_lambda >= 0.0 && gae_lambda <= 1.0) {
        return Err(PlaygroundError::InvalidConfig(format!(
            "gae_lambda must be in [0, 1], got {gae_lambda}"
        )));
    }

    let mut advantages = vec![0.0; t_len];
    let mut returns = vec![0.0; t_len];
    let mut gae = 0.0;
    for t in (0..t_len).rev() {
        let non_terminal = if dones[t] { 0.0 } else { 1.0 };
        let next_val = if t + 1 < t_len {
            values[t + 1]
        } else {
            last_value
        };
        let delta = rewards[t] + gamma * next_val * non_terminal - values[t];
        gae = delta + gamma * gae_lambda * non_terminal * gae;
        advantages[t] = gae;
        returns[t] = gae + values[t];
    }
    Ok((advantages, returns))
}

/// On-policy rollout storage for `horizon` steps across `num_envs` parallel environments.
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutBuffer {
    /// Flattened observations `[horizon * num_envs][obs_dim]`.
    pub obs: Vec<Vec<f64>>,
    /// Flattened actions `[horizon * num_envs][action_dim]`.
    pub actions: Vec<Vec<f64>>,
    /// Old log probabilities `[horizon * num_envs]`.
    pub log_probs: Vec<f64>,
    /// Rewards `[horizon * num_envs]`.
    pub rewards: Vec<f64>,
    /// Done flags `[horizon * num_envs]`.
    pub dones: Vec<bool>,
    /// Old value predictions `[horizon * num_envs]`.
    pub values: Vec<f64>,
    /// Computed GAE advantages `[horizon * num_envs]`.
    pub advantages: Vec<f64>,
    /// Computed bootstrapped returns `[horizon * num_envs]`.
    pub returns: Vec<f64>,
    /// Rollout horizon `T`.
    pub horizon: usize,
    /// Number of parallel environments `N`.
    pub num_envs: usize,
}

impl RolloutBuffer {
    /// Total number of transitions stored (`horizon * num_envs`).
    pub fn len(&self) -> usize {
        self.obs.len()
    }

    /// True if the buffer contains zero transitions.
    pub fn is_empty(&self) -> bool {
        self.obs.is_empty()
    }
}

/// Decoupled weight-decay AdamW optimizer with global L2 gradient norm clipping.
#[derive(Debug, Clone, PartialEq)]
pub struct AdamW {
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    max_grad_norm: f64,
    step_count: u64,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl AdamW {
    /// Creates an AdamW optimizer for `param_count` scalar parameters.
    pub fn new(param_count: usize, config: &PpoConfig) -> PlaygroundResult<Self> {
        config.validate()?;
        if param_count == 0 {
            return Err(PlaygroundError::InvalidConfig(
                "AdamW param_count must be > 0".to_string(),
            ));
        }
        Ok(Self {
            lr: config.lr,
            beta1: config.adam_beta1,
            beta2: config.adam_beta2,
            eps: config.adam_eps,
            weight_decay: config.weight_decay,
            max_grad_norm: config.max_grad_norm,
            step_count: 0,
            m: vec![0.0; param_count],
            v: vec![0.0; param_count],
        })
    }

    /// Applies one AdamW update step to `params` using `grads` and returns the pre-clip gradient norm.
    pub fn step(&mut self, params: &mut [f64], grads: &mut [f64]) -> PlaygroundResult<f64> {
        if params.len() != self.m.len() || grads.len() != self.m.len() {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "AdamW::step len mismatch: params={}, grads={}, expected={}",
                params.len(),
                grads.len(),
                self.m.len()
            )));
        }
        check_finite_slice("adamw_params", params)?;
        check_finite_slice("adamw_grads", grads)?;

        let grad_norm = grads.iter().map(|&g| g * g).sum::<f64>().sqrt();
        if grad_norm > self.max_grad_norm && grad_norm > 0.0 {
            let scale = self.max_grad_norm / grad_norm;
            for g in grads.iter_mut() {
                *g *= scale;
            }
        }

        self.step_count = self.step_count.saturating_add(1);
        let t = self.step_count as i32;
        let bias_corr1 = 1.0 - self.beta1.powi(t);
        let bias_corr2 = 1.0 - self.beta2.powi(t);

        for i in 0..params.len() {
            let g = grads[i];
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let m_hat = self.m[i] / bias_corr1;
            let v_hat = self.v[i] / bias_corr2;
            let adam_term = m_hat / (v_hat.sqrt() + self.eps);
            params[i] -= self.lr * (adam_term + self.weight_decay * params[i]);
        }
        Ok(grad_norm)
    }
}

/// Summary statistics from a [`PpoTrainer::update`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PpoUpdateStats {
    /// Mean clipped surrogate policy loss.
    pub policy_loss: f64,
    /// Mean clipped value function loss.
    pub value_loss: f64,
    /// Mean policy entropy.
    pub entropy: f64,
    /// Approximate KL divergence between old and updated policy.
    pub approx_kl: f64,
    /// Fraction of transitions where the probability ratio was clipped.
    pub clip_fraction: f64,
    /// Mean pre-clip global gradient L2 norm.
    pub grad_norm: f64,
}

/// In-process batched PPO trainer.
pub struct PpoTrainer {
    config: PpoConfig,
    policy: MlpActorCritic,
    obs_rms: RunningMeanStd,
    optimizer: AdamW,
    rng: SplitMix64,
}

impl PpoTrainer {
    /// Creates a new PPO trainer for environments with `(obs_dim, action_dim)`.
    pub fn new(
        obs_dim: usize,
        action_dim: usize,
        config: PpoConfig,
        seed: u64,
    ) -> PlaygroundResult<Self> {
        config.validate()?;
        let policy = MlpActorCritic::new(
            obs_dim,
            action_dim,
            &config.hidden_sizes,
            config.activation,
            seed,
        )?;
        let obs_rms = RunningMeanStd::new(obs_dim)?;
        let optimizer = AdamW::new(policy.param_count(), &config)?;
        let rng = SplitMix64::new(seed ^ 0x517c_c1b7_2722_0a95);
        Ok(Self {
            config,
            policy,
            obs_rms,
            optimizer,
            rng,
        })
    }

    /// Read-only access to trainer hyperparameters.
    pub fn config(&self) -> &PpoConfig {
        &self.config
    }

    /// Read-only access to the actor-critic network.
    pub fn policy(&self) -> &MlpActorCritic {
        &self.policy
    }

    /// Read-only access to observation normalization statistics.
    pub fn obs_rms(&self) -> &RunningMeanStd {
        &self.obs_rms
    }

    /// Collects a rollout of `horizon` steps across all environments in `vec_env`.
    pub fn collect_rollout<E: PlaygroundEnv>(
        &mut self,
        vec_env: &mut VecEnv<E>,
        current_obs: &mut Vec<Vec<f64>>,
        horizon: usize,
    ) -> PlaygroundResult<RolloutBuffer> {
        let num_envs = vec_env.num_envs();
        if horizon == 0 {
            return Err(PlaygroundError::InvalidConfig(
                "rollout horizon must be > 0".to_string(),
            ));
        }
        if current_obs.len() != num_envs {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "current_obs len {} != num_envs {num_envs}",
                current_obs.len()
            )));
        }

        let total = horizon * num_envs;
        let mut obs_buf = Vec::with_capacity(total);
        let mut actions_buf = Vec::with_capacity(total);
        let mut log_probs_buf = Vec::with_capacity(total);
        let mut rewards_buf = Vec::with_capacity(total);
        let mut dones_buf = Vec::with_capacity(total);
        let mut values_buf = Vec::with_capacity(total);

        for _ in 0..horizon {
            if self.config.normalize_obs {
                self.obs_rms.update_batch(current_obs)?;
            }
            let mut step_actions = Vec::with_capacity(num_envs);
            let mut step_norm_obs = Vec::with_capacity(num_envs);
            let mut step_log_probs = Vec::with_capacity(num_envs);
            let mut step_values = Vec::with_capacity(num_envs);

            for raw_obs in current_obs.iter() {
                let norm_obs = if self.config.normalize_obs {
                    self.obs_rms.normalize(raw_obs)?
                } else {
                    raw_obs.clone()
                };
                let (act, lp, val) = self.policy.sample_action(&norm_obs, &mut self.rng)?;
                step_norm_obs.push(norm_obs);
                step_actions.push(act);
                step_log_probs.push(lp);
                step_values.push(val);
            }

            let batch = vec_env.step(&step_actions)?;
            for i in 0..num_envs {
                obs_buf.push(step_norm_obs[i].clone());
                actions_buf.push(step_actions[i].clone());
                log_probs_buf.push(step_log_probs[i]);
                rewards_buf.push(batch.rewards[i]);
                dones_buf.push(batch.dones[i]);
                values_buf.push(step_values[i]);
            }
            *current_obs = batch.obs;
        }

        let mut advantages = vec![0.0; total];
        let mut returns = vec![0.0; total];
        for env_idx in 0..num_envs {
            let last_norm = if self.config.normalize_obs {
                self.obs_rms.normalize(&current_obs[env_idx])?
            } else {
                current_obs[env_idx].clone()
            };
            let last_val = self.policy.forward_critic(&last_norm)?;
            let mut r_seq = Vec::with_capacity(horizon);
            let mut v_seq = Vec::with_capacity(horizon);
            let mut d_seq = Vec::with_capacity(horizon);
            for t in 0..horizon {
                let idx = t * num_envs + env_idx;
                r_seq.push(rewards_buf[idx]);
                v_seq.push(values_buf[idx]);
                d_seq.push(dones_buf[idx]);
            }
            let (adv_seq, ret_seq) = compute_gae(
                &r_seq,
                &v_seq,
                &d_seq,
                last_val,
                self.config.gamma,
                self.config.gae_lambda,
            )?;
            for t in 0..horizon {
                let idx = t * num_envs + env_idx;
                advantages[idx] = adv_seq[t];
                returns[idx] = ret_seq[t];
            }
        }

        Ok(RolloutBuffer {
            obs: obs_buf,
            actions: actions_buf,
            log_probs: log_probs_buf,
            rewards: rewards_buf,
            dones: dones_buf,
            values: values_buf,
            advantages,
            returns,
            horizon,
            num_envs,
        })
    }

    /// Runs `update_epochs` of minibatch clipped PPO updates on `buffer`.
    pub fn update(&mut self, buffer: &RolloutBuffer) -> PlaygroundResult<PpoUpdateStats> {
        let total = buffer.len();
        if total == 0 {
            return Err(PlaygroundError::InvalidConfig(
                "cannot run PPO update on empty RolloutBuffer".to_string(),
            ));
        }
        let num_minibatches = self.config.minibatches.min(total);
        let mb_size = total.div_ceil(num_minibatches);
        let mut indices: Vec<usize> = (0..total).collect();
        let mut acc = PpoUpdateStats {
            policy_loss: 0.0,
            value_loss: 0.0,
            entropy: 0.0,
            approx_kl: 0.0,
            clip_fraction: 0.0,
            grad_norm: 0.0,
        };
        let mut update_steps = 0_usize;

        for _ in 0..self.config.update_epochs {
            self.rng.shuffle(&mut indices);
            for chunk in indices.chunks(mb_size) {
                if chunk.is_empty() {
                    continue;
                }
                let mb = self.update_minibatch(buffer, chunk)?;
                acc.policy_loss += mb.policy_loss;
                acc.value_loss += mb.value_loss;
                acc.entropy += mb.entropy;
                acc.approx_kl += mb.approx_kl;
                acc.clip_fraction += mb.clip_fraction;
                acc.grad_norm += mb.grad_norm;
                update_steps += 1;
            }
        }

        let denom = (update_steps.max(1)) as f64;
        Ok(PpoUpdateStats {
            policy_loss: acc.policy_loss / denom,
            value_loss: acc.value_loss / denom,
            entropy: acc.entropy / denom,
            approx_kl: acc.approx_kl / denom,
            clip_fraction: acc.clip_fraction / denom,
            grad_norm: acc.grad_norm / denom,
        })
    }

    fn update_minibatch(
        &mut self,
        buffer: &RolloutBuffer,
        chunk: &[usize],
    ) -> PlaygroundResult<PpoUpdateStats> {
        let inv_mb = 1.0 / (chunk.len() as f64);
        let (adv_mean, adv_std) =
            compute_advantage_stats(buffer, chunk, self.config.normalize_advantages);
        let mut grads = vec![0.0; self.policy.param_count()];
        let mut stats = PpoUpdateStats {
            policy_loss: 0.0,
            value_loss: 0.0,
            entropy: 0.0,
            approx_kl: 0.0,
            clip_fraction: 0.0,
            grad_norm: 0.0,
        };

        for &idx in chunk {
            let adv = (buffer.advantages[idx] - adv_mean) / adv_std;
            let sample = self.accumulate_sample_grad(buffer, idx, adv, inv_mb, &mut grads);
            stats.policy_loss += sample.policy_loss * inv_mb;
            stats.value_loss += sample.value_loss * inv_mb;
            stats.entropy += sample.entropy * inv_mb;
            stats.approx_kl += sample.approx_kl * inv_mb;
            stats.clip_fraction += sample.clip_fraction * inv_mb;
        }

        let mut flat = self.policy.flatten_params();
        stats.grad_norm = self.optimizer.step(&mut flat, &mut grads)?;
        self.policy.load_flat_params(&flat)?;
        Ok(stats)
    }

    fn accumulate_sample_grad(
        &self,
        buffer: &RolloutBuffer,
        idx: usize,
        adv: f64,
        inv_mb: f64,
        grads: &mut [f64],
    ) -> PpoUpdateStats {
        let obs = &buffer.obs[idx];
        let act = &buffer.actions[idx];
        let old_lp = buffer.log_probs[idx];
        let old_val = buffer.values[idx];
        let ret = buffer.returns[idx];
        let actor_param_count = self.policy.actor.param_count();
        let critic_offset = actor_param_count + self.policy.action_dim;
        let half_log_tau = 0.5 * TAU.ln();

        let (mean, actor_in, actor_pre) = self.policy.actor.forward_with_cache(obs);
        let (val_vec, critic_in, critic_pre) = self.policy.critic.forward_with_cache(obs);
        let v_pred = val_vec[0];

        let mut new_lp = 0.0;
        let mut entropy = 0.0;
        let mut z_vec = Vec::with_capacity(self.policy.action_dim);
        let mut std_vec = Vec::with_capacity(self.policy.action_dim);
        for j in 0..self.policy.action_dim {
            let ls = self.policy.log_std[j].clamp(-5.0, 2.0);
            let std = ls.exp();
            let z = (act[j] - mean[j]) / std;
            new_lp += -0.5 * z * z - ls - half_log_tau;
            entropy += 0.5 + half_log_tau + ls;
            z_vec.push(z);
            std_vec.push(std);
        }

        let log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0);
        let ratio = log_ratio.exp();
        let clipped_ratio = ratio.clamp(1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps);
        let surr1 = ratio * adv;
        let surr2 = clipped_ratio * adv;
        let policy_loss = -surr1.min(surr2);
        let d_loss_d_lp = if surr1 <= surr2 { -ratio * adv } else { 0.0 };
        let clipped = if (ratio - 1.0).abs() > self.config.clip_eps {
            1.0
        } else {
            0.0
        };

        let (value_loss, d_vloss_d_v) =
            clipped_value_loss(v_pred, old_val, ret, self.config.value_clip_eps);

        let mut d_actor_out = Vec::with_capacity(self.policy.action_dim);
        for j in 0..self.policy.action_dim {
            d_actor_out.push(inv_mb * d_loss_d_lp * (z_vec[j] / std_vec[j]));
            let d_lp_d_ls = z_vec[j] * z_vec[j] - 1.0;
            grads[actor_param_count + j] +=
                inv_mb * (d_loss_d_lp * d_lp_d_ls - self.config.entropy_coef);
        }
        self.policy.actor.backward_accumulate(
            &d_actor_out,
            &actor_in,
            &actor_pre,
            &mut grads[0..actor_param_count],
        );

        let d_critic_out = [inv_mb * self.config.value_coef * d_vloss_d_v];
        self.policy.critic.backward_accumulate(
            &d_critic_out,
            &critic_in,
            &critic_pre,
            &mut grads[critic_offset..],
        );

        PpoUpdateStats {
            policy_loss,
            value_loss,
            entropy,
            approx_kl: (ratio - 1.0) - log_ratio,
            clip_fraction: clipped,
            grad_norm: 0.0,
        }
    }

    /// Collects a rollout of `horizon` steps and performs one PPO update iteration.
    pub fn train_iteration<E: PlaygroundEnv>(
        &mut self,
        vec_env: &mut VecEnv<E>,
        current_obs: &mut Vec<Vec<f64>>,
        horizon: usize,
    ) -> PlaygroundResult<PpoUpdateStats> {
        let buffer = self.collect_rollout(vec_env, current_obs, horizon)?;
        self.update(&buffer)
    }

    /// Exports the trained actor network + observation statistics to a [`DeployPolicy`].
    pub fn export_deploy_policy(&self) -> PlaygroundResult<DeployPolicy> {
        let rms = if self.config.normalize_obs {
            Some(&self.obs_rms)
        } else {
            None
        };
        DeployPolicy::from_actor_critic(&self.policy, rms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dm_control::PendulumEnv;

    #[test]
    fn config_validation_rejects_invalid_hyperparams() {
        let mut cfg = PpoConfig::default();
        assert!(cfg.validate().is_ok());

        cfg.gamma = 0.0;
        assert!(matches!(
            cfg.validate(),
            Err(PlaygroundError::InvalidConfig(_))
        ));
        cfg.gamma = 1.01;
        assert!(matches!(
            cfg.validate(),
            Err(PlaygroundError::InvalidConfig(_))
        ));

        cfg = PpoConfig::default();
        cfg.gae_lambda = -0.1;
        assert!(matches!(
            cfg.validate(),
            Err(PlaygroundError::InvalidConfig(_))
        ));

        cfg = PpoConfig::default();
        cfg.clip_eps = 0.0;
        assert!(matches!(
            cfg.validate(),
            Err(PlaygroundError::InvalidConfig(_))
        ));

        cfg = PpoConfig::default();
        cfg.lr = f64::NAN;
        assert!(matches!(cfg.validate(), Err(PlaygroundError::NonFinite(_))));

        cfg = PpoConfig::default();
        cfg.minibatches = 0;
        assert!(matches!(
            cfg.validate(),
            Err(PlaygroundError::InvalidConfig(_))
        ));
    }

    #[test]
    fn compute_gae_matches_td0_and_monte_carlo_identities() {
        let rewards = vec![1.0, 2.0, 3.0];
        let values = vec![0.5, 0.5, 0.5];
        let dones = vec![false, false, false];
        let last_value = 1.0;
        let gamma = 0.9;

        // lambda = 0 => exact 1-step TD error
        let (adv0, ret0) =
            compute_gae(&rewards, &values, &dones, last_value, gamma, 0.0).expect("gae lambda=0");
        assert!((adv0[0] - (1.0 + 0.9 * 0.5 - 0.5)).abs() < 1e-12);
        assert!((adv0[1] - (2.0 + 0.9 * 0.5 - 0.5)).abs() < 1e-12);
        assert!((adv0[2] - (3.0 + 0.9 * 1.0 - 0.5)).abs() < 1e-12);
        for i in 0..3 {
            assert!((ret0[i] - (adv0[i] + values[i])).abs() < 1e-12);
        }

        // lambda = 1 => exact discounted Monte Carlo return with bootstrap
        let (_, ret1) =
            compute_gae(&rewards, &values, &dones, last_value, gamma, 1.0).expect("gae lambda=1");
        let expected_r2 = 3.0 + 0.9 * 1.0;
        let expected_r1 = 2.0 + 0.9 * expected_r2;
        let expected_r0 = 1.0 + 0.9 * expected_r1;
        assert!((ret1[0] - expected_r0).abs() < 1e-12);
        assert!((ret1[1] - expected_r1).abs() < 1e-12);
        assert!((ret1[2] - expected_r2).abs() < 1e-12);
    }

    #[test]
    fn compute_gae_resets_across_episode_boundary() {
        let rewards = vec![1.0, 10.0];
        let values = vec![0.0, 0.0];
        let dones = vec![true, false];
        let (adv, ret) = compute_gae(&rewards, &values, &dones, 0.0, 0.99, 0.95).expect("gae");
        assert!((adv[0] - 1.0).abs() < 1e-12);
        assert!((ret[0] - 1.0).abs() < 1e-12);
        assert!((adv[1] - 10.0).abs() < 1e-12);
    }

    #[test]
    fn running_mean_std_tracks_mean_and_variance() {
        let mut rms = RunningMeanStd::new(2).expect("rms");
        for _ in 0..100 {
            rms.update(&[2.0, -4.0]).expect("update");
            rms.update(&[4.0, -2.0]).expect("update");
        }
        assert!((rms.mean()[0] - 3.0).abs() < 0.05);
        assert!((rms.mean()[1] + 3.0).abs() < 0.05);
        let stds = rms.std();
        assert!((stds[0] - 1.0).abs() < 0.1);
        assert!((stds[1] - 1.0).abs() < 0.1);
    }

    #[test]
    fn ppo_trainer_runs_rollout_and_update_on_pendulum() {
        let envs = vec![
            PendulumEnv::new().expect("e0"),
            PendulumEnv::new().expect("e1"),
        ];
        let mut vec_env = VecEnv::new(envs, 7).expect("vec_env");
        let mut obs = vec_env.reset_all().expect("reset");

        let cfg = PpoConfig {
            hidden_sizes: vec![16, 16],
            update_epochs: 2,
            minibatches: 2,
            ..PpoConfig::default()
        };
        let mut trainer =
            PpoTrainer::new(vec_env.obs_dim(), vec_env.action_dim(), cfg, 42).expect("trainer");
        let stats = trainer
            .train_iteration(&mut vec_env, &mut obs, 8)
            .expect("train_iteration");
        assert!(stats.policy_loss.is_finite());
        assert!(stats.value_loss.is_finite());
        assert!(stats.entropy.is_finite());
        assert!(stats.grad_norm.is_finite());
    }
}
