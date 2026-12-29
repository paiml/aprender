//! Zero-allocation-friendly deterministic policy deployment and JSON/APR export.

use serde::{Deserialize, Serialize};

use crate::error::{check_finite_slice, PlaygroundError, PlaygroundResult};
use crate::ppo::{Activation, MlpActorCritic, RunningMeanStd};

/// Format version for serialized [`DeployPolicy`] payloads.
pub const DEPLOY_POLICY_FORMAT_VERSION: u32 = 1;

const STACK_SCRATCH_CAP: usize = 256;

/// Serializable dense affine layer with optional post-activation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenseLayer {
    /// Input width.
    pub in_dim: usize,
    /// Output width.
    pub out_dim: usize,
    /// Row-major weight matrix `[out_dim * in_dim]`.
    pub weights: Vec<f64>,
    /// Bias vector `[out_dim]`.
    pub bias: Vec<f64>,
    /// Optional hidden activation (`None` for the linear action head).
    pub activation: Option<Activation>,
}

/// Self-contained deterministic inference policy exported from [`MlpActorCritic`] and [`RunningMeanStd`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeployPolicy {
    /// Schema format version.
    pub format_version: u32,
    /// Expected observation dimension.
    pub obs_dim: usize,
    /// Output action dimension.
    pub action_dim: usize,
    /// Observation normalization mean (`obs_dim`).
    pub obs_mean: Vec<f64>,
    /// Observation normalization standard deviation (`obs_dim`, strictly positive).
    pub obs_std: Vec<f64>,
    /// Ordered sequence of dense layers.
    pub layers: Vec<DenseLayer>,
}

impl DeployPolicy {
    /// Exports a deterministic [`DeployPolicy`] from a trained [`MlpActorCritic`] and optional
    /// [`RunningMeanStd`] observation normalizer.
    pub fn from_actor_critic(
        policy: &MlpActorCritic,
        obs_rms: Option<&RunningMeanStd>,
    ) -> PlaygroundResult<Self> {
        let obs_dim = policy.obs_dim();
        let action_dim = policy.action_dim();
        let (obs_mean, obs_std) = match obs_rms {
            Some(rms) => {
                if rms.dim() != obs_dim {
                    return Err(PlaygroundError::DimensionMismatch(format!(
                        "obs_rms dim {} != policy obs_dim {obs_dim}",
                        rms.dim()
                    )));
                }
                (rms.mean().to_vec(), rms.std())
            }
            None => (vec![0.0; obs_dim], vec![1.0; obs_dim]),
        };

        let actor_layers = policy.actor_layers();
        let last = actor_layers.len().saturating_sub(1);
        let mut layers = Vec::with_capacity(actor_layers.len());
        for (idx, layer) in actor_layers.iter().enumerate() {
            layers.push(DenseLayer {
                in_dim: layer.in_dim,
                out_dim: layer.out_dim,
                weights: layer.weights.clone(),
                bias: layer.bias.clone(),
                activation: if idx < last {
                    Some(policy.activation())
                } else {
                    None
                },
            });
        }

        let deploy = Self {
            format_version: DEPLOY_POLICY_FORMAT_VERSION,
            obs_dim,
            action_dim,
            obs_mean,
            obs_std,
            layers,
        };
        deploy.validate()?;
        Ok(deploy)
    }

    /// Validates schema version, dimensions, layer chaining, and finiteness of all weights.
    pub fn validate(&self) -> PlaygroundResult<()> {
        if self.format_version != DEPLOY_POLICY_FORMAT_VERSION {
            return Err(PlaygroundError::InvalidConfig(format!(
                "unsupported DeployPolicy format_version {}",
                self.format_version
            )));
        }
        if self.obs_dim == 0 || self.action_dim == 0 {
            return Err(PlaygroundError::InvalidConfig(
                "obs_dim and action_dim must be > 0".to_string(),
            ));
        }
        self.validate_obs_stats()?;
        self.validate_layers()
    }

    fn validate_obs_stats(&self) -> PlaygroundResult<()> {
        if self.obs_mean.len() != self.obs_dim || self.obs_std.len() != self.obs_dim {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "obs_mean ({}) / obs_std ({}) must match obs_dim ({})",
                self.obs_mean.len(),
                self.obs_std.len(),
                self.obs_dim
            )));
        }
        check_finite_slice("obs_mean", &self.obs_mean)?;
        check_finite_slice("obs_std", &self.obs_std)?;
        if let Some((idx, &s)) = self.obs_std.iter().enumerate().find(|(_, &s)| s <= 0.0) {
            return Err(PlaygroundError::InvalidConfig(format!(
                "obs_std[{idx}] must be > 0, got {s}"
            )));
        }
        Ok(())
    }

    fn validate_layers(&self) -> PlaygroundResult<()> {
        if self.layers.is_empty() {
            return Err(PlaygroundError::InvalidConfig(
                "DeployPolicy must contain at least one layer".to_string(),
            ));
        }
        let mut expected_in = self.obs_dim;
        for (idx, layer) in self.layers.iter().enumerate() {
            validate_dense_layer(idx, layer, expected_in)?;
            expected_in = layer.out_dim;
        }
        if expected_in != self.action_dim {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "final layer out_dim {expected_in} != action_dim {}",
                self.action_dim
            )));
        }
        Ok(())
    }

    /// Maximum intermediate buffer width required for scratch-based inference.
    pub fn max_width(&self) -> usize {
        self.layers
            .iter()
            .fold(self.obs_dim.max(self.action_dim), |acc, l| {
                acc.max(l.in_dim).max(l.out_dim)
            })
    }

    /// Deterministic inference using caller-provided scratch buffers (zero heap allocation).
    pub fn act_deterministic_with_scratch(
        &self,
        obs: &[f64],
        out: &mut [f64],
        buf_a: &mut [f64],
        buf_b: &mut [f64],
    ) -> PlaygroundResult<()> {
        if obs.len() != self.obs_dim {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "obs len {} != obs_dim {}",
                obs.len(),
                self.obs_dim
            )));
        }
        if out.len() != self.action_dim {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "out len {} != action_dim {}",
                out.len(),
                self.action_dim
            )));
        }
        let req = self.max_width();
        if buf_a.len() < req || buf_b.len() < req {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "scratch buffers ({}, {}) must each be >= {req}",
                buf_a.len(),
                buf_b.len()
            )));
        }
        check_finite_slice("deploy_obs", obs)?;

        for i in 0..self.obs_dim {
            buf_a[i] = ((obs[i] - self.obs_mean[i]) / self.obs_std[i]).clamp(-10.0, 10.0);
        }

        let mut use_a_as_src = true;
        for layer in &self.layers {
            let (src, dst) = if use_a_as_src {
                (&buf_a[..layer.in_dim], &mut buf_b[..layer.out_dim])
            } else {
                (&buf_b[..layer.in_dim], &mut buf_a[..layer.out_dim])
            };
            for row in 0..layer.out_dim {
                let row_start = row * layer.in_dim;
                let mut acc = layer.bias[row];
                for col in 0..layer.in_dim {
                    acc += layer.weights[row_start + col] * src[col];
                }
                dst[row] = match layer.activation {
                    Some(act) => act.apply(acc),
                    None => acc,
                };
            }
            use_a_as_src = !use_a_as_src;
        }

        let final_buf = if use_a_as_src {
            &buf_a[..self.action_dim]
        } else {
            &buf_b[..self.action_dim]
        };
        check_finite_slice("deploy_action", final_buf)?;
        out.copy_from_slice(final_buf);
        Ok(())
    }

    /// Deterministic inference into `out`. Uses stack scratch buffers (zero heap allocation)
    /// whenever `max_width() <= 256`, falling back to heap scratch only for wider networks.
    pub fn act_deterministic(&self, obs: &[f64], out: &mut [f64]) -> PlaygroundResult<()> {
        let width = self.max_width();
        if width <= STACK_SCRATCH_CAP {
            let mut buf_a = [0.0_f64; STACK_SCRATCH_CAP];
            let mut buf_b = [0.0_f64; STACK_SCRATCH_CAP];
            self.act_deterministic_with_scratch(obs, out, &mut buf_a[..width], &mut buf_b[..width])
        } else {
            let mut buf_a = vec![0.0_f64; width];
            let mut buf_b = vec![0.0_f64; width];
            self.act_deterministic_with_scratch(obs, out, &mut buf_a, &mut buf_b)
        }
    }

    /// Serializes this policy to canonical JSON for `.apr`/JSON policy export.
    pub fn to_json(&self) -> PlaygroundResult<String> {
        self.validate()?;
        serde_json::to_string_pretty(self)
            .map_err(|e| PlaygroundError::InvalidConfig(format!("serialize policy: {e}")))
    }

    /// Deserializes and validates a [`DeployPolicy`] from JSON.
    pub fn from_json(json: &str) -> PlaygroundResult<Self> {
        let policy: Self = serde_json::from_str(json)
            .map_err(|e| PlaygroundError::InvalidConfig(format!("deserialize policy: {e}")))?;
        policy.validate()?;
        Ok(policy)
    }
}

fn validate_dense_layer(
    idx: usize,
    layer: &DenseLayer,
    expected_in: usize,
) -> PlaygroundResult<()> {
    if layer.in_dim != expected_in || layer.out_dim == 0 {
        return Err(PlaygroundError::DimensionMismatch(format!(
            "layer[{idx}] dims ({}, {}) invalid for expected input {expected_in}",
            layer.in_dim, layer.out_dim
        )));
    }
    if layer.weights.len() != layer.in_dim * layer.out_dim {
        return Err(PlaygroundError::DimensionMismatch(format!(
            "layer[{idx}] weights len {} != {}",
            layer.weights.len(),
            layer.in_dim * layer.out_dim
        )));
    }
    if layer.bias.len() != layer.out_dim {
        return Err(PlaygroundError::DimensionMismatch(format!(
            "layer[{idx}] bias len {} != {}",
            layer.bias.len(),
            layer.out_dim
        )));
    }
    check_finite_slice("layer_weights", &layer.weights)?;
    check_finite_slice("layer_bias", &layer.bias)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ppo::{MlpActorCritic, RunningMeanStd};

    #[test]
    fn deploy_policy_matches_actor_critic_and_roundtrips_json() {
        let ac = MlpActorCritic::new(5, 2, &[16, 16], Activation::Tanh, 11).expect("ac");
        let mut rms = RunningMeanStd::new(5).expect("rms");
        rms.update(&[1.0, -2.0, 0.5, 3.0, -1.0]).expect("u1");
        rms.update(&[2.0, -1.0, 0.0, 1.0, 0.0]).expect("u2");

        let deploy = DeployPolicy::from_actor_critic(&ac, Some(&rms)).expect("deploy");
        let obs = [0.5, -0.5, 0.2, 1.5, -0.3];
        let norm = rms.normalize(&obs).expect("norm");
        let expected = ac.forward_actor(&norm).expect("forward");

        let mut actual = [0.0; 2];
        deploy.act_deterministic(&obs, &mut actual).expect("act");
        for i in 0..2 {
            assert!((actual[i] - expected[i]).abs() < 1e-12);
        }

        let json = deploy.to_json().expect("to_json");
        let loaded = DeployPolicy::from_json(&json).expect("from_json");
        assert_eq!(loaded.format_version, deploy.format_version);
        assert_eq!(loaded.obs_dim, deploy.obs_dim);
        assert_eq!(loaded.action_dim, deploy.action_dim);
        assert_eq!(loaded.layers.len(), deploy.layers.len());
        for (a, b) in loaded.obs_mean.iter().zip(&deploy.obs_mean) {
            assert!((a - b).abs() < 1e-14);
        }
        for (a, b) in loaded.obs_std.iter().zip(&deploy.obs_std) {
            assert!((a - b).abs() < 1e-14);
        }
        for (la, lb) in loaded.layers.iter().zip(&deploy.layers) {
            assert_eq!(
                (la.in_dim, la.out_dim, la.activation),
                (lb.in_dim, lb.out_dim, lb.activation)
            );
            for (a, b) in la.weights.iter().zip(&lb.weights) {
                assert!((a - b).abs() < 1e-14);
            }
            for (a, b) in la.bias.iter().zip(&lb.bias) {
                assert!((a - b).abs() < 1e-14);
            }
        }
        let mut actual2 = [0.0; 2];
        loaded.act_deterministic(&obs, &mut actual2).expect("act2");
        for i in 0..2 {
            assert!((actual[i] - actual2[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn deploy_policy_rejects_bad_dimensions_and_nan() {
        let ac = MlpActorCritic::new(3, 1, &[8], Activation::Relu, 5).expect("ac");
        let deploy = DeployPolicy::from_actor_critic(&ac, None).expect("deploy");
        let mut out = [0.0; 1];
        assert!(matches!(
            deploy.act_deterministic(&[0.0, 0.0], &mut out),
            Err(PlaygroundError::DimensionMismatch(_))
        ));
        assert!(matches!(
            deploy.act_deterministic(&[0.0, f64::NAN, 0.0], &mut out),
            Err(PlaygroundError::NonFinite(_))
        ));
    }
}
