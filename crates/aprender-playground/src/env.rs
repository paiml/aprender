//! Environment trait, deterministic PRNG, and batched vectorized environment runner.

use aprender_physics::{PhysicsModel, PhysicsState};

use crate::error::{check_finite_slice, PlaygroundError, PlaygroundResult};

/// Deterministic SplitMix64 pseudo-random number generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new generator seeded with `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next uniformly distributed `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generates a uniform `f64` in `[lo, hi)`.
    pub fn next_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// Generates a standard normal `N(0, 1)` sample via Box-Muller transform.
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Performs an in-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Auxiliary diagnostics returned with each environment step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepInfo {
    /// Number of steps taken in the current episode.
    pub step_count: usize,
    /// Current physics simulation time in seconds.
    pub sim_time: f64,
    /// Kinetic energy of the system.
    pub kinetic_energy: f64,
    /// Potential energy of the system.
    pub potential_energy: f64,
    /// Number of active contacts.
    pub contact_count: usize,
    /// Cumulative undiscounted return in the current episode.
    pub episode_return: f64,
}

/// Output of a single [`PlaygroundEnv::step`] call.
#[derive(Debug, Clone, PartialEq)]
pub struct StepOutput {
    /// Observation vector of length `obs_dim()`.
    pub obs: Vec<f64>,
    /// Scalar reward for this transition.
    pub reward: f64,
    /// True if the episode reached a terminal failure/success state.
    pub terminated: bool,
    /// True if the episode hit `max_steps()` time limit.
    pub truncated: bool,
    /// Step diagnostics.
    pub info: StepInfo,
}

/// Core reinforcement learning environment interface backed by `aprender-physics`.
pub trait PlaygroundEnv: Send {
    /// Canonical environment name.
    fn name(&self) -> &str;
    /// Dimensionality of the observation vector.
    fn obs_dim(&self) -> usize;
    /// Dimensionality of the continuous action vector.
    fn action_dim(&self) -> usize;
    /// Maximum number of steps before truncation.
    fn max_steps(&self) -> usize;
    /// Resets the environment deterministically with `seed` and returns the initial observation.
    fn reset(&mut self, seed: u64) -> PlaygroundResult<Vec<f64>>;
    /// Advances the environment by one control step with `action`.
    fn step(&mut self, action: &[f64]) -> PlaygroundResult<StepOutput>;
    /// Read-only access to the underlying `PhysicsModel`.
    fn model(&self) -> &PhysicsModel;
    /// Read-only access to the current `PhysicsState`.
    fn state(&self) -> &PhysicsState;
}

/// Batched step output from [`VecEnv::step`].
#[derive(Debug, Clone, PartialEq)]
pub struct VecBatchStep {
    /// Next observations for each environment (auto-reset observations where done).
    pub obs: Vec<Vec<f64>>,
    /// Rewards for each environment.
    pub rewards: Vec<f64>,
    /// True when `terminated || truncated` for that environment.
    pub dones: Vec<bool>,
    /// True when the episode hit `max_steps()` truncation.
    pub truncated: Vec<bool>,
}

/// Synchronous batched environment wrapper with deterministic per-env SplitMix64 seeding
/// and automatic episode reset on `terminated || truncated`.
pub struct VecEnv<E: PlaygroundEnv> {
    envs: Vec<E>,
    obs_dim: usize,
    action_dim: usize,
    seed_rng: SplitMix64,
    env_seeds: Vec<u64>,
    episode_counts: Vec<u64>,
}

impl<E: PlaygroundEnv> VecEnv<E> {
    /// Creates a batched environment from `envs` using `base_seed` for deterministic seeding.
    pub fn new(envs: Vec<E>, base_seed: u64) -> PlaygroundResult<Self> {
        if envs.is_empty() {
            return Err(PlaygroundError::InvalidConfig(
                "VecEnv requires at least one environment".to_string(),
            ));
        }
        let obs_dim = envs[0].obs_dim();
        let action_dim = envs[0].action_dim();
        for (idx, env) in envs.iter().enumerate().skip(1) {
            if env.obs_dim() != obs_dim || env.action_dim() != action_dim {
                return Err(PlaygroundError::DimensionMismatch(format!(
                    "env[{idx}] dims ({}, {}) != env[0] dims ({obs_dim}, {action_dim})",
                    env.obs_dim(),
                    env.action_dim()
                )));
            }
        }
        let mut seed_rng = SplitMix64::new(base_seed);
        let mut env_seeds = Vec::with_capacity(envs.len());
        for _ in 0..envs.len() {
            env_seeds.push(seed_rng.next_u64());
        }
        let episode_counts = vec![0; envs.len()];
        Ok(Self {
            envs,
            obs_dim,
            action_dim,
            seed_rng,
            env_seeds,
            episode_counts,
        })
    }

    /// Number of parallel environments in the batch.
    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Shared observation dimension.
    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    /// Shared action dimension.
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    /// Completed episode counts per environment.
    pub fn episode_counts(&self) -> &[u64] {
        &self.episode_counts
    }

    /// Read-only access to the underlying environments.
    pub fn envs(&self) -> &[E] {
        &self.envs
    }

    /// Mutable access to the underlying environments.
    pub fn envs_mut(&mut self) -> &mut [E] {
        &mut self.envs
    }

    /// Resets all environments deterministically with their assigned seeds.
    pub fn reset_all(&mut self) -> PlaygroundResult<Vec<Vec<f64>>> {
        let mut obs = Vec::with_capacity(self.envs.len());
        for (env, &seed) in self.envs.iter_mut().zip(&self.env_seeds) {
            let o = env.reset(seed)?;
            if o.len() != self.obs_dim {
                return Err(PlaygroundError::DimensionMismatch(format!(
                    "reset obs len {} != expected {}",
                    o.len(),
                    self.obs_dim
                )));
            }
            check_finite_slice("reset_obs", &o)?;
            obs.push(o);
        }
        Ok(obs)
    }

    /// Steps every environment in the batch and auto-resets any environment that finished.
    pub fn step(&mut self, actions: &[Vec<f64>]) -> PlaygroundResult<VecBatchStep> {
        if actions.len() != self.envs.len() {
            return Err(PlaygroundError::DimensionMismatch(format!(
                "actions batch len {} != num_envs {}",
                actions.len(),
                self.envs.len()
            )));
        }
        let n = self.envs.len();
        let mut obs = Vec::with_capacity(n);
        let mut rewards = Vec::with_capacity(n);
        let mut dones = Vec::with_capacity(n);
        let mut truncated = Vec::with_capacity(n);

        for idx in 0..n {
            let act = &actions[idx];
            if act.len() != self.action_dim {
                return Err(PlaygroundError::DimensionMismatch(format!(
                    "action[{idx}] len {} != action_dim {}",
                    act.len(),
                    self.action_dim
                )));
            }
            check_finite_slice("action", act)?;

            let out = self.envs[idx].step(act)?;
            if !out.reward.is_finite() {
                return Err(PlaygroundError::NonFinite(format!(
                    "env[{idx}] produced non-finite reward {}",
                    out.reward
                )));
            }
            let done = out.terminated || out.truncated;
            let next_obs = if done {
                self.episode_counts[idx] = self.episode_counts[idx].saturating_add(1);
                let next_seed = self.seed_rng.next_u64();
                self.env_seeds[idx] = next_seed;
                self.envs[idx].reset(next_seed)?
            } else {
                out.obs
            };
            if next_obs.len() != self.obs_dim {
                return Err(PlaygroundError::DimensionMismatch(format!(
                    "env[{idx}] obs len {} != expected {}",
                    next_obs.len(),
                    self.obs_dim
                )));
            }
            check_finite_slice("step_obs", &next_obs)?;
            obs.push(next_obs);
            rewards.push(out.reward);
            dones.push(done);
            truncated.push(out.truncated);
        }

        Ok(VecBatchStep {
            obs,
            rewards,
            dones,
            truncated,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dm_control::PendulumEnv;

    #[test]
    fn splitmix64_is_deterministic_and_in_range() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..64 {
            assert_eq!(a.next_u64(), b.next_u64());
            let u = a.next_f64();
            let v = b.next_f64();
            assert_eq!(u, v);
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn vec_env_rejects_empty_list() {
        let res = VecEnv::<PendulumEnv>::new(vec![], 0);
        assert!(matches!(res, Err(PlaygroundError::InvalidConfig(_))));
    }

    #[test]
    fn vec_env_reset_and_auto_reset_are_deterministic() {
        let make = || {
            let e1 = PendulumEnv::new().expect("pendulum");
            let e2 = PendulumEnv::new().expect("pendulum");
            VecEnv::new(vec![e1, e2], 12345).expect("vec_env")
        };
        let mut va = make();
        let mut vb = make();
        let oa = va.reset_all().expect("reset a");
        let ob = vb.reset_all().expect("reset b");
        assert_eq!(oa, ob);
        assert_eq!(oa.len(), 2);
        assert_eq!(oa[0].len(), 3);

        let acts = vec![vec![0.25], vec![-0.25]];
        let sa = va.step(&acts).expect("step a");
        let sb = vb.step(&acts).expect("step b");
        assert_eq!(sa, sb);
    }

    #[test]
    fn vec_env_rejects_wrong_action_batch_and_non_finite() {
        let e1 = PendulumEnv::new().expect("pendulum");
        let mut v = VecEnv::new(vec![e1], 7).expect("vec_env");
        let _ = v.reset_all().expect("reset");
        assert!(matches!(
            v.step(&[vec![0.0], vec![0.0]]),
            Err(PlaygroundError::DimensionMismatch(_))
        ));
        assert!(matches!(
            v.step(&[vec![f64::NAN]]),
            Err(PlaygroundError::NonFinite(_))
        ));
    }
}
