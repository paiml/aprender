//! Reinforcement learning playground, `dm_control` classic benchmarks, pure-Rust batched
//! PPO trainer, deterministic policy deployment, and `aprender-simbake` trajectory baking.

pub mod bake;
pub mod deploy;
pub mod dm_control;
pub mod env;
pub mod error;
pub mod ppo;

pub use bake::{bake_env_rollout, BakeConfig, BakeOutput, BodyVisual, PhysicsBakeAdapter};
pub use deploy::{DenseLayer, DeployPolicy, DEPLOY_POLICY_FORMAT_VERSION};
pub use dm_control::{
    tolerance, CartpoleEnv, CartpoleMode, EnvRegistry, HalfCheetahEnv, HopperEnv, PendulumEnv,
    ReacherEnv, Walker2dEnv,
};
pub use env::{PlaygroundEnv, SplitMix64, StepInfo, StepOutput, VecBatchStep, VecEnv};
pub use error::{PlaygroundError, PlaygroundResult};
pub use ppo::{
    compute_gae, Activation, AdamW, LinearLayer, MlpActorCritic, PpoConfig, PpoTrainer,
    PpoUpdateStats, RolloutBuffer, RunningMeanStd,
};
