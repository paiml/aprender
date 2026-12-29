//! Error types and fail-closed validation helpers for `aprender-playground`.

use aprender_physics::PhysicsError;
use std::fmt;

/// Result alias for `aprender-playground` operations.
pub type PlaygroundResult<T> = Result<T, PlaygroundError>;

/// Errors returned by playground environments, PPO training, policy deployment, and baking.
#[derive(Debug, Clone, PartialEq)]
pub enum PlaygroundError {
    /// Underlying physics engine error.
    Physics(PhysicsError),
    /// Invalid hyperparameter, environment name, or configuration value.
    InvalidConfig(String),
    /// Mismatch between expected and actual observation, action, or batch dimensions.
    DimensionMismatch(String),
    /// Non-finite (`NaN` or `Inf`) value encountered in observations, actions, rewards, or weights.
    NonFinite(String),
    /// Trajectory baking or SIMBAKE export failure.
    Bake(String),
}

impl fmt::Display for PlaygroundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Physics(err) => write!(f, "physics error: {err}"),
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::NonFinite(msg) => write!(f, "non-finite value: {msg}"),
            Self::Bake(msg) => write!(f, "bake error: {msg}"),
        }
    }
}

impl std::error::Error for PlaygroundError {}

impl From<PhysicsError> for PlaygroundError {
    fn from(err: PhysicsError) -> Self {
        Self::Physics(err)
    }
}

/// Validates that every element in `values` is finite.
pub(crate) fn check_finite_slice(label: &str, values: &[f64]) -> PlaygroundResult<()> {
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(PlaygroundError::NonFinite(format!(
                "{label}[{idx}] is not finite ({v})"
            )));
        }
    }
    Ok(())
}

/// Validates that a scalar value is finite.
pub(crate) fn check_finite_scalar(label: &str, value: f64) -> PlaygroundResult<()> {
    if !value.is_finite() {
        return Err(PlaygroundError::NonFinite(format!(
            "{label} is not finite ({value})"
        )));
    }
    Ok(())
}
