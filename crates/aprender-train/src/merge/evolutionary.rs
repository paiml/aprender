//! Evolutionary Model Merging (Akiba et al., arXiv:2403.13187).

use super::cma_es::MAX_SIGMA;
use super::MergeError;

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
