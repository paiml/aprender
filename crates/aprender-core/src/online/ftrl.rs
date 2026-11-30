//! FTRL-Proximal online logistic regression (McMahan et al., 2013).

/// FTRL-Proximal learner with per-coordinate learning rates.
pub struct Ftrl {
    alpha: f32,
    beta: f32,
    l1: f32,
    l2: f32,
    z: Vec<f32>,
    n: Vec<f32>,
}

impl Ftrl {
    /// Creates a learner for `n_features` coordinates with all weights zero.
    #[must_use]
    pub fn new(n_features: usize, alpha: f32, beta: f32, l1: f32, l2: f32) -> Self {
        Self {
            alpha,
            beta,
            l1,
            l2,
            z: vec![0.0; n_features],
            n: vec![0.0; n_features],
        }
    }

    /// Current weight of coordinate `i`.
    #[must_use]
    pub fn weight(&self, i: usize) -> f32 {
        let _ = (self.alpha, self.beta, self.l1, self.l2, &self.z, &self.n, i);
        f32::NAN
    }

    /// Probability that the label of `x` is 1.
    #[must_use]
    pub fn predict(&self, x: &[f32]) -> f32 {
        let _ = x;
        f32::NAN
    }

    /// Learns from one sample with label `y` in `{0, 1}`.
    pub fn update(&mut self, x: &[f32], y: f32) {
        let _ = (x, y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ftrl_first_step_pinned() {
        let mut model = Ftrl::new(1, 0.1, 1.0, 0.0, 0.0);
        assert_eq!(model.weight(0), 0.0);
        assert!((model.predict(&[1.0]) - 0.5).abs() < 1e-6);
        model.update(&[1.0], 1.0);
        assert!((model.weight(0) - 0.033_333_333).abs() < 1e-6);

        // The second step is the first one that uses the proximal `sigma * w` term.
        model.update(&[1.0], 1.0);
        assert!((model.weight(0) - 0.062_233_875).abs() < 1e-6);

        let mut sparse = Ftrl::new(1, 0.1, 1.0, 1.0, 0.0);
        sparse.update(&[1.0], 1.0);
        assert_eq!(sparse.weight(0), 0.0);
    }
}
