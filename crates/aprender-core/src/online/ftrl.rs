//! FTRL-Proximal online logistic regression (McMahan et al., 2013).

/// FTRL-Proximal learner with per-coordinate learning rates.
pub struct Ftrl {
    alpha: f32,
    beta: f32,
    l1: f32,
    l2: f32,
    z: Vec<f32>,
    /// Sum of squared gradients: an f32 value while it is in the f32 range, an f64 value once
    /// it has left it. No sum of squares of f32 gradients leaves the f64 range.
    n: Vec<f64>,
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
    ///
    /// # Panics
    ///
    /// If `i` is not below the feature count.
    #[must_use]
    pub fn weight(&self, i: usize) -> f32 {
        let z = self.z[i];
        if z.abs() <= self.l1 {
            return 0.0;
        }
        let n = self.n[i] as f32;
        if n.is_finite() {
            let rate = (self.beta + n.sqrt()) / self.alpha + self.l2;
            return -(z - z.signum() * self.l1) / rate;
        }
        let [alpha, beta, l1, l2] = [self.alpha, self.beta, self.l1, self.l2].map(f64::from);
        let rate = (beta + self.n[i].sqrt()) / alpha + l2;
        let z = f64::from(z);
        (-(z - z.signum() * l1) / rate) as f32
    }

    /// Probability that the label of `x` is 1.
    ///
    /// # Panics
    ///
    /// If `x` does not have one value per feature.
    #[must_use]
    pub fn predict(&self, x: &[f32]) -> f32 {
        assert_eq!(x.len(), self.z.len(), "feature count");
        let score: f32 = x.iter().enumerate().map(|(i, v)| self.weight(i) * v).sum();
        1.0 / (1.0 + (-score).exp())
    }

    /// The step of [`Self::update`] for coordinate `i` in f64, for one that overflows f32.
    /// `z` is stored as the nearest finite f32. A gradient that is not finite gives NaN.
    fn update_wide(&mut self, i: usize, g: f32, w: f32) {
        let (g, w) = (f64::from(g), f64::from(w));
        let n = self.n[i] + g * g;
        let sigma = (n.sqrt() - self.n[i].sqrt()) / f64::from(self.alpha);
        let z = f64::from(self.z[i]) + (g - sigma * w);
        self.z[i] = z.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32;
        self.n[i] = n;
    }

    /// Learns from one sample with label `y` in `{0, 1}`.
    ///
    /// # Panics
    ///
    /// If `x` does not have one value per feature.
    pub fn update(&mut self, x: &[f32], y: f32) {
        let error = self.predict(x) - y;
        for (i, v) in x.iter().enumerate() {
            let g = error * v;
            if g == 0.0 {
                continue;
            }
            let w = self.weight(i);
            let old = self.n[i] as f32;
            let n = old + g * g;
            let sigma = (n.sqrt() - old.sqrt()) / self.alpha;
            let z = self.z[i] + (g - sigma * w);
            if n.is_finite() && z.is_finite() {
                self.z[i] = z;
                self.n[i] = f64::from(n);
            } else {
                self.update_wide(i, g, w);
            }
        }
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

    /// The same rule in f64: the weight after one sample `x` and then `1.0`, labels 1.
    fn exact_weights(x: f64) -> [f64; 2] {
        let (alpha, beta) = (0.1f64, 1.0f64);
        let (mut z, mut n, mut w) = (0.0f64, 0.0f64, 0.0f64);
        [x, 1.0].map(|x| {
            let g = (1.0 / (1.0 + (-w * x).exp()) - 1.0) * x;
            let sigma = ((n + g * g).sqrt() - n.sqrt()) / alpha;
            z += g - sigma * w;
            n += g * g;
            w = -z / ((beta + n.sqrt()) / alpha);
            w
        })
    }

    /// From a feature of about 4e19 on, `g * g` overflows f32. The old code then stored
    /// `n = inf` and `z = NaN`, and every later prediction was NaN.
    #[test]
    fn ftrl_huge_feature_then_ordinary_sample() {
        for x in [1e18f32, 1e20, -1e20, 1e30, f32::MAX] {
            let mut model = Ftrl::new(1, 0.1, 1.0, 0.0, 0.0);
            let want = exact_weights(f64::from(x));
            for (sample, want) in [x, 1.0].into_iter().zip(want) {
                model.update(&[sample], 1.0);
                let got = model.weight(0);
                assert!(
                    (f64::from(got) - want).abs() < 1e-6,
                    "{x:e}: {got}, want {want}"
                );
                assert!(model.predict(&[1.0]).is_finite(), "{x:e}");
            }
        }
    }

    /// Where no value of the old f32 loop overflowed, the weights keep their bits.
    #[test]
    fn ftrl_ordinary_samples_keep_the_old_bits() {
        let (alpha, beta, l1, l2) = (0.1f32, 1.0f32, 0.05f32, 0.01f32);
        let mut model = Ftrl::new(3, alpha, beta, l1, l2);
        let (mut z, mut n) = ([0.0f32; 3], [0.0f32; 3]);
        let old_weight = |z: f32, n: f32| {
            if z.abs() <= l1 {
                return 0.0;
            }
            -(z - z.signum() * l1) / ((beta + n.sqrt()) / alpha + l2)
        };
        for step in 0..500 {
            let s = step as f32;
            let x = [
                (s * 0.7).sin(),
                (s * 1.3).cos() * 1e3,
                (s * 0.3).sin() * 1e-3,
            ];
            let y = if step % 3 == 0 { 1.0 } else { 0.0 };
            let score: f32 = (0..3).map(|i| old_weight(z[i], n[i]) * x[i]).sum();
            let error = 1.0 / (1.0 + (-score).exp()) - y;
            for i in 0..3 {
                let g = error * x[i];
                if g == 0.0 {
                    continue;
                }
                let next = n[i] + g * g;
                let sigma = (next.sqrt() - n[i].sqrt()) / alpha;
                z[i] += g - sigma * old_weight(z[i], n[i]);
                n[i] = next;
            }
            model.update(&x, y);
            for i in 0..3 {
                let want = old_weight(z[i], n[i]);
                assert_eq!(
                    model.weight(i).to_bits(),
                    want.to_bits(),
                    "step {step}, {i}"
                );
            }
        }
    }
}
