//! Separable CMA-ES optimizer core (Ros & Hansen 2008) for evolutionary model merging.

use super::common::SplitMix64;
use super::MergeError;

pub(crate) const MIN_DIAG_VAR: f64 = 1e-12;
pub(crate) const MAX_DIAG_VAR: f64 = 1e12;
pub(crate) const MIN_SIGMA: f64 = 1e-8;
pub(crate) const MAX_SIGMA: f64 = 1e4;
const MIN_CSA_DENOM: f64 = 1e-30;

/// Evaluated parameter candidate (stores only parameters and score, never a `Model`).
pub(crate) struct Candidate {
    pub(crate) params: Vec<f64>,
    pub(crate) score: f64,
}

/// Separable `(mu, lambda)` CMA-ES state with cumulative step-size adaptation (CSA).
pub(crate) struct CmaState {
    pub(crate) dim: usize,
    weights: Vec<f64>,
    rates: (f64, f64, f64, f64, f64, f64, f64), // (mu_eff, c_sig, d_sig, chi_d, c_c, c_1, c_mu)
    pub(crate) mean: Vec<f64>,
    diag_std: Vec<f64>,
    p_sigma: Vec<f64>,
    p_c: Vec<f64>,
    pub(crate) sigma: f64,
}

impl CmaState {
    pub(crate) fn new(dim: usize, lambda: usize, initial_sigma: f64) -> Self {
        let (df, mu) = (dim as f64, (lambda / 2).max(1));
        let raw: Vec<f64> =
            (0..mu).map(|i| (mu as f64 + 0.5).ln() - (i as f64 + 1.0).ln()).collect();
        let wsum: f64 = raw.iter().sum();
        let weights: Vec<f64> = raw.into_iter().map(|w| w / wsum).collect();
        let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
        let c_sig = (mu_eff + 2.0) / (df + mu_eff + 5.0);
        let d_sig = 1.0 + 2.0 * (((mu_eff - 1.0) / (df + 1.0)).sqrt() - 1.0).max(0.0) + c_sig;
        let chi_d = df.sqrt() * (1.0 - 1.0 / (4.0 * df) + 1.0 / (21.0 * df * df));
        let c_c = (4.0 + mu_eff / df) / (df + 4.0 + 2.0 * mu_eff / df);
        let c_1_b = 2.0 / ((df + 1.3).powi(2) + mu_eff);
        let c_mu_b =
            (1.0 - c_1_b).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((df + 2.0).powi(2) + mu_eff));
        let sep = (df + 2.0) / 3.0;
        let c_1 = (c_1_b * sep).min(1.0);
        let rates = (mu_eff, c_sig, d_sig, chi_d, c_c, c_1, (c_mu_b * sep).min(1.0 - c_1));
        Self {
            dim,
            weights,
            rates,
            mean: vec![0.0; dim],
            diag_std: vec![1.0; dim],
            p_sigma: vec![0.0; dim],
            p_c: vec![0.0; dim],
            sigma: initial_sigma,
        }
    }

    pub(crate) fn sample(&self, rng: &mut SplitMix64) -> Result<Vec<f64>, MergeError> {
        (0..self.dim)
            .map(|j| {
                let v = self.mean[j] + self.sigma * self.diag_std[j] * rng.next_normal();
                v.is_finite()
                    .then_some(v)
                    .ok_or_else(|| MergeError::InvalidConfig("Non-finite CMA-ES sample".into()))
            })
            .collect()
    }

    pub(crate) fn update(&mut self, cands: &[Candidate], gen: usize) {
        let (mu_eff, c_sig, d_sig, chi_d, _, _, _) = self.rates;
        let mut new_mean = vec![0.0f64; self.dim];
        for (i, &w_i) in self.weights.iter().enumerate() {
            for j in 0..self.dim {
                new_mean[j] += w_i * cands[i].params[j];
            }
        }
        let c_sig_f = (c_sig * (2.0 - c_sig) * mu_eff).sqrt();
        let mut y_w = vec![0.0f64; self.dim];
        for j in 0..self.dim {
            let denom = (self.sigma * self.diag_std[j]).max(MIN_CSA_DENOM);
            y_w[j] = (new_mean[j] - self.mean[j]) / denom;
            self.p_sigma[j] = (1.0 - c_sig) * self.p_sigma[j] + c_sig_f * y_w[j];
        }
        let norm_ps = self.p_sigma.iter().map(|v| v * v).sum::<f64>().sqrt();
        let decay = (1.0 - (1.0 - c_sig).powi(2 * (gen as i32 + 1))).max(1e-12);
        let thresh = (1.4 + 2.0 / (self.dim as f64 + 1.0)) * chi_d;
        self.update_cov(cands, &y_w, f64::from(u8::from(norm_ps / decay.sqrt() < thresh)));
        let exp_arg = ((c_sig / d_sig) * (norm_ps / chi_d - 1.0)).clamp(-2.0, 2.0);
        self.sigma = (self.sigma * exp_arg.exp()).clamp(MIN_SIGMA, MAX_SIGMA);
        self.mean = new_mean;
    }

    fn update_cov(&mut self, cands: &[Candidate], y_w: &[f64], h_sig: f64) {
        let (mu_eff, _, _, _, c_c, c_1, c_mu) = self.rates;
        let c_c_f = h_sig * (c_c * (2.0 - c_c) * mu_eff).sqrt();
        let (delta_h, inv_sig) =
            ((1.0 - h_sig) * c_c * (2.0 - c_c), 1.0 / self.sigma.max(MIN_SIGMA));
        for j in 0..self.dim {
            self.p_c[j] = (1.0 - c_c) * self.p_c[j] + c_c_f * self.diag_std[j] * y_w[j];
            let old_v = self.diag_std[j] * self.diag_std[j];
            let r_mu: f64 = self
                .weights
                .iter()
                .enumerate()
                .map(|(i, &w)| w * ((cands[i].params[j] - self.mean[j]) * inv_sig).powi(2))
                .sum();
            let nv = (1.0 - c_1 - c_mu) * old_v
                + c_1 * (self.p_c[j].powi(2) + delta_h * old_v)
                + c_mu * r_mu;
            self.diag_std[j] = nv.clamp(MIN_DIAG_VAR, MAX_DIAG_VAR).sqrt();
        }
    }
}

#[cfg(test)]
#[path = "cma_es_tests.rs"]
mod tests;
