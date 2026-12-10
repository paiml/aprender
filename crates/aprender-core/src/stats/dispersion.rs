//! Negative-binomial dispersions for two groups of samples (`APR-BIO-NB-001` Part I §10).
//!
//! The DESeq2 method (Love, Huber and Anders, Genome Biology 15:550, 2014): a Cox-Reid
//! adjusted estimate per gene.

use super::deseq::{
    group_means, normalized_counts, size_factors, validate_groups, validate_shape, DeseqError,
};

/// Smallest dispersion considered; a gene at this value is Poisson for every purpose.
const MIN_DISPERSION: f64 = 1e-8;
/// Smallest fitted mean count.
const MIN_MU: f64 = 0.5;
/// Intervals in the grid that brackets a maximum.
const GRID: u32 = 64;

/// Cox-Reid adjusted maximum-likelihood dispersion of each gene on its own, unshrunken;
/// arguments as for [`super::deseq_wald`]. `None` for a gene with no counts.
///
/// # Errors
///
/// The shape, size-factor and group refusals of [`super::deseq_wald`].
pub fn gene_wise_dispersions(
    counts: &[&[u64]],
    groups: &[u8],
) -> Result<Vec<Option<f64>>, DeseqError> {
    validate_groups(groups, validate_shape(counts)?)?;
    let factors = size_factors(counts)?;
    let normalized = normalized_counts(counts, &factors)?;
    let genes = counts.iter().zip(&normalized).map(|(row, norm)| {
        let model = GeneModel::new(row, norm, &factors, groups)?;
        Some(model.most_likely())
    });
    Ok(genes.collect())
}

/// Counts and fitted means of one gene.
struct GeneModel {
    /// `(count, fitted mean, group)` per sample.
    samples: Vec<(f64, f64, usize)>,
}

impl GeneModel {
    /// `None` for a gene with no counts.
    fn new(row: &[u64], norm: &[f64], factors: &[f64], groups: &[u8]) -> Option<Self> {
        if row.iter().all(|&c| c == 0) {
            return None;
        }
        let means = group_means(norm, groups);
        let samples = row.iter().zip(factors).zip(groups).map(|((&c, f), &g)| {
            let group = usize::from(g);
            (c as f64, (means[group] * f).max(MIN_MU), group)
        });
        Some(Self {
            samples: samples.collect(),
        })
    }

    /// The dispersion that maximizes the adjusted log-likelihood.
    fn most_likely(&self) -> f64 {
        let max = (self.samples.len() as f64).max(10.0);
        let bounds = (MIN_DISPERSION.ln(), max.ln());
        argmax(bounds, |a| self.log_likelihood(a.exp())).exp()
    }

    /// Cox-Reid adjusted profile log-likelihood. The design is two group means, so
    /// `det(X' W X)` is the product of the per-group sums of `W = mu / (1 + alpha mu)`.
    fn log_likelihood(&self, alpha: f64) -> f64 {
        let mut weights = [0.0_f64; 2];
        let mut total = 0.0;
        for &(y, mu, group) in &self.samples {
            weights[group] += mu / (1.0 + alpha * mu);
            total += nb_log_kernel(y, mu, alpha);
        }
        total - 0.5 * (weights[0].ln() + weights[1].ln())
    }
}

/// Negative-binomial log-probability without the terms constant in `alpha`, `y ln mu - ln y!`.
///
/// `ln G(y+r) - ln G(r)`, `r = 1/alpha`, is moved up to `z >= 10` by the recurrence and then
/// differenced inside Stirling's series, so `r = 1e8` costs no cancellation.
fn nb_log_kernel(y: f64, mu: f64, alpha: f64) -> f64 {
    let stirling = |z: f64| (1.0 / 12.0 - (1.0 / 360.0 - 1.0 / (1260.0 * z * z)) / (z * z)) / z;
    let r = 1.0 / alpha;
    let mut z = r;
    let mut total = 0.0;
    while z < 10.0 {
        total -= (y / z).ln_1p();
        z += 1.0;
    }
    total += (y + z - 0.5) * (y / z).ln_1p() - y + stirling(y + z) - stirling(z);
    total - y * ((mu + r - z) / z).ln_1p() - r * (alpha * mu).ln_1p()
}

/// Location of the maximum of `f` on `[lo, hi]`: a grid, then a golden-section search.
fn argmax((lo, hi): (f64, f64), f: impl Fn(f64) -> f64) -> f64 {
    let by_value = |a: &f64, b: &f64| f(*a).total_cmp(&f(*b));
    let step = (hi - lo) / f64::from(GRID);
    let grid = (0..=GRID).map(|i| lo + step * f64::from(i));
    let best = grid.max_by(by_value).unwrap_or(lo);
    let (mut a, mut b) = ((best - step).max(lo), (best + step).min(hi));
    for _ in 0..50 {
        let width = 0.618_033_988_749_895 * (b - a);
        if f(b - width) < f(a + width) {
            a = b - width;
        } else {
            b = a + width;
        }
    }
    let candidates = [lo, hi, 0.5 * (a + b)];
    candidates.into_iter().max_by(by_value).unwrap_or(lo)
}

#[cfg(test)]
#[path = "dispersion_tests.rs"]
mod tests;
