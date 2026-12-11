//! Negative-binomial dispersions for two groups of samples (`APR-BIO-NB-001` Part I §10).
//!
//! The DESeq2 method (Love, Huber and Anders, Genome Biology 15:550, 2014): a Cox-Reid
//! adjusted estimate per gene, the trend `a0 + a1 / mean` over genes, and a maximum a
//! posteriori estimate under a log-normal prior centred on that trend. DESeq2's local-regression
//! trend and its prior for under six samples are refused; its Cook's replacement is not done.

use super::deseq::{
    group_means, median_sorted, normalized_counts, size_factors, solve_2x2, validate_groups,
    validate_shape, DeseqError,
};
use std::fmt;

/// Smallest dispersion considered; a gene at this value is Poisson for every purpose.
const MIN_DISPERSION: f64 = 1e-8;
/// Genes at or below this gene-wise dispersion inform neither the trend nor the prior.
const USABLE_DISPERSION: f64 = 100.0 * MIN_DISPERSION;
/// Smallest fitted mean count.
const MIN_MU: f64 = 0.5;
/// Smallest prior variance on the log scale.
const MIN_PRIOR_VARIANCE: f64 = 0.25;
/// Scales a median absolute deviation to a normal standard deviation.
const MAD_TO_SD: f64 = 1.4826;
/// Log-scale standard deviations above the trend at which a gene keeps its own estimate.
const OUTLIER_SD: f64 = 2.0;
/// Fewest samples with the closed-form prior: more than 3 degrees of freedom after 2 groups.
const MIN_SAMPLES: usize = 6;
/// Intervals in the grid that brackets a maximum.
const GRID: u32 = 64;

/// Refusals of [`shrink_dispersions`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DispersionError {
    /// The counts or the group labels were refused.
    Input(DeseqError),
    /// Fewer than six samples: the prior variance has no closed form.
    TooFewSamples,
    /// No gene varies more than Poisson counts do, so there is no dispersion to share.
    NoOverdispersedGene,
    /// The trend did not converge, or its two coefficients are not both positive.
    TrendNotFitted,
}

impl fmt::Display for DispersionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(err) => err.fmt(f),
            Self::TooFewSamples => write!(f, "need at least {MIN_SAMPLES} samples"),
            Self::NoOverdispersedGene => write!(f, "no gene is overdispersed"),
            Self::TrendNotFitted => write!(f, "the dispersion trend could not be fitted"),
        }
    }
}

impl std::error::Error for DispersionError {}

/// Dispersions of one gene with at least one count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneDispersion {
    /// Mean of the normalized counts.
    pub base_mean: f64,
    /// Cox-Reid adjusted maximum-likelihood estimate from this gene alone.
    pub gene_wise: f64,
    /// Trend value at `base_mean`.
    pub trend: f64,
    /// Whether the gene lies too far above the trend to be shrunk.
    pub outlier: bool,
    /// The dispersion to use: `gene_wise` for an outlier, else the maximum a posteriori one.
    pub dispersion: f64,
}

/// Result of [`shrink_dispersions`].
#[derive(Debug, Clone, PartialEq)]
pub struct DispersionFit {
    /// `[a0, a1]` of the trend `a0 + a1 / mean`.
    pub trend: [f64; 2],
    /// Robust variance of the log gene-wise dispersions around the trend.
    pub residual_variance: f64,
    /// Variance of the log-normal prior.
    pub prior_variance: f64,
    /// One entry per gene; `None` for a gene with no counts.
    pub genes: Vec<Option<GeneDispersion>>,
}

/// Estimates one shrunken dispersion per gene; arguments as for [`super::deseq_wald`].
///
/// # Errors
///
/// Every variant of [`DispersionError`].
pub fn shrink_dispersions(
    counts: &[&[u64]],
    groups: &[u8],
) -> Result<DispersionFit, DispersionError> {
    let models = gene_models(counts, groups).map_err(DispersionError::Input)?;
    if groups.len() < MIN_SAMPLES {
        return Err(DispersionError::TooFewSamples);
    }
    let varied = models.iter().flatten().filter(|m| m.1 > USABLE_DISPERSION);
    let usable: Vec<(f64, f64)> = varied.map(|(m, d)| (1.0 / m.base_mean, *d)).collect();
    if usable.is_empty() {
        return Err(DispersionError::NoOverdispersedGene);
    }
    let trend = fit_trend(&usable).ok_or(DispersionError::TrendNotFitted)?;
    let at = |x: f64| trend[0] + trend[1] * x;
    let residual_variance = mad_variance(usable.iter().map(|&(x, d)| (d / at(x)).ln()).collect());
    let sampling_variance = trigamma((groups.len() - 2) as f64 / 2.0);
    let prior_variance = (residual_variance - sampling_variance).max(MIN_PRIOR_VARIANCE);
    // Sampling variance floors the residual spread so exact/zero-MAD fits still shrink mild genes.
    let outlier_sd = residual_variance.max(sampling_variance).sqrt();
    let shrink = |&(ref model, gene_wise): &(GeneModel, f64)| {
        let trend = at(1.0 / model.base_mean);
        let centre = trend.ln();
        let map = model.most_likely(|a| -(a - centre).powi(2) / (2.0 * prior_variance));
        let outlier = gene_wise.ln() > centre + OUTLIER_SD * outlier_sd;
        GeneDispersion {
            base_mean: model.base_mean,
            gene_wise,
            trend,
            outlier,
            dispersion: if outlier { gene_wise } else { map },
        }
    };
    Ok(DispersionFit {
        trend,
        residual_variance,
        prior_variance,
        genes: models.iter().map(|m| m.as_ref().map(shrink)).collect(),
    })
}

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
    let models = gene_models(counts, groups)?;
    Ok(models.into_iter().map(|m| Some(m?.1)).collect())
}

/// The model and gene-wise dispersion of each gene that has counts.
fn gene_models(
    counts: &[&[u64]],
    groups: &[u8],
) -> Result<Vec<Option<(GeneModel, f64)>>, DeseqError> {
    validate_groups(groups, validate_shape(counts)?)?;
    let factors = size_factors(counts)?;
    let normalized = normalized_counts(counts, &factors)?;
    let genes = counts.iter().zip(&normalized).map(|(row, norm)| {
        let model = GeneModel::new(row, norm, &factors, groups)?;
        let dispersion = model.most_likely(|_| 0.0);
        Some((model, dispersion))
    });
    Ok(genes.collect())
}

/// Counts and fitted means of one gene.
struct GeneModel {
    base_mean: f64,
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
            base_mean: norm.iter().sum::<f64>() / norm.len() as f64,
            samples: samples.collect(),
        })
    }

    /// The dispersion that maximizes the adjusted log-likelihood plus `ln_prior(ln alpha)`.
    fn most_likely(&self, ln_prior: impl Fn(f64) -> f64) -> f64 {
        let max = (self.samples.len() as f64).max(10.0);
        let bounds = (MIN_DISPERSION.ln(), max.ln());
        argmax(bounds, |a| self.log_likelihood(a.exp()) + ln_prior(a)).exp()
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

/// Fits `dispersion = a0 + a1 x` over `(x, dispersion)` pairs by a Gamma GLM with identity
/// link, refitting without the genes far from the trend until the coefficients settle.
fn fit_trend(points: &[(f64, f64)]) -> Option<[f64; 2]> {
    let mut coef = [0.1, 1.0];
    for _ in 0..10 {
        let near = |p: &&(f64, f64)| (1e-4..15.0).contains(&(p.1 / (coef[0] + coef[1] * p.0)));
        let kept: Vec<(f64, f64)> = points.iter().filter(near).copied().collect();
        let next = gamma_identity_fit(&kept, coef)?;
        let moved: f64 = (0..2).map(|k| (next[k] / coef[k]).ln().powi(2)).sum();
        coef = next;
        if moved < 1e-6 {
            return Some(coef);
        }
    }
    None
}

/// Iteratively reweighted least squares for [`fit_trend`], weights `1 / fitted^2`. `None` if it
/// is singular, does not converge, or ends with a coefficient that is not positive.
fn gamma_identity_fit(points: &[(f64, f64)], mut coef: [f64; 2]) -> Option<[f64; 2]> {
    for _ in 0..100 {
        let mut sums = [0.0_f64; 5];
        for &(x, d) in points {
            let w = (coef[0] + coef[1] * x).powi(-2);
            let terms = [w, w * x, w * x * x, w * d, w * x * d];
            sums.iter_mut().zip(terms).for_each(|(sum, t)| *sum += t);
        }
        let [a, b, c, d, e] = sums;
        let next = solve_2x2([[a, b], [b, c]], [d, e]);
        let settled = (0..2).all(|k| (next[k] - coef[k]).abs() <= 1e-10 * coef[k].abs());
        coef = next;
        if settled {
            // Genes that share one mean leave a determinant of rounding noise, and any slope.
            let determined = a * c - b * b > 1e-10 * a * c;
            return (determined && coef[0] > 0.0 && coef[1] > 0.0).then_some(coef);
        }
    }
    None
}

/// Square of the scaled median absolute deviation.
fn mad_variance(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let centre = median_sorted(&values);
    let mut gaps: Vec<f64> = values.iter().map(|v| (v - centre).abs()).collect();
    gaps.sort_by(f64::total_cmp);
    (MAD_TO_SD * median_sorted(&gaps)).powi(2)
}

/// Trigamma function for `x > 0`: recurrence up to 10, then the asymptotic series.
fn trigamma(mut x: f64) -> f64 {
    let mut total = 0.0;
    while x < 10.0 {
        total += 1.0 / (x * x);
        x += 1.0;
    }
    let t = 1.0 / (x * x);
    total + 1.0 / x + t / 2.0 + t / x * (1.0 / 6.0 - t * (1.0 / 30.0 - t * (1.0 / 42.0 - t / 30.0)))
}

#[cfg(test)]
#[path = "dispersion_shrink_tests.rs"]
mod shrink_tests;
#[cfg(test)]
#[path = "dispersion_tests.rs"]
mod tests;
