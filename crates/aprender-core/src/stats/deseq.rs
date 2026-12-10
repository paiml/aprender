//! DESeq2-style differential expression (BIO-STATS-002, #8271).
//!
//! Specification: `APR-BIO-NB-001` Part I §10. Pure Rust, deterministic, zero new
//! dependencies:
//!
//! - [`size_factors`]: median-of-ratios size factors against the geometric-mean reference.
//! - [`normalized_counts`]: raw counts divided by the per-sample size factors.
//! - [`deseq_wald`]: per-gene two-group negative-binomial GLM with a Wald test and
//!   Benjamini-Hochberg adjustment.
//!
//! Dispersion is a pooled method-of-moments estimate. The GLM is fit by Fisher scoring
//! with a tiny ridge, so a group whose counts are all zero yields a finite but very
//! uncertain coefficient instead of `-inf`.
//!
//! # Examples
//!
//! ```
//! use aprender::stats::deseq::size_factors;
//!
//! // Two samples; sample 2 is 4x sample 1 on every gene (geo mean = 2, 4, 8).
//! let counts: [&[u64]; 3] = [&[1, 4], &[2, 8], &[4, 16]];
//! let sf = size_factors(&counts).expect("complete positive genes exist");
//! assert!((sf[0] - 0.5).abs() < 1e-12);
//! assert!((sf[1] - 2.0).abs() < 1e-12);
//! ```

use crate::stats::survival::{benjamini_hochberg, StatsError};
use std::f64::consts::{FRAC_1_SQRT_2, LN_2};
use std::fmt;

/// Floor for the dispersion `alpha`, so an under-dispersed gene behaves as Poisson.
const DISPERSION_FLOOR: f64 = 1e-8;

/// Ridge penalty on the GLM coefficients. Negligible for ordinary genes; it keeps the
/// coefficients finite when one group has all-zero counts.
const RIDGE: f64 = 1e-6;

/// Iteration cap for Fisher scoring.
const MAX_NEWTON_ITER: usize = 100;

/// Convergence tolerance on the largest coefficient update.
const NEWTON_TOL: f64 = 1e-10;

/// Largest allowed coefficient change per Fisher-scoring step (damping).
const MAX_STEP: f64 = 5.0;

/// Clamp on the linear predictor, so `exp` stays finite.
const ETA_LIMIT: f64 = 700.0;

/// Argument below which `erf` uses its Maclaurin series; above it, the continued fraction.
const ERFC_SERIES_LIMIT: f64 = 2.0;

/// Terms in the `erf` Maclaurin series. It converges far sooner for `z < 2`.
const ERF_SERIES_MAX_TERMS: u32 = 200;

/// Depth of the `erfc` continued fraction. Converges to double precision for `z >= 2`.
const ERFC_CF_TERMS: u32 = 300;

/// Relative stopping tolerance for the `erf` series.
const ERFC_EPS: f64 = 1e-17;

/// Errors raised by the DESeq2 routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeseqError {
    /// The count matrix has no genes, or no samples.
    EmptyInput,
    /// A gene row has a different number of samples from the first row.
    RaggedMatrix {
        /// Index of the offending gene row.
        row: usize,
        /// Number of samples expected (length of the first row).
        expected: usize,
        /// Number of samples in the offending row.
        actual: usize,
    },
    /// The number of group labels does not match the number of samples.
    GroupLengthMismatch {
        /// Number of samples (columns) in the count matrix.
        samples: usize,
        /// Number of group labels supplied.
        groups: usize,
    },
    /// A group label is neither `0` (control) nor `1` (treated).
    InvalidGroupLabel {
        /// Index of the offending sample.
        sample: usize,
        /// The label that was supplied.
        label: u8,
    },
    /// A group has fewer than two replicates, which the dispersion estimate requires.
    InsufficientReplicates {
        /// The group label (`0` or `1`).
        group: u8,
        /// Number of samples carrying that label.
        count: usize,
    },
    /// No gene has a strictly positive count in every sample, so the geometric-mean
    /// reference is undefined.
    NoCompletePositiveGenes,
    /// A size factor is zero, negative, or non-finite.
    NonPositiveSizeFactor {
        /// Index of the offending sample.
        sample: usize,
    },
    /// The size-factor vector length does not match the number of samples.
    FactorLengthMismatch {
        /// Number of samples (columns) in the count matrix.
        samples: usize,
        /// Length of the supplied size-factor vector.
        factors: usize,
    },
    /// A Wald p-value was NaN or outside `[0, 1]`; the gene is reported, not hidden.
    InvalidPValue {
        /// Index of the offending gene row.
        gene: usize,
    },
}

impl fmt::Display for DeseqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "count matrix must have at least one gene and one sample"),
            Self::RaggedMatrix {
                row,
                expected,
                actual,
            } => write!(
                f,
                "gene row {row} has {actual} samples, expected {expected}"
            ),
            Self::GroupLengthMismatch { samples, groups } => write!(
                f,
                "one group label per sample is required (got {groups} labels for {samples} samples)"
            ),
            Self::InvalidGroupLabel { sample, label } => write!(
                f,
                "sample {sample} has group label {label}; only 0 (control) and 1 (treated) are allowed"
            ),
            Self::InsufficientReplicates { group, count } => write!(
                f,
                "group {group} has {count} replicate(s); at least 2 are required"
            ),
            Self::NoCompletePositiveGenes => write!(
                f,
                "no gene has a strictly positive count in every sample; the size-factor reference is undefined"
            ),
            Self::NonPositiveSizeFactor { sample } => {
                write!(f, "size factor for sample {sample} is not a positive finite number")
            }
            Self::FactorLengthMismatch { samples, factors } => write!(
                f,
                "one size factor per sample is required (got {factors} factors for {samples} samples)"
            ),
            Self::InvalidPValue { gene } => {
                write!(f, "Wald p-value for gene {gene} is NaN or outside [0, 1]")
            }
        }
    }
}

impl std::error::Error for DeseqError {}

/// Per-gene DESeq2 result.
#[derive(Debug, Clone, PartialEq)]
pub struct DeseqGeneResult {
    /// Mean of the size-factor-normalized counts across all samples.
    pub base_mean: f64,
    /// Log2 fold change of treated (group 1) over control (group 0).
    pub log2_fold_change: f64,
    /// Standard error of `log2_fold_change`.
    pub lfc_se: f64,
    /// Wald statistic, `log2_fold_change / lfc_se`.
    pub wald_stat: f64,
    /// Two-sided normal p-value.
    pub p_value: f64,
    /// Benjamini-Hochberg adjusted p-value over the tested (non-all-zero) genes.
    pub padj: f64,
}

/// Median-of-ratios size factors, one per sample.
///
/// `counts` is `[n_genes][n_samples]`. Each sample's factor is the median, over genes
/// with a strictly positive count in every sample, of its count divided by that gene's
/// geometric mean across samples. The median is taken on the log scale, as DESeq2 does,
/// which matters when the number of those genes is even.
///
/// # Errors
///
/// Returns [`DeseqError::EmptyInput`] or [`DeseqError::RaggedMatrix`] for malformed
/// input, [`DeseqError::NoCompletePositiveGenes`] when no gene is strictly positive in
/// every sample, and [`DeseqError::NonPositiveSizeFactor`] if a factor is not positive
/// and finite.
pub fn size_factors(counts: &[&[u64]]) -> Result<Vec<f64>, DeseqError> {
    let n_samples = validate_shape(counts)?;
    let references = complete_gene_geometric_means(counts)?;
    let mut factors = Vec::with_capacity(n_samples);
    for sample in 0..n_samples {
        let mut ratios: Vec<f64> = references
            .iter()
            .map(|&(gene, geo)| (counts[gene][sample] as f64 / geo).ln())
            .collect();
        ratios.sort_by(f64::total_cmp);
        let factor = median_sorted(&ratios).exp();
        if !(factor.is_finite() && factor > 0.0) {
            return Err(DeseqError::NonPositiveSizeFactor { sample });
        }
        factors.push(factor);
    }
    Ok(factors)
}

/// Divides every count by its sample's size factor.
///
/// # Errors
///
/// Returns [`DeseqError::EmptyInput`] or [`DeseqError::RaggedMatrix`] for malformed
/// input, [`DeseqError::FactorLengthMismatch`] if `factors` has the wrong length, and
/// [`DeseqError::NonPositiveSizeFactor`] for a factor that is not positive and finite.
pub fn normalized_counts(counts: &[&[u64]], factors: &[f64]) -> Result<Vec<Vec<f64>>, DeseqError> {
    let n_samples = validate_shape(counts)?;
    if factors.len() != n_samples {
        return Err(DeseqError::FactorLengthMismatch {
            samples: n_samples,
            factors: factors.len(),
        });
    }
    for (sample, &factor) in factors.iter().enumerate() {
        if !(factor.is_finite() && factor > 0.0) {
            return Err(DeseqError::NonPositiveSizeFactor { sample });
        }
    }
    Ok(counts
        .iter()
        .map(|row| {
            row.iter()
                .zip(factors)
                .map(|(&c, &f)| c as f64 / f)
                .collect()
        })
        .collect())
}

/// Negative-binomial Wald differential expression, two groups, one row per gene.
///
/// `groups[j]` is `0` (control) or `1` (treated). Each group needs at least two samples.
/// Genes that are all zero get `base_mean = 0`, `log2_fold_change = 0`,
/// `lfc_se = +inf`, `wald_stat = 0`, `p_value = 1` and `padj = 1`, and are left out of
/// the Benjamini-Hochberg family.
///
/// # Errors
///
/// Returns every shape and size-factor error from [`size_factors`] and
/// [`normalized_counts`], plus [`DeseqError::GroupLengthMismatch`],
/// [`DeseqError::InvalidGroupLabel`], [`DeseqError::InsufficientReplicates`] and
/// [`DeseqError::InvalidPValue`] if a Wald p-value is NaN.
pub fn deseq_wald(counts: &[&[u64]], groups: &[u8]) -> Result<Vec<DeseqGeneResult>, DeseqError> {
    let n_samples = validate_shape(counts)?;
    validate_groups(groups, n_samples)?;
    let factors = size_factors(counts)?;
    let normalized = normalized_counts(counts, &factors)?;
    let ln_factors: Vec<f64> = factors.iter().map(|f| f.ln()).collect();

    let mut results: Vec<DeseqGeneResult> = counts
        .iter()
        .zip(&normalized)
        .map(|(row, norm)| gene_result(row, norm, &ln_factors, groups))
        .collect();

    let tested: Vec<usize> = (0..counts.len())
        .filter(|&g| counts[g].iter().any(|&c| c > 0))
        .collect();
    let p_values: Vec<f64> = tested.iter().map(|&g| results[g].p_value).collect();
    let adjusted = benjamini_hochberg(&p_values).map_err(|err| p_value_error(err, &tested))?;
    for (&gene, padj) in tested.iter().zip(adjusted) {
        results[gene].padj = padj;
    }
    Ok(results)
}

/// Maps a Benjamini-Hochberg failure back to the gene that produced it.
///
/// `benjamini_hochberg` reports only `InvalidPValue`; the other arms are kept so the
/// match is total.
fn p_value_error(err: StatsError, tested: &[usize]) -> DeseqError {
    match err {
        StatsError::InvalidPValue { index, .. } => DeseqError::InvalidPValue {
            gene: tested.get(index).copied().unwrap_or_default(),
        },
        _ => DeseqError::EmptyInput,
    }
}

/// Checks the matrix is non-empty and rectangular; returns the sample count.
pub(super) fn validate_shape(counts: &[&[u64]]) -> Result<usize, DeseqError> {
    let Some(first) = counts.first() else {
        return Err(DeseqError::EmptyInput);
    };
    let n_samples = first.len();
    if n_samples == 0 {
        return Err(DeseqError::EmptyInput);
    }
    for (row, values) in counts.iter().enumerate() {
        if values.len() != n_samples {
            return Err(DeseqError::RaggedMatrix {
                row,
                expected: n_samples,
                actual: values.len(),
            });
        }
    }
    Ok(n_samples)
}

/// Checks one label per sample, labels in `{0, 1}`, and at least two of each.
pub(super) fn validate_groups(groups: &[u8], n_samples: usize) -> Result<(), DeseqError> {
    if groups.len() != n_samples {
        return Err(DeseqError::GroupLengthMismatch {
            samples: n_samples,
            groups: groups.len(),
        });
    }
    if let Some((sample, &label)) = groups.iter().enumerate().find(|&(_, &g)| g > 1) {
        return Err(DeseqError::InvalidGroupLabel { sample, label });
    }
    for group in [0_u8, 1] {
        let mut count = 0usize;
        for &g in groups {
            if g == group {
                count += 1;
            }
        }
        if count < 2 {
            return Err(DeseqError::InsufficientReplicates { group, count });
        }
    }
    Ok(())
}

/// Genes with a strictly positive count in every sample, paired with their geometric mean.
fn complete_gene_geometric_means(counts: &[&[u64]]) -> Result<Vec<(usize, f64)>, DeseqError> {
    let mut references = Vec::new();
    for (gene, row) in counts.iter().enumerate() {
        if row.iter().all(|&c| c > 0) {
            let mean_ln = row.iter().map(|&c| (c as f64).ln()).sum::<f64>() / row.len() as f64;
            references.push((gene, mean_ln.exp()));
        }
    }
    if references.is_empty() {
        return Err(DeseqError::NoCompletePositiveGenes);
    }
    Ok(references)
}

/// Median of an ascending slice. Returns NaN for an empty slice, which the caller rejects.
pub(super) fn median_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    match n {
        0 => f64::NAN,
        _ if n % 2 == 1 => sorted[n / 2],
        _ => (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0,
    }
}

/// Full DESeq2 result for one gene. The caller has validated the design.
fn gene_result(row: &[u64], norm: &[f64], ln_factors: &[f64], groups: &[u8]) -> DeseqGeneResult {
    let base_mean = norm.iter().sum::<f64>() / norm.len() as f64;
    if row.iter().all(|&c| c == 0) {
        return DeseqGeneResult {
            base_mean: 0.0,
            log2_fold_change: 0.0,
            lfc_se: f64::INFINITY,
            wald_stat: 0.0,
            p_value: 1.0,
            padj: 1.0,
        };
    }
    let alpha = estimate_dispersion(norm, groups);
    let counts: Vec<f64> = row.iter().map(|&c| c as f64).collect();
    let fit = fit_two_group_nb(&counts, ln_factors, groups, alpha, base_mean.ln());
    let log2_fold_change = fit.beta1 / LN_2;
    let lfc_se = fit.se_beta1 / LN_2;
    let wald_stat = log2_fold_change / lfc_se;
    DeseqGeneResult {
        base_mean,
        log2_fold_change,
        lfc_se,
        wald_stat,
        p_value: wald_p_value(wald_stat),
        padj: 1.0,
    }
}

/// Two-sided normal p-value `erfc(|w| / sqrt(2))`, clamped to `[0, 1]`. NaN stays NaN.
fn wald_p_value(wald_stat: f64) -> f64 {
    erfc_approx(wald_stat.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0)
}

/// Per-group means of `values`, indexed by group label. Groups are validated non-empty.
pub(super) fn group_means(values: &[f64], groups: &[u8]) -> [f64; 2] {
    let mut sums = [0.0_f64; 2];
    let mut counts = [0_usize; 2];
    for (&value, &group) in values.iter().zip(groups) {
        let k = usize::from(group);
        sums[k] += value;
        counts[k] += 1;
    }
    [sums[0] / counts[0] as f64, sums[1] / counts[1] as f64]
}

/// Pooled method-of-moments NB dispersion over the normalized counts.
///
/// `alpha = sum[(y - mu)^2 - mu] / sum[mu^2]` with `mu` the sample's group mean, scaled by
/// `n / (n - 2)` for the two fitted group means and floored at `DISPERSION_FLOOR`.
fn estimate_dispersion(norm: &[f64], groups: &[u8]) -> f64 {
    let means = group_means(norm, groups);
    let mut excess = 0.0_f64;
    let mut scale = 0.0_f64;
    for (&y, &group) in norm.iter().zip(groups) {
        let mu = means[usize::from(group)];
        excess += (y - mu) * (y - mu) - mu;
        scale += mu * mu;
    }
    if scale <= 0.0 {
        return DISPERSION_FLOOR;
    }
    let n = norm.len() as f64;
    (excess / scale * n / (n - 2.0)).max(DISPERSION_FLOOR)
}

/// Fitted treated-vs-control coefficient and its standard error, both on the natural-log scale.
#[derive(Debug, Clone, Copy)]
struct NbFit {
    beta1: f64,
    se_beta1: f64,
}

/// Fits `log(mu_j) = ln(sf_j) + beta0 + beta1 * group_j` by ridge-stabilised Fisher scoring.
fn fit_two_group_nb(
    counts: &[f64],
    ln_factors: &[f64],
    groups: &[u8],
    alpha: f64,
    beta0_init: f64,
) -> NbFit {
    let mut beta = [beta0_init, 0.0];
    for _ in 0..MAX_NEWTON_ITER {
        let (score, info) = score_and_information(counts, ln_factors, groups, alpha, beta);
        let rhs = [score[0] - RIDGE * beta[0], score[1] - RIDGE * beta[1]];
        let step = solve_2x2(
            [
                [info[0][0] + RIDGE, info[0][1]],
                [info[1][0], info[1][1] + RIDGE],
            ],
            rhs,
        );
        let mut largest = 0.0_f64;
        for (b, s) in beta.iter_mut().zip(step) {
            let clipped = s.clamp(-MAX_STEP, MAX_STEP);
            *b += clipped;
            largest = largest.max(clipped.abs());
        }
        if largest < NEWTON_TOL {
            break;
        }
    }
    NbFit {
        beta1: beta[1],
        se_beta1: treatment_standard_error(ln_factors, groups, alpha, beta),
    }
}

/// Score vector and expected information of the NB log-likelihood at `beta`.
///
/// With `w_j = mu_j / (1 + alpha mu_j)` and residual `r_j = (y_j - mu_j) / (1 + alpha mu_j)`,
/// the score is `sum r_j x_j` and the information is `sum w_j x_j x_j^T`, where
/// `x_j = (1, group_j)`.
fn score_and_information(
    counts: &[f64],
    ln_factors: &[f64],
    groups: &[u8],
    alpha: f64,
    beta: [f64; 2],
) -> ([f64; 2], [[f64; 2]; 2]) {
    let mut score = [0.0_f64; 2];
    let mut info = [[0.0_f64; 2]; 2];
    for ((&y, &ln_sf), &group) in counts.iter().zip(ln_factors).zip(groups) {
        let x = [1.0, f64::from(group)];
        let eta = (ln_sf + beta[0] + beta[1] * x[1]).clamp(-ETA_LIMIT, ETA_LIMIT);
        let mu = eta.exp();
        let denom = 1.0 + alpha * mu;
        let residual = (y - mu) / denom;
        let weight = mu / denom;
        for a in 0..2 {
            score[a] += residual * x[a];
            for b in 0..2 {
                info[a][b] += weight * x[a] * x[b];
            }
        }
    }
    (score, info)
}

/// Standard error of the treatment coefficient, `sqrt((I^{-1})_{11})`, at the unpenalised MLE.
///
/// For this design `I = [[S_c + S_t, S_t], [S_t, S_t]]`, where `S_c` and `S_t` are the
/// control and treated weight sums. Its inverse's `(1,1)` entry is `1/S_c + 1/S_t`. That
/// closed form avoids the cancellation in `det(I) = S_c S_t` when one group's weight is tiny.
fn treatment_standard_error(ln_factors: &[f64], groups: &[u8], alpha: f64, beta: [f64; 2]) -> f64 {
    let mut weight_sums = [0.0_f64; 2];
    for (&ln_sf, &group) in ln_factors.iter().zip(groups) {
        let eta = (ln_sf + beta[0] + beta[1] * f64::from(group)).clamp(-ETA_LIMIT, ETA_LIMIT);
        let mu = eta.exp();
        weight_sums[usize::from(group)] += mu / (1.0 + alpha * mu);
    }
    (1.0 / weight_sums[0] + 1.0 / weight_sums[1]).sqrt()
}

/// Solves the 2x2 system `a x = b` by Cramer's rule.
pub(super) fn solve_2x2(a: [[f64; 2]; 2], b: [f64; 2]) -> [f64; 2] {
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    [
        (b[0] * a[1][1] - a[0][1] * b[1]) / det,
        (a[0][0] * b[1] - b[0] * a[1][0]) / det,
    ]
}

/// Complementary error function `erfc(z)` for `z >= 0`.
///
/// Uses the Maclaurin series of `erf` for `z < 2`, where cancellation costs at most one
/// digit, and a continued fraction for `z >= 2`. Both are accurate to well under `1e-12`.
fn erfc_approx(z: f64) -> f64 {
    if z < ERFC_SERIES_LIMIT {
        1.0 - erf_series(z)
    } else {
        erfc_continued_fraction(z)
    }
}

/// `erf(z) = 2/sqrt(pi) * sum_n (-1)^n z^(2n+1) / (n! (2n+1))`.
fn erf_series(z: f64) -> f64 {
    let z2 = z * z;
    let mut term = z;
    let mut sum = z;
    for n in 1..=ERF_SERIES_MAX_TERMS {
        term *= -z2 / f64::from(n);
        let add = term / f64::from(2 * n + 1);
        sum += add;
        if add.abs() <= ERFC_EPS * sum.abs() {
            break;
        }
    }
    sum * std::f64::consts::FRAC_2_SQRT_PI
}

/// `erfc(z) = exp(-z^2) / sqrt(pi) / (z + (1/2)/(z + 1/(z + (3/2)/(z + ...))))`, evaluated backwards.
fn erfc_continued_fraction(z: f64) -> f64 {
    let mut tail = z;
    for k in (1..=ERFC_CF_TERMS).rev() {
        tail = z + (f64::from(k) / 2.0) / tail;
    }
    (-z * z).exp() / (std::f64::consts::PI.sqrt() * tail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::survival::benjamini_hochberg;

    /// Tolerance for hand-computed exact values.
    const TOL: f64 = 1e-12;

    fn as_rows(rows: &[Vec<u64>]) -> Vec<&[u64]> {
        rows.iter().map(Vec::as_slice).collect()
    }

    /// Deterministic hash mapped to `[-1, 1)`, so the fixture needs no RNG crate.
    fn unit_noise(gene: usize, sample: usize) -> f64 {
        let mut x = (gene as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (sample as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ 0x94D0_49BB_1331_11EB;
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0
    }

    /// 48 genes x 8 samples (4 control, 4 treated). Genes 0..40 are null; 40..44 are
    /// 4x up in treated; 44..48 are 4x down. Library sizes differ by sample, and every
    /// count carries +/-10% deterministic noise.
    fn de_fixture() -> (Vec<Vec<u64>>, Vec<u8>) {
        let groups = vec![0, 0, 0, 0, 1, 1, 1, 1];
        let library = [1.0, 0.8, 1.25, 0.9, 1.1, 0.7, 1.4, 1.0];
        let rows = (0..48)
            .map(|gene| {
                let base = 300.0 + 40.0 * (gene % 10) as f64;
                let fold = match gene {
                    40..=43 => 4.0,
                    44..=47 => 0.25,
                    _ => 1.0,
                };
                (0..8)
                    .map(|sample| {
                        let treat = if groups[sample] == 1 { fold } else { 1.0 };
                        let noise = 1.0 + 0.10 * unit_noise(gene, sample);
                        (base * library[sample] * treat * noise).round() as u64
                    })
                    .collect()
            })
            .collect();
        (rows, groups)
    }

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (tol {tol})"
        );
    }

    // ---- Size factors: hand-computed median of ratios -----------------------

    #[test]
    fn size_factors_hand_computed_exact_ratios() {
        // Every gene has sample2 / sample1 = 4, so geo_g = sqrt(c1 c2) and
        // sf1 = median(c1 / geo) = 0.5 and sf2 = median(c2 / geo) = 2.0 exactly.
        let rows = vec![vec![1, 4], vec![2, 8], vec![4, 16]];
        let sf = size_factors(&as_rows(&rows)).expect("valid");
        assert_close(sf[0], 0.5, TOL);
        assert_close(sf[1], 2.0, TOL);
    }

    #[test]
    fn size_factors_hand_computed_irrational_two_genes() {
        // Gene 1 geo = sqrt(200); gene 2 geo = sqrt(1800) = 30 sqrt(2).
        // Sample 1 ratios are both 1/sqrt(2), so sf1 = 1/sqrt(2); sample 2 gives sqrt(2).
        let rows = vec![vec![10, 20], vec![30, 60]];
        let sf = size_factors(&as_rows(&rows)).expect("valid");
        assert_close(sf[0], std::f64::consts::FRAC_1_SQRT_2, TOL);
        assert_close(sf[1], std::f64::consts::SQRT_2, TOL);
    }

    #[test]
    fn size_factors_doubling_one_sample_doubles_it_relative_to_others() {
        let base = vec![vec![1, 4], vec![2, 8], vec![4, 16]];
        let doubled = vec![vec![1, 8], vec![2, 16], vec![4, 32]];
        let sf0 = size_factors(&as_rows(&base)).expect("valid");
        let sf1 = size_factors(&as_rows(&doubled)).expect("valid");
        // The geometric-mean reference moves too, so only the ratio is invariant: sf2/sf1 doubles.
        assert_close(sf1[1] / sf1[0], 2.0 * sf0[1] / sf0[0], 1e-12);
        // Normalized counts are invariant up to one global factor 2^(1/n_samples).
        let n0 = normalized_counts(&as_rows(&base), &sf0).expect("valid");
        let n1 = normalized_counts(&as_rows(&doubled), &sf1).expect("valid");
        let global = std::f64::consts::SQRT_2;
        for (r0, r1) in n0.iter().zip(&n1) {
            for (a, b) in r0.iter().zip(r1) {
                assert_close(b / a, global, 1e-12);
            }
        }
    }

    #[test]
    fn size_factors_excludes_zero_genes_from_reference() {
        // Gene 1 has a zero, so it is outside the reference. If it were included, its
        // geometric mean would be 0 and every ratio would be NaN or infinite.
        let rows = vec![vec![1, 4], vec![0, 8], vec![4, 16]];
        let sf = size_factors(&as_rows(&rows)).expect("valid");
        assert_close(sf[0], 0.5, TOL);
        assert_close(sf[1], 2.0, TOL);
    }

    #[test]
    fn size_factors_all_genes_zero_somewhere_is_refused() {
        let rows = vec![vec![1, 0], vec![0, 2]];
        assert_eq!(
            size_factors(&as_rows(&rows)),
            Err(DeseqError::NoCompletePositiveGenes)
        );
    }

    #[test]
    fn normalized_counts_divides_by_factors_exactly() {
        let rows = vec![vec![1, 4], vec![2, 8], vec![4, 16]];
        let norm = normalized_counts(&as_rows(&rows), &[0.5, 2.0]).expect("valid");
        assert_eq!(norm, vec![vec![2.0, 2.0], vec![4.0, 4.0], vec![8.0, 8.0]]);
    }

    // ---- Differential expression -------------------------------------------

    #[test]
    fn deseq_detects_up_down_and_null_genes() {
        let (rows, groups) = de_fixture();
        let results = deseq_wald(&as_rows(&rows), &groups).expect("valid");
        for r in &results[40..44] {
            assert!(
                (r.log2_fold_change - 2.0).abs() < 0.15,
                "up LFC {}",
                r.log2_fold_change
            );
            assert!(r.padj < 1e-3, "up padj {}", r.padj);
        }
        for r in &results[44..48] {
            assert!(
                (r.log2_fold_change + 2.0).abs() < 0.15,
                "down LFC {}",
                r.log2_fold_change
            );
            assert!(r.padj < 1e-3, "down padj {}", r.padj);
        }
        // Null genes are calibrated noise, so the 40 null p-values are roughly uniform and
        // BH cannot promise every one of them clears 0.2. What is checked instead:
        // no null is a strong call, and the null Wald statistics are near unit variance.
        let mut null_z2 = 0.0;
        for r in &results[..40] {
            assert!(
                r.log2_fold_change.abs() < 0.25,
                "null LFC {}",
                r.log2_fold_change
            );
            assert!(r.padj > 0.01, "null padj {}", r.padj);
            null_z2 += r.wald_stat * r.wald_stat;
        }
        let mean_z2 = null_z2 / 40.0;
        assert!((0.5..2.0).contains(&mean_z2), "null mean z^2 {mean_z2}");
    }

    #[test]
    fn deseq_padj_is_benjamini_hochberg_of_p_values_bit_for_bit() {
        let (rows, groups) = de_fixture();
        let results = deseq_wald(&as_rows(&rows), &groups).expect("valid");
        let p: Vec<f64> = results.iter().map(|r| r.p_value).collect();
        let expected = benjamini_hochberg(&p).expect("valid p-values");
        for (r, e) in results.iter().zip(expected) {
            assert_eq!(r.padj, e);
            assert!(r.padj >= r.p_value);
        }
    }

    #[test]
    fn deseq_all_zero_gene_is_finite_and_untested() {
        let (mut rows, groups) = de_fixture();
        rows.push(vec![0; 8]);
        let results = deseq_wald(&as_rows(&rows), &groups).expect("valid");
        let r = results.last().expect("one result per gene");
        assert_eq!(r.base_mean, 0.0);
        assert_eq!(r.log2_fold_change, 0.0);
        assert!(r.lfc_se.is_infinite());
        assert_eq!(r.wald_stat, 0.0);
        assert_eq!(r.p_value, 1.0);
        assert_eq!(r.padj, 1.0);
    }

    #[test]
    fn deseq_one_group_all_zero_gene_has_no_nan() {
        let (mut rows, groups) = de_fixture();
        rows.push(vec![0, 0, 0, 0, 50, 60, 40, 55]);
        let results = deseq_wald(&as_rows(&rows), &groups).expect("valid");
        let r = results.last().expect("one result per gene");
        assert!(r.log2_fold_change.is_finite(), "lfc {}", r.log2_fold_change);
        assert!(r.lfc_se.is_finite() && r.lfc_se > 0.0, "se {}", r.lfc_se);
        assert!(r.wald_stat.is_finite());
        assert!((0.0..=1.0).contains(&r.p_value), "p {}", r.p_value);
        assert!((0.0..=1.0).contains(&r.padj), "padj {}", r.padj);
        assert!(r.log2_fold_change > 0.0, "treated is higher");
    }

    #[test]
    fn deseq_repeated_calls_are_bit_identical() {
        let (rows, groups) = de_fixture();
        let first = deseq_wald(&as_rows(&rows), &groups).expect("valid");
        let second = deseq_wald(&as_rows(&rows), &groups).expect("valid");
        assert_eq!(first, second);
    }

    #[test]
    fn dispersion_floors_under_dispersed_gene_at_poisson() {
        // Identical values within each group: the MoM excess is negative, so alpha is floored.
        let norm = [10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0];
        let groups = [0, 0, 0, 0, 1, 1, 1, 1];
        assert_eq!(estimate_dispersion(&norm, &groups), DISPERSION_FLOOR);
    }

    // ---- erfc accuracy -------------------------------------------------------

    #[test]
    fn erfc_matches_reference_values_in_both_branches() {
        // Reference values: erfc(0)=1, erfc(0.5), erfc(1), erfc(2) (CF boundary), erfc(3).
        assert_close(erfc_approx(0.0), 1.0, 1e-15);
        assert_close(erfc_approx(0.5), 0.479_500_122_186_953_5, 1e-12);
        assert_close(erfc_approx(1.0), 0.157_299_207_050_285_13, 1e-12);
        assert_close(erfc_approx(2.0), 0.004_677_734_981_047_266, 1e-12);
        assert_close(erfc_approx(3.0), 2.209_049_699_858_544e-5, 1e-12);
    }

    #[test]
    fn wald_p_value_is_erfc_of_abs_over_root_two() {
        assert_close(wald_p_value(0.0), 1.0, 1e-15);
        // Two-sided 5% critical value |w| = 1.959963984540054 gives p = 0.05.
        assert_close(wald_p_value(1.959_963_984_540_054), 0.05, 1e-9);
        assert_close(wald_p_value(-1.959_963_984_540_054), 0.05, 1e-9);
    }

    // ---- Refusals: every DeseqError variant ----------------------------------

    #[test]
    fn refuses_empty_input() {
        assert_eq!(size_factors(&[]), Err(DeseqError::EmptyInput));
        assert_eq!(deseq_wald(&[], &[]), Err(DeseqError::EmptyInput));
        assert_eq!(normalized_counts(&[], &[]), Err(DeseqError::EmptyInput));
        let no_samples: [&[u64]; 2] = [&[], &[]];
        assert_eq!(size_factors(&no_samples), Err(DeseqError::EmptyInput));
    }

    #[test]
    fn refuses_ragged_matrix() {
        let rows = vec![vec![1, 2], vec![3]];
        assert_eq!(
            size_factors(&as_rows(&rows)),
            Err(DeseqError::RaggedMatrix {
                row: 1,
                expected: 2,
                actual: 1
            })
        );
        assert!(matches!(
            deseq_wald(&as_rows(&rows), &[0, 1]),
            Err(DeseqError::RaggedMatrix { row: 1, .. })
        ));
    }

    #[test]
    fn refuses_group_length_mismatch() {
        let (rows, _) = de_fixture();
        assert_eq!(
            deseq_wald(&as_rows(&rows), &[0, 0, 1, 1]),
            Err(DeseqError::GroupLengthMismatch {
                samples: 8,
                groups: 4
            })
        );
    }

    #[test]
    fn refuses_invalid_group_label() {
        let rows = vec![vec![5, 6, 7, 8, 9]; 3];
        assert_eq!(
            deseq_wald(&as_rows(&rows), &[0, 0, 1, 1, 2]),
            Err(DeseqError::InvalidGroupLabel {
                sample: 4,
                label: 2
            })
        );
    }

    #[test]
    fn refuses_insufficient_replicates_in_either_group() {
        let (rows, _) = de_fixture();
        assert_eq!(
            deseq_wald(&as_rows(&rows), &[0, 1, 1, 1, 1, 1, 1, 1]),
            Err(DeseqError::InsufficientReplicates { group: 0, count: 1 })
        );
        assert_eq!(
            deseq_wald(&as_rows(&rows), &[0, 0, 0, 0, 0, 0, 0, 1]),
            Err(DeseqError::InsufficientReplicates { group: 1, count: 1 })
        );
    }

    #[test]
    fn refuses_no_complete_positive_genes_through_deseq_wald() {
        let rows = vec![vec![1, 0, 3, 4], vec![0, 2, 3, 4]];
        assert_eq!(
            deseq_wald(&as_rows(&rows), &[0, 0, 1, 1]),
            Err(DeseqError::NoCompletePositiveGenes)
        );
    }

    #[test]
    fn refuses_non_positive_or_non_finite_size_factor() {
        let rows = vec![vec![1, 4], vec![2, 8]];
        assert_eq!(
            normalized_counts(&as_rows(&rows), &[0.5, 0.0]),
            Err(DeseqError::NonPositiveSizeFactor { sample: 1 })
        );
        assert_eq!(
            normalized_counts(&as_rows(&rows), &[f64::NAN, 2.0]),
            Err(DeseqError::NonPositiveSizeFactor { sample: 0 })
        );
    }

    #[test]
    fn refuses_factor_length_mismatch() {
        let rows = vec![vec![1, 4], vec![2, 8]];
        assert_eq!(
            normalized_counts(&as_rows(&rows), &[0.5]),
            Err(DeseqError::FactorLengthMismatch {
                samples: 2,
                factors: 1
            })
        );
    }

    #[test]
    fn every_error_variant_has_a_message() {
        let variants = [
            DeseqError::EmptyInput,
            DeseqError::RaggedMatrix {
                row: 1,
                expected: 2,
                actual: 1,
            },
            DeseqError::GroupLengthMismatch {
                samples: 8,
                groups: 4,
            },
            DeseqError::InvalidGroupLabel {
                sample: 4,
                label: 2,
            },
            DeseqError::InsufficientReplicates { group: 0, count: 1 },
            DeseqError::NoCompletePositiveGenes,
            DeseqError::NonPositiveSizeFactor { sample: 3 },
            DeseqError::FactorLengthMismatch {
                samples: 2,
                factors: 1,
            },
            DeseqError::InvalidPValue { gene: 7 },
        ];
        for v in &variants {
            assert!(!v.to_string().is_empty());
            let as_error: &dyn std::error::Error = v;
            assert!(as_error.source().is_none());
        }
        assert!(DeseqError::RaggedMatrix {
            row: 1,
            expected: 2,
            actual: 1
        }
        .to_string()
        .contains("gene row 1"));
    }
}
