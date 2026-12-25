//! Clinical and genomic biostatistics (BIO-STATS-001, #8239).
//!
//! Pure-Rust, deterministic, zero new dependencies:
//!
//! - [`kaplan_meier`]: product-limit survival estimator with Greenwood standard
//!   errors and symmetric 95% confidence intervals.
//! - [`log_rank_test`]: two-group Mantel-Haenszel (hypergeometric-variance) log-rank test.
//! - [`cox_proportional_hazards`]: Cox partial-likelihood regression (Newton-Raphson, Breslow ties).
//! - [`benjamini_hochberg`]: Benjamini-Hochberg false-discovery-rate adjustment.
//!
//! Specification: `APR-BIO-NB-001` Part I §10.
//!
//! # Examples
//!
//! ```
//! use aprender::stats::survival::kaplan_meier;
//!
//! let times = [6.0, 6.0, 7.0, 10.0];
//! let events = [true, false, true, true];
//! let km = kaplan_meier(&times, &events).expect("valid survival data");
//! assert!((km.at(6.0) - 0.75).abs() < 1e-12);
//! ```

use std::fmt;

/// Two-sided 95% normal quantile (`z_{0.975}`) used for the confidence intervals.
const Z_95: f64 = 1.959_963_984_540_054;

/// Survival threshold that defines the Kaplan-Meier median.
const MEDIAN_THRESHOLD: f64 = 0.5;

/// How far above [`MEDIAN_THRESHOLD`] a curve still counts as being at it: the product of the
/// steps is rounded, and one that is exactly 0.5 can come out a little higher.
const MEDIAN_SLACK: f64 = 1e-9;

/// Newton-Raphson iteration cap for [`cox_proportional_hazards`].
const COX_MAX_ITER: u32 = 50;

/// Convergence tolerance on the largest Newton step for [`cox_proportional_hazards`].
const COX_TOL: f64 = 1e-10;

/// Largest `|beta_k|` accepted by [`cox_proportional_hazards`] (a hazard ratio near `e^20`).
/// Larger values are treated as divergence, the signature of perfect separation.
const COX_MAX_ABS_COEF: f64 = 20.0;

/// Convergence tolerance for the incomplete-gamma expansions.
const GAMMA_EPS: f64 = 1e-15;

/// Iteration cap for the incomplete-gamma expansions (both converge far sooner).
const GAMMA_MAX_ITER: u32 = 1_000;

/// Tiny floor that keeps the Lentz continued fraction away from division by zero.
const GAMMA_FPMIN: f64 = 1e-300;

/// Errors raised by the survival and multiple-testing routines.
#[derive(Debug, Clone, PartialEq)]
pub enum StatsError {
    /// The input slice was empty.
    EmptyInput,
    /// `times` and `events` have different lengths.
    LengthMismatch {
        /// Length of the time vector.
        times: usize,
        /// Length of the event vector.
        events: usize,
    },
    /// A time was NaN, infinite, or negative.
    InvalidTime {
        /// Position of the offending time.
        index: usize,
        /// The offending value.
        value: f64,
    },
    /// A p-value was NaN, infinite, or outside `[0, 1]`.
    InvalidPValue {
        /// Position of the offending p-value.
        index: usize,
        /// The offending value.
        value: f64,
    },
    /// No subject has an observed event, so no hazard can be estimated.
    NoEvents,
    /// The covariate matrix has a different number of rows than `times`.
    CovariateLengthMismatch {
        /// Number of covariate rows supplied.
        rows: usize,
        /// Number of subjects (length of `times`).
        expected: usize,
    },
    /// A covariate row has a different width than the first row.
    CovariateWidthMismatch {
        /// Position of the offending row.
        row: usize,
        /// Width of the first row.
        expected: usize,
        /// Width of the offending row.
        got: usize,
    },
    /// A covariate was NaN or infinite.
    InvalidCovariate {
        /// Row of the offending covariate.
        row: usize,
        /// Column of the offending covariate.
        column: usize,
        /// The offending value.
        value: f64,
    },
    /// Newton-Raphson did not reach a finite fixed point, or the information matrix was
    /// singular or not positive definite (a non-positive or non-finite variance). Perfect
    /// separation is the usual cause: the estimate diverges.
    NonConvergence {
        /// Iteration at which the fit was abandoned.
        iterations: u32,
    },
}

impl fmt::Display for StatsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "input must not be empty"),
            Self::LengthMismatch { times, events } => write!(
                f,
                "times and events must have equal length (got {times} and {events})"
            ),
            Self::InvalidTime { index, value } => write!(
                f,
                "time at index {index} must be finite and non-negative (got {value})"
            ),
            Self::InvalidPValue { index, value } => write!(
                f,
                "p-value at index {index} must lie in [0, 1] (got {value})"
            ),
            Self::NoEvents => write!(f, "at least one event is required"),
            Self::CovariateLengthMismatch { rows, expected } => write!(
                f,
                "covariate matrix must have one row per subject (got {rows}, expected {expected})"
            ),
            Self::CovariateWidthMismatch { row, expected, got } => write!(
                f,
                "covariate row {row} must have {expected} columns (got {got})"
            ),
            Self::InvalidCovariate { row, column, value } => write!(
                f,
                "covariate at row {row}, column {column} must be finite (got {value})"
            ),
            Self::NonConvergence { iterations } => write!(
                f,
                "Newton-Raphson did not converge after {iterations} iterations (perfect separation, or a singular or non-positive-definite information matrix?)"
            ),
        }
    }
}

impl std::error::Error for StatsError {}

/// One distinct event time in a Kaplan-Meier estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct KaplanMeierStep {
    /// Distinct event time `t_i`.
    pub time: f64,
    /// Number at risk just before `t_i` (events and censorings at `t_i` included).
    pub at_risk: usize,
    /// Number of events `d_i` at `t_i`.
    pub events: usize,
    /// Number censored in `[t_i, t_{i+1})` (to infinity for the last event time).
    pub censored: usize,
    /// Product-limit survival estimate `S(t_i)`.
    pub survival: f64,
    /// Greenwood standard error of `S(t_i)`.
    pub std_err: f64,
    /// Lower 95% confidence limit, clamped to `[0, 1]`.
    pub ci_lower: f64,
    /// Upper 95% confidence limit, clamped to `[0, 1]`.
    pub ci_upper: f64,
}

/// Result of a Kaplan-Meier estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct KaplanMeierResult {
    /// One step per distinct event time, in ascending time order.
    pub steps: Vec<KaplanMeierStep>,
    /// Smallest event time with `S(t) <= 0.5`, or `None` if the curve stays above 0.5.
    pub median_survival: Option<f64>,
}

impl KaplanMeierResult {
    /// Right-continuous step function `S(t)`; returns `1.0` before the first event,
    /// or `f64::NAN` when `t` is NaN.
    pub fn at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let idx = self.steps.partition_point(|s| s.time <= t);
        if idx == 0 {
            1.0
        } else {
            self.steps[idx - 1].survival
        }
    }
}

/// Result of a two-group log-rank test.
#[derive(Debug, Clone, PartialEq)]
pub struct LogRankResult {
    /// Chi-square statistic on one degree of freedom (`0.0` if the variance is zero).
    pub chi_square: f64,
    /// Degrees of freedom (always `1`).
    pub df: usize,
    /// Upper-tail chi-square p-value (`1.0` if the variance is zero).
    pub p_value: f64,
    /// Observed events in group A.
    pub observed_a: f64,
    /// Expected events in group A under the null.
    pub expected_a: f64,
    /// Observed events in group B.
    pub observed_b: f64,
    /// Expected events in group B under the null.
    pub expected_b: f64,
    /// Hypergeometric (Mantel-Haenszel) variance of `O_A - E_A`.
    pub variance: f64,
}

/// Kaplan-Meier product-limit estimator with Greenwood variance.
///
/// `events[i] == true` marks an observed event; `false` marks right-censoring.
/// At a tied time, events are processed before censorings, so a subject censored
/// at `t_i` still counts as at risk at `t_i`.
///
/// The median is the first event time with a curve of at most 0.5. Because the product is rounded,
/// a curve of up to 0.5 + 1e-9 counts as 0.5. With censoring a true curve can lie above 0.5 by less
/// than 1e-9, and is then taken for 0.5 too; without censoring that needs more than 200 million
/// subjects. Where the curve is exactly 0.5 other packages give the middle of two event times.
///
/// # Errors
///
/// Returns [`StatsError::EmptyInput`], [`StatsError::LengthMismatch`], or
/// [`StatsError::InvalidTime`] for malformed input.
pub fn kaplan_meier(times: &[f64], events: &[bool]) -> Result<KaplanMeierResult, StatsError> {
    validate_group(times, events)?;
    let groups = time_groups(times, events);
    let censored = censored_until_next_event(&groups);

    let mut steps = Vec::new();
    let mut survival = 1.0_f64;
    let mut greenwood = 0.0_f64;
    for (g, group) in groups.iter().enumerate() {
        if group.deaths == 0 {
            continue;
        }
        let n = group.at_risk as f64;
        let d = group.deaths as f64;
        survival *= (n - d) / n;
        // When n == d the curve drops to zero; the Greenwood term is then undefined
        // but multiplied by S = 0 everywhere after, so it is simply not accumulated.
        if group.at_risk > group.deaths {
            greenwood += d / (n * (n - d));
        }
        let std_err = (survival * survival * greenwood).sqrt();
        steps.push(KaplanMeierStep {
            time: group.time,
            at_risk: group.at_risk,
            events: group.deaths,
            censored: censored[g],
            survival,
            std_err,
            ci_lower: (survival - Z_95 * std_err).clamp(0.0, 1.0),
            ci_upper: (survival + Z_95 * std_err).clamp(0.0, 1.0),
        });
    }
    let median_survival = steps
        .iter()
        .find(|s| s.survival <= MEDIAN_THRESHOLD + MEDIAN_SLACK)
        .map(|s| s.time);
    Ok(KaplanMeierResult {
        steps,
        median_survival,
    })
}

/// Two-group Mantel-Haenszel log-rank test.
///
/// At each distinct pooled event time with `N` subjects at risk and `D` events,
/// the expected group-A count is `n_A D / N` and the hypergeometric variance is
/// `n_A n_B D (N - D) / (N^2 (N - 1))`. The statistic is
/// `(O_A - E_A)^2 / Var`, compared against a chi-square distribution with one
/// degree of freedom.
///
/// # Errors
///
/// Returns the same validation errors as [`kaplan_meier`], checked on each group.
pub fn log_rank_test(
    times_a: &[f64],
    events_a: &[bool],
    times_b: &[f64],
    events_b: &[bool],
) -> Result<LogRankResult, StatsError> {
    validate_group(times_a, events_a)?;
    validate_group(times_b, events_b)?;
    let a = sorted_pairs(times_a, events_a);
    let b = sorted_pairs(times_b, events_b);

    let mut tally = LogRankTally::default();
    let (mut ptr_a, mut ptr_b) = (0_usize, 0_usize);
    for t in pooled_event_times(&a, &b) {
        let (n_a, d_a) = step_counts(&a, &mut ptr_a, t);
        let (n_b, d_b) = step_counts(&b, &mut ptr_b, t);
        tally.add(n_a, n_b, d_a, d_b);
    }
    Ok(tally.finish())
}

/// Result of a Cox proportional hazards fit.
#[derive(Debug, Clone, PartialEq)]
pub struct CoxResult {
    /// Maximum partial-likelihood estimate `beta_k`, one per covariate column.
    pub coefficients: Vec<f64>,
    /// Standard errors `sqrt([I(beta)^-1]_kk)` from the observed information.
    pub std_errors: Vec<f64>,
    /// Log partial likelihood at the estimate (Breslow form).
    pub log_partial_likelihood: f64,
    /// Newton-Raphson iterations taken to reach the tolerance.
    pub iterations: u32,
}

/// Cox proportional hazards regression by Newton-Raphson on the Breslow partial likelihood.
///
/// For each distinct event time `t` with `d` tied events and risk set `R(t)`, the
/// partial likelihood contributes `sum_{i in D(t)} x_i' beta - d ln sum_{j in R(t)} exp(x_j' beta)`.
/// Breslow's approximation gives every tied event the same full risk-set denominator.
/// Subjects censored at `t` remain in `R(t)`.
///
/// `covariates[i]` is the row of covariates for subject `i`; every row has the same width.
///
/// Each risk set is accumulated relative to its own largest linear predictor, so a risk set
/// whose members all sit far below the global maximum does not underflow.
///
/// The fit is reported as [`StatsError::NonConvergence`] as soon as any `|beta_k|` exceeds 20
/// (a hazard ratio beyond `e^20`, about `4.85e8`). That is the signature of perfect
/// separation, but it also rejects a genuine finite maximum-likelihood estimate larger than
/// that: rescale such a covariate (for example standardise it) before fitting. The reported
/// log partial likelihood, standard errors and information are those at the last Newton
/// iterate before the final step, which differs from the converged `beta` by less than `1e-10`.
///
/// # Errors
///
/// Returns the validation errors of [`kaplan_meier`] for `times`/`events`, plus
/// [`StatsError::CovariateLengthMismatch`], [`StatsError::CovariateWidthMismatch`],
/// [`StatsError::InvalidCovariate`] and [`StatsError::NoEvents`]. A covariate matrix with no
/// columns yields [`StatsError::EmptyInput`]. Returns [`StatsError::NonConvergence`] when the
/// iteration does not settle: perfect separation, `|beta_k| > 20`, a singular or
/// non-positive-definite information matrix, a non-finite term or step, or more than 50
/// iterations. A non-positive or non-finite variance is reported as this error, never as a
/// NaN standard error.
pub fn cox_proportional_hazards(
    times: &[f64],
    events: &[bool],
    covariates: &[Vec<f64>],
) -> Result<CoxResult, StatsError> {
    cox_newton(times, events, covariates, COX_MAX_ITER)
}

/// Newton-Raphson driver behind [`cox_proportional_hazards`], with the iteration cap explicit.
fn cox_newton(
    times: &[f64],
    events: &[bool],
    covariates: &[Vec<f64>],
    max_iter: u32,
) -> Result<CoxResult, StatsError> {
    validate_group(times, events)?;
    let p = validate_covariates(times.len(), covariates)?;
    if !events.contains(&true) {
        return Err(StatsError::NoEvents);
    }
    let order = descending_time_order(times);
    let mut beta = vec![0.0_f64; p];
    for iter in 1..=max_iter {
        let fail = StatsError::NonConvergence { iterations: iter };
        let fit =
            breslow_terms(times, events, covariates, &beta, &order).ok_or_else(|| fail.clone())?;
        let inv = invert(&fit.information).ok_or_else(|| fail.clone())?;
        let step = mat_vec(&inv, &fit.score);
        let max_step = max_abs_step(&step).ok_or_else(|| fail.clone())?;
        for (b, s) in beta.iter_mut().zip(&step) {
            *b += s;
        }
        // Under separation the steps shrink while beta runs off, so the step test alone
        // would report a divergent fit as converged.
        if beta.iter().any(|b| b.abs() > COX_MAX_ABS_COEF) {
            return Err(fail);
        }
        if max_step < COX_TOL {
            let std_errors = standard_errors(&inv).ok_or_else(|| fail.clone())?;
            return Ok(CoxResult {
                coefficients: beta,
                std_errors,
                log_partial_likelihood: fit.loglik,
                iterations: iter,
            });
        }
    }
    Err(StatsError::NonConvergence {
        iterations: max_iter,
    })
}

/// Largest `|step_k|`, or `None` if any component is NaN or infinite.
///
/// A plain `fold(f64::max)` would drop a NaN, so the finiteness check is explicit.
fn max_abs_step(step: &[f64]) -> Option<f64> {
    if step.iter().any(|s| !s.is_finite()) {
        return None;
    }
    Some(step.iter().fold(0.0_f64, |m, s| m.max(s.abs())))
}

/// Standard errors `sqrt(inv[k][k])` from the diagonal of the inverse information matrix.
///
/// Returns `None` if any diagonal entry is NaN, infinite, zero or negative. A non-positive or
/// non-finite variance is reported as [`StatsError::NonConvergence`] by the caller, never as a
/// NaN standard error.
fn standard_errors(inv: &[Vec<f64>]) -> Option<Vec<f64>> {
    inv.iter()
        .enumerate()
        .map(|(k, row)| {
            let variance = row[k];
            if variance.is_finite() && variance > 0.0 {
                Some(variance.sqrt())
            } else {
                None
            }
        })
        .collect()
}

/// Benjamini-Hochberg adjusted p-values (step-up FDR control).
///
/// Matches R's `p.adjust(p, method = "BH")`. The output is in the same order as
/// the input. An empty slice yields an empty vector.
///
/// # Errors
///
/// Returns [`StatsError::InvalidPValue`] if any p-value is NaN, infinite, or
/// outside `[0, 1]`.
pub fn benjamini_hochberg(p_values: &[f64]) -> Result<Vec<f64>, StatsError> {
    if let Some((index, &value)) = p_values
        .iter()
        .enumerate()
        .find(|&(_, &p)| !p.is_finite() || !(0.0..=1.0).contains(&p))
    {
        return Err(StatsError::InvalidPValue { index, value });
    }

    let m = p_values.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| p_values[i].total_cmp(&p_values[j]).then(i.cmp(&j)));

    let mut adjusted = vec![0.0_f64; m];
    let mut running_min = f64::INFINITY;
    // Walk from the largest p-value down so the cumulative minimum is monotone.
    for rank in (1..=m).rev() {
        let idx = order[rank - 1];
        let raw = p_values[idx] * m as f64 / rank as f64;
        running_min = running_min.min(raw);
        adjusted[idx] = running_min.clamp(0.0, 1.0);
    }
    Ok(adjusted)
}

/// Validates one (times, events) group: non-empty, equal lengths, finite non-negative times.
fn validate_group(times: &[f64], events: &[bool]) -> Result<(), StatsError> {
    if times.is_empty() {
        return Err(StatsError::EmptyInput);
    }
    if times.len() != events.len() {
        return Err(StatsError::LengthMismatch {
            times: times.len(),
            events: events.len(),
        });
    }
    if let Some((index, &value)) = times
        .iter()
        .enumerate()
        .find(|&(_, &t)| !t.is_finite() || t < 0.0)
    {
        return Err(StatsError::InvalidTime { index, value });
    }
    Ok(())
}

/// Validates the covariate matrix against `n` subjects and returns its width `p >= 1`.
fn validate_covariates(n: usize, covariates: &[Vec<f64>]) -> Result<usize, StatsError> {
    if covariates.len() != n {
        return Err(StatsError::CovariateLengthMismatch {
            rows: covariates.len(),
            expected: n,
        });
    }
    let p = covariates.first().map_or(0, Vec::len);
    if p == 0 {
        return Err(StatsError::EmptyInput);
    }
    for (row, x) in covariates.iter().enumerate() {
        if x.len() != p {
            return Err(StatsError::CovariateWidthMismatch {
                row,
                expected: p,
                got: x.len(),
            });
        }
        if let Some((column, &value)) = x.iter().enumerate().find(|&(_, v)| !v.is_finite()) {
            return Err(StatsError::InvalidCovariate { row, column, value });
        }
    }
    Ok(p)
}

/// Subject indices sorted by descending time (ties broken by index, so the order is fixed).
fn descending_time_order(times: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&i, &j| times[j].total_cmp(&times[i]).then(i.cmp(&j)));
    order
}

/// Breslow log partial likelihood, score and observed information at one `beta`.
#[derive(Debug)]
struct BreslowTerms {
    loglik: f64,
    score: Vec<f64>,
    information: Vec<Vec<f64>>,
}

/// Evaluates the Breslow terms in one pass over the descending-time order.
///
/// The risk set for a time `t` is every subject with time `>= t`, so the running sums
/// `S0 = sum w`, `S1 = sum w x`, `S2 = sum w x x'` (with `w = exp(eta - shift)`, where `shift`
/// is the largest `eta` in the current risk set) are accumulated as the walk advances.
/// Returns `None` if any term is non-finite (separation or overflow).
fn breslow_terms(
    times: &[f64],
    events: &[bool],
    covariates: &[Vec<f64>],
    beta: &[f64],
    order: &[usize],
) -> Option<BreslowTerms> {
    let p = beta.len();
    let eta: Vec<f64> = covariates
        .iter()
        .map(|x| x.iter().zip(beta).map(|(a, b)| a * b).sum())
        .collect();
    let mut out = BreslowTerms {
        loglik: 0.0,
        score: vec![0.0; p],
        information: vec![vec![0.0; p]; p],
    };
    let mut sums = RiskSums::new(p);
    let mut pos = 0;
    while pos < order.len() {
        let t = times[order[pos]];
        let end = pos + order[pos..].iter().take_while(|&&i| times[i] == t).count();
        for &i in &order[pos..end] {
            sums.add(eta[i], &covariates[i]);
        }
        let tied: Vec<(f64, &[f64])> = order[pos..end]
            .iter()
            .filter(|&&i| events[i])
            .map(|&i| (eta[i], covariates[i].as_slice()))
            .collect();
        if !tied.is_empty() {
            add_tied_events(&mut out, &tied, &sums);
        }
        pos = end;
    }
    let finite = out.loglik.is_finite()
        && out.score.iter().all(|v| v.is_finite())
        && out.information.iter().flatten().all(|v| v.is_finite());
    finite.then_some(out)
}

/// Running risk-set sums `S0 = sum w`, `S1 = sum w x`, `S2 = sum w x x'` for the Breslow walk,
/// with `w = exp(eta - shift)` and `shift` the largest `eta` added so far. The member with the
/// largest `eta` always has weight 1, so `s0 >= 1` and the sums cannot underflow to zero.
struct RiskSums {
    shift: f64,
    s0: f64,
    s1: Vec<f64>,
    s2: Vec<Vec<f64>>,
}

impl RiskSums {
    fn new(p: usize) -> Self {
        Self {
            shift: f64::NEG_INFINITY,
            s0: 0.0,
            s1: vec![0.0; p],
            s2: vec![vec![0.0; p]; p],
        }
    }

    /// Re-expresses the sums relative to the larger linear predictor `eta`.
    fn raise_shift(&mut self, eta: f64) {
        let scale = (self.shift - eta).exp();
        self.s0 *= scale;
        for v in self.s1.iter_mut().chain(self.s2.iter_mut().flatten()) {
            *v *= scale;
        }
        self.shift = eta;
    }

    /// Adds one subject with linear predictor `eta` and covariate row `x`.
    fn add(&mut self, eta: f64, x: &[f64]) {
        if eta > self.shift {
            self.raise_shift(eta);
        }
        let w = (eta - self.shift).exp();
        self.s0 += w;
        for (s1, &xa) in self.s1.iter_mut().zip(x) {
            *s1 += w * xa;
        }
        for (row, &xa) in self.s2.iter_mut().zip(x) {
            for (cell, &xb) in row.iter_mut().zip(x) {
                *cell += w * xa * xb;
            }
        }
    }
}

/// Adds the Breslow terms for the events tied at one time. `tied` holds `(eta, x)` per event,
/// and every tied event shares the full risk-set denominator in `sums`.
fn add_tied_events(out: &mut BreslowTerms, tied: &[(f64, &[f64])], sums: &RiskSums) {
    let d = tied.len() as f64;
    let s0 = sums.s0;
    for &(eta_i, x) in tied {
        out.loglik += eta_i;
        for (sc, &xa) in out.score.iter_mut().zip(x) {
            *sc += xa;
        }
    }
    out.loglik -= d * (s0.ln() + sums.shift);
    for (sc, s1a) in out.score.iter_mut().zip(&sums.s1) {
        *sc -= d * s1a / s0;
    }
    for ((info_row, s2_row), s1a) in out.information.iter_mut().zip(&sums.s2).zip(&sums.s1) {
        for ((cell, s2ab), s1b) in info_row.iter_mut().zip(s2_row).zip(&sums.s1) {
            *cell += d * (s2ab / s0 - s1a * s1b / (s0 * s0));
        }
    }
}

/// Inverts a small square matrix by Gauss-Jordan elimination with partial pivoting.
///
/// Returns `None` when a pivot is zero or non-finite, i.e. the matrix is singular.
fn invert(m: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let p = m.len();
    let mut a: Vec<Vec<f64>> = m.to_vec();
    let mut inv: Vec<Vec<f64>> = (0..p)
        .map(|i| (0..p).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    for col in 0..p {
        let pivot_row = largest_pivot(&a, col)?;
        a.swap(col, pivot_row);
        inv.swap(col, pivot_row);
        eliminate_column(&mut a, &mut inv, col);
    }
    Some(inv)
}

/// Row of the largest-magnitude entry in column `col` at or below the diagonal, or `None`
/// if that entry is zero or non-finite.
fn largest_pivot(a: &[Vec<f64>], col: usize) -> Option<usize> {
    let row = (col..a.len()).max_by(|&r, &s| a[r][col].abs().total_cmp(&a[s][col].abs()))?;
    let mag = a[row][col].abs();
    (mag != 0.0 && mag.is_finite()).then_some(row)
}

/// Scales pivot row `col` to a unit pivot, then clears column `col` from every other row.
fn eliminate_column(a: &mut [Vec<f64>], inv: &mut [Vec<f64>], col: usize) {
    let piv = a[col][col];
    for v in a[col].iter_mut().chain(inv[col].iter_mut()) {
        *v /= piv;
    }
    let (arow, irow) = (a[col].clone(), inv[col].clone());
    for (r, (ar, ir)) in a.iter_mut().zip(inv.iter_mut()).enumerate() {
        if r == col {
            continue;
        }
        let f = ar[col];
        for (x, y) in ar.iter_mut().zip(&arow) {
            *x -= f * y;
        }
        for (x, y) in ir.iter_mut().zip(&irow) {
            *x -= f * y;
        }
    }
}

/// Multiplies a square matrix by a vector.
fn mat_vec(m: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    m.iter()
        .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
        .collect()
}

/// Summary of all subjects sharing one distinct observed time.
#[derive(Debug, Clone, Copy)]
struct TimeGroup {
    time: f64,
    /// Subjects still under observation just before `time`.
    at_risk: usize,
    /// Events occurring exactly at `time`.
    deaths: usize,
    /// Censorings occurring exactly at `time`.
    censored_here: usize,
}

/// Groups subjects by distinct time, in ascending order.
fn time_groups(times: &[f64], events: &[bool]) -> Vec<TimeGroup> {
    let sorted = sorted_pairs(times, events);
    let n = sorted.len();
    let mut groups = Vec::new();
    let mut pos = 0;
    while pos < n {
        let time = sorted[pos].0;
        let mut group = TimeGroup {
            time,
            at_risk: n - pos,
            deaths: 0,
            censored_here: 0,
        };
        while pos < n && sorted[pos].0 == time {
            if sorted[pos].1 {
                group.deaths += 1;
            } else {
                group.censored_here += 1;
            }
            pos += 1;
        }
        groups.push(group);
    }
    groups
}

/// For each group, counts censorings in `[t_g, t_next_event)`, indexed like `groups`.
///
/// Only meaningful for event groups; other entries are unused by callers.
fn censored_until_next_event(groups: &[TimeGroup]) -> Vec<usize> {
    let mut out = vec![0_usize; groups.len()];
    let mut pending = 0_usize;
    for (g, group) in groups.iter().enumerate().rev() {
        if group.deaths > 0 {
            out[g] = group.censored_here + pending;
            pending = 0;
        } else {
            pending += group.censored_here;
        }
    }
    out
}

/// Pairs each time with its event flag, sorted by time.
fn sorted_pairs(times: &[f64], events: &[bool]) -> Vec<(f64, bool)> {
    let mut pairs: Vec<(f64, bool)> = times.iter().copied().zip(events.iter().copied()).collect();
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    pairs
}

/// Sorted, de-duplicated union of event times across both groups.
fn pooled_event_times(a: &[(f64, bool)], b: &[(f64, bool)]) -> Vec<f64> {
    let mut times: Vec<f64> = a
        .iter()
        .chain(b.iter())
        .filter(|(_, e)| *e)
        .map(|(t, _)| *t)
        .collect();
    times.sort_by(f64::total_cmp);
    times.dedup();
    times
}

/// At-risk and death counts for one group at time `t`, advancing `ptr` monotonically.
fn step_counts(sorted: &[(f64, bool)], ptr: &mut usize, t: f64) -> (usize, usize) {
    while *ptr < sorted.len() && sorted[*ptr].0 < t {
        *ptr += 1;
    }
    let at_risk = sorted.len() - *ptr;
    let mut end = *ptr;
    let mut deaths = 0;
    while end < sorted.len() && sorted[end].0 == t {
        if sorted[end].1 {
            deaths += 1;
        }
        end += 1;
    }
    *ptr = end;
    (at_risk, deaths)
}

/// Running totals for the log-rank statistic.
#[derive(Debug, Default)]
struct LogRankTally {
    observed_a: f64,
    expected_a: f64,
    observed_b: f64,
    total_deaths: f64,
    variance: f64,
}

impl LogRankTally {
    /// Adds one distinct event time with `n_a`/`n_b` at risk and `d_a`/`d_b` deaths.
    fn add(&mut self, n_a: usize, n_b: usize, d_a: usize, d_b: usize) {
        let (na, nb) = (n_a as f64, n_b as f64);
        let (da, db) = (d_a as f64, d_b as f64);
        let (total, dt) = (na + nb, da + db);
        self.observed_a += da;
        self.observed_b += db;
        self.total_deaths += dt;
        self.expected_a += na * dt / total;
        if total > 1.0 {
            self.variance += na * nb * dt * (total - dt) / (total * total * (total - 1.0));
        }
    }

    fn finish(self) -> LogRankResult {
        let expected_b = self.total_deaths - self.expected_a;
        let (chi_square, p_value) = if self.variance == 0.0 {
            (0.0, 1.0)
        } else {
            let diff = self.observed_a - self.expected_a;
            let chi = diff * diff / self.variance;
            (chi, chi_square_sf_df1(chi))
        };
        LogRankResult {
            chi_square,
            df: 1,
            p_value,
            observed_a: self.observed_a,
            expected_a: self.expected_a,
            observed_b: self.observed_b,
            expected_b,
            variance: self.variance,
        }
    }
}

/// Upper-tail probability of a chi-square variate with one degree of freedom.
///
/// Equals `erfc(sqrt(x / 2))`, computed as the regularized upper incomplete gamma
/// `Q(1/2, x/2)` with a power series below the mean and a Lentz continued fraction above it.
fn chi_square_sf_df1(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    regularized_gamma_q_half(x / 2.0)
}

/// `Q(1/2, x)` for `x > 0`.
fn regularized_gamma_q_half(x: f64) -> f64 {
    if x < 1.5 {
        1.0 - gamma_p_half_series(x)
    } else {
        gamma_q_half_continued_fraction(x)
    }
}

/// `ln(x^a e^-x / Gamma(a))` for `a = 1/2`, with `Gamma(1/2) = sqrt(pi)`.
fn ln_half_prefactor(x: f64) -> f64 {
    -x + 0.5 * x.ln() - 0.5 * std::f64::consts::PI.ln()
}

/// Regularized lower incomplete gamma `P(1/2, x)` by its power series.
fn gamma_p_half_series(x: f64) -> f64 {
    let a = 0.5_f64;
    let mut ap = a;
    let mut del = 1.0 / a;
    let mut sum = del;
    for _ in 0..GAMMA_MAX_ITER {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * GAMMA_EPS {
            break;
        }
    }
    sum * ln_half_prefactor(x).exp()
}

/// Regularized upper incomplete gamma `Q(1/2, x)` by the modified Lentz continued fraction.
fn gamma_q_half_continued_fraction(x: f64) -> f64 {
    let a = 0.5_f64;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / GAMMA_FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=GAMMA_MAX_ITER {
        let i = f64::from(i);
        let an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < GAMMA_FPMIN {
            d = GAMMA_FPMIN;
        }
        c = b + an / c;
        if c.abs() < GAMMA_FPMIN {
            c = GAMMA_FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < GAMMA_EPS {
            break;
        }
    }
    h * ln_half_prefactor(x).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Absolute tolerance for values quoted to ~9 significant digits.
    const TOL: f64 = 1e-9;

    /// Gehan (1965) 6-MP maintenance arm: 21 patients, 9 relapses (`true`).
    /// Censoring pattern per the Freireich (1963) / Kleinbaum-Klein tabulation.
    fn gehan_6mp() -> (Vec<f64>, Vec<bool>) {
        let rows: [(f64, bool); 21] = [
            (6.0, true),
            (6.0, true),
            (6.0, true),
            (6.0, false),
            (7.0, true),
            (9.0, false),
            (10.0, true),
            (10.0, false),
            (11.0, false),
            (13.0, true),
            (16.0, true),
            (17.0, false),
            (19.0, false),
            (20.0, false),
            (22.0, true),
            (23.0, true),
            (25.0, false),
            (32.0, false),
            (32.0, false),
            (34.0, false),
            (35.0, false),
        ];
        rows.iter().copied().unzip()
    }

    /// Gehan placebo arm: 21 events, no censoring.
    fn gehan_placebo() -> (Vec<f64>, Vec<bool>) {
        let times = vec![
            1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 8.0, 8.0, 8.0, 8.0, 11.0, 11.0, 12.0,
            12.0, 15.0, 17.0, 22.0, 23.0,
        ];
        let events = vec![true; times.len()];
        (times, events)
    }

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (tol {tol})"
        );
    }

    // ---- Kaplan-Meier: Gehan 6-MP textbook worked example -------------------

    #[test]
    fn km_gehan_6mp_risk_set_and_events_per_time() {
        let (t, e) = gehan_6mp();
        let km = kaplan_meier(&t, &e).expect("valid Gehan data");
        // (time, n_i, d_i, censored in [t_i, t_{i+1}))
        let expected = [
            (6.0, 21, 3, 1),
            (7.0, 17, 1, 1),
            (10.0, 15, 1, 2),
            (13.0, 12, 1, 0),
            (16.0, 11, 1, 3),
            (22.0, 7, 1, 0),
            (23.0, 6, 1, 5),
        ];
        assert_eq!(km.steps.len(), expected.len());
        for (step, (time, n, d, c)) in km.steps.iter().zip(expected) {
            assert_eq!(step.time, time);
            assert_eq!(step.at_risk, n, "n at t={time}");
            assert_eq!(step.events, d, "d at t={time}");
            assert_eq!(step.censored, c, "censored at t={time}");
        }
    }

    #[test]
    fn km_gehan_6mp_survival_and_greenwood_se() {
        let (t, e) = gehan_6mp();
        let km = kaplan_meier(&t, &e).expect("valid Gehan data");
        // S(t_i) = prod (1 - d_j/n_j); SE via Greenwood with the exact fractions.
        let s6 = 18.0 / 21.0;
        let s7 = s6 * 16.0 / 17.0;
        let s10 = s7 * 14.0 / 15.0;
        let s13 = s10 * 11.0 / 12.0;
        let s16 = s13 * 10.0 / 11.0;
        let s22 = s16 * 6.0 / 7.0;
        let s23 = s22 * 5.0 / 6.0;
        let survivals = [s6, s7, s10, s13, s16, s22, s23];
        for (step, s) in km.steps.iter().zip(survivals) {
            assert_close(step.survival, s, TOL);
        }
        // Greenwood sum at t=6: 3/(21*18); at t=23 it is the full running sum.
        let g6: f64 = 3.0 / (21.0 * 18.0);
        assert_close(km.steps[0].std_err, s6 * g6.sqrt(), TOL);
        assert_close(km.steps[0].std_err, 0.076_360_354_832_12, 1e-9);
        assert_close(km.steps[6].survival, 0.448_179_271_708_68, 1e-9);
        assert_close(km.steps[6].std_err, 0.134_591_456_755_76, 1e-9);
    }

    #[test]
    fn km_gehan_6mp_median_and_step_function() {
        let (t, e) = gehan_6mp();
        let km = kaplan_meier(&t, &e).expect("valid Gehan data");
        // S(22) = 0.5378 > 0.5 and S(23) = 0.4482 <= 0.5, so the median is 23.
        assert_eq!(km.median_survival, Some(23.0));
        assert_close(km.at(0.0), 1.0, TOL);
        assert_close(km.at(5.999), 1.0, TOL);
        assert_close(km.at(6.0), km.steps[0].survival, TOL);
        assert_close(km.at(21.9), km.steps[4].survival, TOL);
        assert_close(km.at(1_000.0), km.steps[6].survival, TOL);
    }

    /// FALSIFY-KAPLAN-MEIER-001: the median of each row of the table in the Lean file, where the
    /// rows are proved for exact numbers. The time of an event is its place in the row.
    #[test]
    fn falsify_kaplan_meier_001_the_median_is_that_of_the_lean_table() {
        type Row = (usize, Vec<(usize, usize)>, usize, Vec<usize>);
        let lean = include_str!("../../../aprender-contracts-staging/lean/ProvableContracts/Theorems/Statistics/KaplanMeier.lean");
        let table = lean.split("\ndef cases :").nth(1).expect("the table");
        let table = table.split(":=\n").nth(1).expect("its rows");
        let table = table.split("\n\n").next().expect("its end");
        let table = table.replace('(', "[").replace(')', "]");
        let rows: Vec<Row> = serde_json::from_str(&table).expect("rows of numbers");
        assert_eq!(rows.len(), 9);
        let mut wrong = Vec::new();
        for (subjects, mut groups, singles, median) in rows {
            groups.extend(vec![(1, 0); singles]);
            let (mut times, mut events) = (Vec::new(), Vec::new());
            for (place, (deaths, censored)) in (1_u32..).zip(&groups) {
                times.extend(vec![f64::from(place); deaths + censored]);
                events.extend(vec![true; *deaths]);
                events.extend(vec![false; *censored]);
            }
            assert_eq!(times.len(), subjects);
            let km = kaplan_meier(&times, &events).expect("valid data");
            let found: Vec<usize> = km.median_survival.iter().map(|t| *t as usize).collect();
            if found != median {
                wrong.push(format!(
                    "{subjects} subjects: {found:?}, right is {median:?}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn km_at_nan_returns_nan() {
        let km = kaplan_meier(&[1.0, 2.0], &[true, true]).expect("valid");
        assert!(km.at(f64::NAN).is_nan());
        let empty = kaplan_meier(&[1.0, 2.0], &[false, false]).expect("valid");
        assert!(empty.at(f64::NAN).is_nan());
    }

    #[test]
    fn km_gehan_placebo_median_is_eight() {
        let (t, e) = gehan_placebo();
        let km = kaplan_meier(&t, &e).expect("valid placebo data");
        // S(5) = 0.571 > 0.5; the four deaths at t=8 drop S to 0.381 <= 0.5.
        assert_eq!(km.median_survival, Some(8.0));
        assert_close(km.steps[0].survival, 19.0 / 21.0, TOL); // two deaths at t=1
        assert_eq!(km.steps.last().map(|s| s.survival), Some(0.0));
    }

    #[test]
    fn km_confidence_interval_is_clamped_and_ordered() {
        let (t, e) = gehan_6mp();
        let km = kaplan_meier(&t, &e).expect("valid Gehan data");
        for s in &km.steps {
            assert!((0.0..=1.0).contains(&s.ci_lower));
            assert!((0.0..=1.0).contains(&s.ci_upper));
            assert!(s.ci_lower <= s.survival + TOL);
            assert!(s.ci_upper + TOL >= s.survival);
        }
        // Lower limit at t=23 is S - z*SE.
        let last = &km.steps[6];
        assert_close(last.ci_lower, last.survival - Z_95 * last.std_err, TOL);
    }

    #[test]
    fn km_all_censored_is_one_with_no_median() {
        let km = kaplan_meier(&[1.0, 2.0, 5.0], &[false, false, false]).expect("valid");
        assert!(km.steps.is_empty());
        assert_eq!(km.median_survival, None);
        assert_close(km.at(100.0), 1.0, 0.0);
    }

    #[test]
    fn km_all_events_at_same_time_has_no_nan() {
        // n == d at the only event time: survival drops to 0 and SE must be 0, not NaN.
        let km = kaplan_meier(&[3.0, 3.0, 3.0], &[true, true, true]).expect("valid");
        assert_eq!(km.steps.len(), 1);
        let step = &km.steps[0];
        assert_eq!(step.at_risk, 3);
        assert_eq!(step.events, 3);
        assert_close(step.survival, 0.0, 0.0);
        assert_close(step.std_err, 0.0, 0.0);
        assert!(step.std_err.is_finite());
        assert_eq!(km.median_survival, Some(3.0));
    }

    #[test]
    fn km_tie_between_event_and_censoring_counts_censored_as_at_risk() {
        // Events are processed before censorings at the same time.
        // Four subjects: two events and one censoring at t=2, one event at t=4.
        let km = kaplan_meier(&[2.0, 2.0, 2.0, 4.0], &[true, false, true, true]).expect("valid");
        assert_eq!(
            km.steps[0].at_risk, 4,
            "censored subject is still at risk at t=2"
        );
        assert_eq!(km.steps[0].events, 2);
        assert_eq!(km.steps[0].censored, 1);
        assert_close(km.steps[0].survival, 0.5, TOL);
        assert_eq!(km.steps[1].at_risk, 1);
        assert_close(km.steps[1].survival, 0.0, 0.0);
    }

    #[test]
    fn km_validation_errors() {
        assert_eq!(kaplan_meier(&[], &[]), Err(StatsError::EmptyInput));
        assert_eq!(
            kaplan_meier(&[1.0, 2.0], &[true]),
            Err(StatsError::LengthMismatch {
                times: 2,
                events: 1
            })
        );
        assert!(matches!(
            kaplan_meier(&[1.0, f64::NAN], &[true, true]),
            Err(StatsError::InvalidTime { index: 1, .. })
        ));
        assert!(matches!(
            kaplan_meier(&[f64::INFINITY], &[true]),
            Err(StatsError::InvalidTime { index: 0, .. })
        ));
        assert_eq!(
            kaplan_meier(&[1.0, -0.5], &[true, true]),
            Err(StatsError::InvalidTime {
                index: 1,
                value: -0.5
            })
        );
    }

    // ---- Log-rank: Gehan 6-MP vs placebo ------------------------------------

    #[test]
    fn logrank_gehan_matches_textbook_chi_square() {
        let (ta, ea) = gehan_6mp();
        let (tb, eb) = gehan_placebo();
        let lr = log_rank_test(&ta, &ea, &tb, &eb).expect("valid");
        // Observed relapses: 6-MP 9, placebo 21. Expected E_A = 19.2505..., V = 6.2570...
        assert_close(lr.observed_a, 9.0, 0.0);
        assert_close(lr.observed_b, 21.0, 0.0);
        assert_close(lr.expected_a, 19.250_500_948_031_13, 1e-9);
        assert_close(lr.expected_b, 30.0 - 19.250_500_948_031_13, 1e-9);
        assert_close(lr.variance, 6.256_960_573_675_5, 1e-9);
        assert_close(lr.chi_square, 16.792_940_989_216_54, 1e-6);
        assert_eq!(lr.df, 1);
        assert!(lr.p_value < 5e-5, "p = {}", lr.p_value);
        assert_close(lr.p_value, 4.168_809_109_334_527e-5, 1e-9);
    }

    #[test]
    fn logrank_identical_groups_has_zero_chi_square() {
        let (t, e) = gehan_placebo();
        let lr = log_rank_test(&t, &e, &t, &e).expect("valid");
        assert_close(lr.chi_square, 0.0, 1e-12);
        assert_close(lr.p_value, 1.0, 1e-12);
        assert_close(lr.observed_a, lr.expected_a, 1e-9);
    }

    #[test]
    fn logrank_zero_variance_returns_unit_p_value() {
        // No events at all in either group: no discriminable information.
        let lr = log_rank_test(&[1.0, 2.0], &[false, false], &[3.0], &[false]).expect("valid");
        assert_eq!(lr.variance, 0.0);
        assert_eq!(lr.chi_square, 0.0);
        assert_eq!(lr.p_value, 1.0);
    }

    #[test]
    fn logrank_is_symmetric_in_groups() {
        let (ta, ea) = gehan_6mp();
        let (tb, eb) = gehan_placebo();
        let ab = log_rank_test(&ta, &ea, &tb, &eb).expect("valid");
        let ba = log_rank_test(&tb, &eb, &ta, &ea).expect("valid");
        assert_close(ab.chi_square, ba.chi_square, 1e-9);
        assert_close(ab.p_value, ba.p_value, 1e-12);
        assert_close(ab.observed_a, ba.observed_b, 1e-12);
        assert_close(ab.expected_a, ba.expected_b, 1e-9);
    }

    #[test]
    fn logrank_validation_checks_both_groups() {
        assert_eq!(
            log_rank_test(&[], &[], &[1.0], &[true]),
            Err(StatsError::EmptyInput)
        );
        assert_eq!(
            log_rank_test(&[1.0], &[true], &[1.0, 2.0], &[true]),
            Err(StatsError::LengthMismatch {
                times: 2,
                events: 1
            })
        );
        assert!(matches!(
            log_rank_test(&[1.0], &[true], &[-1.0], &[true]),
            Err(StatsError::InvalidTime { index: 0, .. })
        ));
    }

    #[test]
    fn chi_square_df1_critical_values() {
        // Standard chi-square(1) critical values for alpha = 0.05, 0.01, 0.001.
        assert_close(chi_square_sf_df1(3.841_459), 0.05, 1e-6);
        assert_close(chi_square_sf_df1(6.634_897), 0.01, 1e-6);
        assert_close(chi_square_sf_df1(10.827_566), 0.001, 1e-6);
    }

    #[test]
    fn chi_square_df1_matches_erfc_in_both_expansions() {
        // chi2 = 1 -> erfc(sqrt(1/2)) = 0.3173105078629141 (series branch, x = 0.5).
        assert_close(chi_square_sf_df1(1.0), 0.317_310_507_862_914_1, 1e-12);
        // chi2 = 16.79 -> erfc(sqrt(8.396)) (continued-fraction branch).
        assert_close(
            chi_square_sf_df1(16.792_940_989_216_54),
            4.168_809_109_334_527e-5,
            1e-12,
        );
        assert_close(chi_square_sf_df1(0.0), 1.0, 0.0);
    }

    // ---- Benjamini-Hochberg -------------------------------------------------

    #[test]
    fn bh_five_element_exact_example() {
        let adj = benjamini_hochberg(&[0.01, 0.04, 0.03, 0.005, 0.5]).expect("valid");
        assert_eq!(adj.len(), 5);
        assert_close(adj[0], 0.025, 1e-12);
        assert_close(adj[1], 0.05, 1e-12);
        assert_close(adj[2], 0.05, 1e-12);
        assert_close(adj[3], 0.025, 1e-12);
        assert_close(adj[4], 0.5, 1e-12);
    }

    #[test]
    fn bh_twenty_five_element_reference() {
        let p = [
            0.001, 0.008, 0.039, 0.041, 0.042, 0.060, 0.074, 0.205, 0.212, 0.216, 0.222, 0.251,
            0.269, 0.275, 0.340, 0.341, 0.384, 0.569, 0.594, 0.696, 0.762, 0.940, 0.942, 0.975,
            0.986,
        ];
        let expected = [
            0.025,
            0.1,
            0.21,
            0.21,
            0.21,
            0.25,
            0.264_285_714_285_714,
            0.491_071_428_571_428,
            0.491_071_428_571_428,
            0.491_071_428_571_428,
            0.491_071_428_571_428,
            0.491_071_428_571_428,
            0.491_071_428_571_428,
            0.491_071_428_571_428,
            0.532_812_5,
            0.532_812_5,
            0.564_705_882_352_941,
            0.781_578_947_368_421,
            0.781_578_947_368_421,
            0.87,
            0.907_142_857_142_857,
            0.986,
            0.986,
            0.986,
            0.986,
        ];
        let adj = benjamini_hochberg(&p).expect("valid");
        for (i, (a, e)) in adj.iter().zip(expected).enumerate() {
            assert!((a - e).abs() < 1e-12, "index {i}: expected {e}, got {a}");
        }
    }

    #[test]
    fn bh_preserves_input_order_and_handles_ties() {
        let adj = benjamini_hochberg(&[0.2, 0.2, 0.01]).expect("valid");
        // Sorted: 0.01 (k=1) raw 0.03; 0.2 (k=2) raw 0.3; 0.2 (k=3) raw 0.2.
        // Cumulative minimum from the top: 0.2, 0.2, 0.03 (matches R p.adjust).
        assert_close(adj[0], 0.2, 1e-12);
        assert_close(adj[1], 0.2, 1e-12);
        assert_close(adj[2], 0.03, 1e-12);
    }

    #[test]
    fn bh_clamps_to_one_and_monotone() {
        let adj = benjamini_hochberg(&[0.9, 0.95, 0.99]).expect("valid");
        for a in &adj {
            assert!((0.0..=1.0).contains(a));
        }
        // Raw values 2.7, 1.425, 0.99 -> cumulative minimum from the top gives 0.99 throughout.
        for a in &adj {
            assert_close(*a, 0.99, 1e-12);
        }
    }

    #[test]
    fn bh_empty_returns_empty() {
        assert_eq!(benjamini_hochberg(&[]), Ok(Vec::new()));
    }

    #[test]
    fn bh_invalid_p_values() {
        assert_eq!(
            benjamini_hochberg(&[0.1, -0.1]),
            Err(StatsError::InvalidPValue {
                index: 1,
                value: -0.1
            })
        );
        assert!(matches!(
            benjamini_hochberg(&[0.5, 1.1]),
            Err(StatsError::InvalidPValue { index: 1, .. })
        ));
        assert!(matches!(
            benjamini_hochberg(&[f64::NAN]),
            Err(StatsError::InvalidPValue { index: 0, .. })
        ));
    }

    #[test]
    fn error_display_is_informative() {
        let msg = StatsError::LengthMismatch {
            times: 3,
            events: 2,
        }
        .to_string();
        assert!(msg.contains('3') && msg.contains('2'));
        let msg = StatsError::InvalidPValue {
            index: 4,
            value: 1.5,
        }
        .to_string();
        assert!(msg.contains("index 4"));
    }

    // ---- Cox proportional hazards ------------------------------------------

    /// Hand-checkable no-tie data. Subjects (time, event, x): A1 (1, event, x=1),
    /// B1 (2, event, x=0), A2 (4, censored, x=1), B2 (5, censored, x=0).
    fn cox_no_ties() -> (Vec<f64>, Vec<bool>, Vec<Vec<f64>>) {
        (
            vec![1.0, 2.0, 4.0, 5.0],
            vec![true, true, false, false],
            vec![vec![1.0], vec![0.0], vec![1.0], vec![0.0]],
        )
    }

    #[test]
    fn cox_no_ties_matches_hand_derived_coefficient() {
        // Let y = exp(beta). Event at t=1: risk set {A1,B1,A2,B2}, S0 = 2y + 2, S1 = 2y.
        //   score_1 = x_A1 - S1/S0 = 1 - y/(y+1) = 1/(y+1).
        // Event at t=2: risk set {B1,A2,B2} (A1 has left), S0 = y + 2, S1 = y.
        //   score_2 = x_B1 - S1/S0 = 0 - y/(y+2).
        // Score = 0  <=>  y + 2 = y^2 + y  <=>  y^2 = 2  <=>  beta = ln(2)/2.
        // Information: I = y/(y+1)^2 + 2y/(y+2)^2 = 6*sqrt(2) - 8, so SE = 1/sqrt(6*sqrt(2) - 8).
        let (t, e, x) = cox_no_ties();
        let fit = cox_proportional_hazards(&t, &e, &x).expect("converges");
        let beta = 2.0_f64.ln() / 2.0;
        assert!(
            (fit.coefficients[0] - beta).abs() < 1e-8,
            "beta = {}",
            fit.coefficients[0]
        );
        let se = 1.0 / (6.0 * 2.0_f64.sqrt() - 8.0).sqrt();
        assert!(
            (fit.std_errors[0] - se).abs() < 1e-8,
            "se = {}",
            fit.std_errors[0]
        );
        // Log partial likelihood at y = sqrt(2): event 1 contributes beta - ln(S0 = 2y + 2),
        // event 2 contributes 0 - ln(S0 = y + 2).
        let y = 2.0_f64.sqrt();
        let loglik = beta - (2.0 * y + 2.0).ln() - (y + 2.0).ln();
        assert_close(fit.log_partial_likelihood, loglik, 1e-9);
        assert_close(loglik, -2.455_9, 1e-4);
        assert!(fit.iterations >= 1 && fit.iterations <= COX_MAX_ITER);
    }

    #[test]
    fn cox_iteration_cap_is_the_exact_boundary() {
        let (t, e, x) = cox_no_ties();
        let fit = cox_proportional_hazards(&t, &e, &x).expect("converges");
        assert!(
            fit.iterations > 1,
            "needs several steps: {}",
            fit.iterations
        );
        let at_cap = cox_newton(&t, &e, &x, fit.iterations).expect("converges at the cap");
        assert_eq!(at_cap, fit);
        assert_eq!(
            cox_newton(&t, &e, &x, fit.iterations - 1),
            Err(StatsError::NonConvergence {
                iterations: fit.iterations - 1
            })
        );
    }

    #[test]
    fn cox_breslow_tied_events_match_hand_derived_coefficient() {
        // Subjects: A (t=1, event, x=1), B (t=1, event, x=0), C (t=2, censored, x=0).
        // At t=1 both events share the full risk set {A,B,C} as Breslow denominator:
        // S0 = y + 2, S1 = y, and the numerator sums x over both events (= 1).
        // Score = 1 - d*S1/S0 = 1 - 2y/(y+2) = (2 - y)/(y+2) = 0  <=>  y = 2  <=>  beta = ln 2.
        // Information = d*(S2/S0 - (S1/S0)^2) = 2*(y/(y+2) - y^2/(y+2)^2) = 4y/(y+2)^2 = 1/2,
        // so SE = sqrt(2).
        let t = [1.0, 1.0, 2.0];
        let e = [true, true, false];
        let x = vec![vec![1.0], vec![0.0], vec![0.0]];
        let fit = cox_proportional_hazards(&t, &e, &x).expect("converges");
        assert!(
            (fit.coefficients[0] - 2.0_f64.ln()).abs() < 1e-8,
            "beta = {}",
            fit.coefficients[0]
        );
        assert!((fit.std_errors[0] - 2.0_f64.sqrt()).abs() < 1e-8);
        // Log partial likelihood: sum of eta over events = ln 2 + 0, minus d = 2 times
        // ln(S0 = y + 2 = 4) = 2 * 2 ln 2, so -3 ln 2.
        assert_close(fit.log_partial_likelihood, -3.0 * 2.0_f64.ln(), 1e-9);
    }

    #[test]
    fn cox_censored_subject_at_an_event_time_stays_in_the_risk_set() {
        // Subjects (time, status, x): A (1, event, 1), B (1, censored, 0), C (2, event, 0),
        // D (3, censored, 1), E (4, censored, 1). Let y = exp(beta).
        // Event A at t=1: risk set {A,B,C,D,E} (B is censored AT t=1 and stays in),
        //   weights y,1,1,y,y: S0 = 3y + 2, S1 = 3y, score_1 = 1 - 3y/(3y+2) = 2/(3y+2).
        // Event C at t=2: risk set {C,D,E}: S0 = 2y + 1, S1 = 2y, score_2 = -2y/(2y+1).
        // Score = 0  <=>  2(2y+1) = 2y(3y+2)  <=>  6y^2 = 2  <=>  y^2 = 1/3, beta = -ln(3)/2.
        // (Dropping B from R(1) would give S0 = 3y+1 and y^2 = 1/6, beta = -ln(6)/2.)
        // Information: each risk set is Bernoulli(p) in x, so I = p1(1-p1) + p2(1-p2) with
        //   p1 = 3y/(3y+2), p2 = 2y/(2y+1); at y = 1/sqrt(3) both equal 2*sqrt(3)/(2+sqrt(3))^2,
        //   so I = 4*sqrt(3)/(2+sqrt(3))^2 and SE = 1/sqrt(I).
        // Log partial likelihood: beta - ln(3y+2) - ln(2y+1) = -2 ln(2 + sqrt(3)).
        let t = [1.0, 1.0, 2.0, 3.0, 4.0];
        let e = [true, false, true, false, false];
        let x = vec![vec![1.0], vec![0.0], vec![0.0], vec![1.0], vec![1.0]];
        let fit = cox_proportional_hazards(&t, &e, &x).expect("converges");
        assert_close(fit.coefficients[0], -3.0_f64.ln() / 2.0, 1e-8);
        let s3 = 3.0_f64.sqrt();
        let info = 4.0 * s3 / (2.0 + s3).powi(2);
        assert_close(fit.std_errors[0], 1.0 / info.sqrt(), 1e-8);
        assert_close(fit.log_partial_likelihood, -2.0 * (2.0 + s3).ln(), 1e-9);
    }

    #[test]
    fn cox_two_covariates_match_hand_derived_estimate_with_pivoting() {
        // Patterns (x1, x2) with weights exp(beta' x) at the target beta = (ln 2, ln(2)/10):
        //   P1 (0, 0) w=1, P2 (1, 0) w=2, P3 (1, 10) w=4, P4 (0, 10) w=2.
        // One tied time t=1, d = 7 events: 2 x P2, 3 x P3, 2 x P4. Also at risk, censored at
        // t=2: 4 x P1 and 1 x P3. So the risk set has counts (4, 2, 4, 2) over (P1..P4).
        //   S0 = 4 + 4 + 16 + 4 = 28; S1 = (x1: 4 + 16, x2: 10 * (16 + 4)) = (20, 200);
        //   mean = S1/S0 = (5/7, 50/7).
        // Sum of x over events = (2+3, 10*(3+2)) = (5, 50) = d * mean, so score = 0 at that beta
        // (and the partial likelihood is concave, so it is the maximum).
        // S2 = [[20, 160], [160, 2000]]; S2/S0 - mean mean' = [[10/49, 30/49], [30/49, 1000/49]],
        // so I = d * that = [[10/7, 30/7], [30/7, 1000/7]], det = 9100/49, and
        //   I^-1 = (1/13) * [[10, -0.3], [-0.3, 0.1]]  =>  SE = (sqrt(10/13), sqrt(0.1/13)).
        // |I_10| = 30/7 > |I_00| = 10/7, so column 0 is pivoted (a row swap) in the inversion.
        // Log partial likelihood: 5 ln2 + 5 ln2 - 7 ln 28 = -4 ln 2 - 7 ln 7.
        let mut t = Vec::new();
        let mut e = Vec::new();
        let mut x = Vec::new();
        let mut push = |time: f64, event: bool, count: usize, row: [f64; 2]| {
            for _ in 0..count {
                t.push(time);
                e.push(event);
                x.push(row.to_vec());
            }
        };
        push(1.0, true, 2, [1.0, 0.0]);
        push(1.0, true, 3, [1.0, 10.0]);
        push(1.0, true, 2, [0.0, 10.0]);
        push(2.0, false, 4, [0.0, 0.0]);
        push(2.0, false, 1, [1.0, 10.0]);
        let fit = cox_proportional_hazards(&t, &e, &x).expect("converges");
        assert_eq!(fit.coefficients.len(), 2);
        assert_close(fit.coefficients[0], 2.0_f64.ln(), 1e-7);
        assert_close(fit.coefficients[1], 2.0_f64.ln() / 10.0, 1e-7);
        assert_close(fit.std_errors[0], (10.0_f64 / 13.0).sqrt(), 1e-7);
        assert_close(fit.std_errors[1], (0.1_f64 / 13.0).sqrt(), 1e-7);
        assert_close(
            fit.log_partial_likelihood,
            -4.0 * 2.0_f64.ln() - 7.0 * 7.0_f64.ln(),
            1e-8,
        );
    }

    #[test]
    fn invert_matches_known_inverses_and_forces_row_swaps() {
        // [[0,1],[1,0]] has a zero leading pivot, so the rows must be swapped; it is its own inverse.
        let swap = invert(&[vec![0.0, 1.0], vec![1.0, 0.0]]).expect("invertible");
        assert_eq!(swap, vec![vec![0.0, 1.0], vec![1.0, 0.0]]);
        // [[1,2],[3,4]]: det = -2, inverse = (1/-2) [[4,-2],[-3,1]] = [[-2,1],[1.5,-0.5]]; the
        // larger entry 3 sits in row 1, so column 0 pivots on row 1.
        let m = invert(&[vec![1.0, 2.0], vec![3.0, 4.0]]).expect("invertible");
        let expected = [[-2.0, 1.0], [1.5, -0.5]];
        for (row, exp_row) in m.iter().zip(&expected) {
            for (a, b) in row.iter().zip(exp_row) {
                assert_close(*a, *b, 1e-12);
            }
        }
        // 3x3 diagonal-free case: [[0,2,0],[1,0,0],[0,0,4]] inverts to [[0,1,0],[0.5,0,0],[0,0,0.25]].
        let m3 = invert(&[
            vec![0.0, 2.0, 0.0],
            vec![1.0, 0.0, 0.0],
            vec![0.0, 0.0, 4.0],
        ])
        .expect("invertible");
        let expected3 = [[0.0, 1.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.25]];
        for (row, exp_row) in m3.iter().zip(&expected3) {
            for (a, b) in row.iter().zip(exp_row) {
                assert_close(*a, *b, 1e-12);
            }
        }
    }

    #[test]
    fn invert_rejects_singular_and_non_finite_matrices() {
        // Rank one: after the first elimination the second pivot is exactly 0.
        assert_eq!(invert(&[vec![1.0, 2.0], vec![2.0, 4.0]]), None);
        assert_eq!(invert(&[vec![0.0, 0.0], vec![0.0, 0.0]]), None);
        assert_eq!(invert(&[vec![f64::NAN, 0.0], vec![0.0, 1.0]]), None);
        assert_eq!(invert(&[vec![f64::INFINITY, 0.0], vec![0.0, 1.0]]), None);
    }

    #[test]
    fn max_abs_step_detects_nan_and_infinity() {
        assert_eq!(max_abs_step(&[0.5, -2.0, 1.0]), Some(2.0));
        assert_eq!(max_abs_step(&[0.0, f64::NAN]), None);
        assert_eq!(max_abs_step(&[f64::NAN, 3.0]), None);
        assert_eq!(max_abs_step(&[1.0, f64::NEG_INFINITY]), None);
        assert_eq!(max_abs_step(&[]), Some(0.0));
    }

    #[test]
    fn cox_collinear_covariates_report_singular_information() {
        // Two identical columns make the information matrix exactly rank one at beta = 0.
        let (t, e, x) = cox_no_ties();
        let doubled: Vec<Vec<f64>> = x.iter().map(|r| vec![r[0], r[0]]).collect();
        assert_eq!(
            cox_proportional_hazards(&t, &e, &doubled),
            Err(StatsError::NonConvergence { iterations: 1 })
        );
    }

    #[test]
    fn cox_non_finite_terms_report_non_convergence_at_the_first_iteration() {
        // x = 1e200 makes w x x' = 1e400 = inf, so the information is non-finite at beta = 0.
        let (t, e, _) = cox_no_ties();
        let huge = vec![vec![1e200], vec![0.0], vec![1e200], vec![0.0]];
        assert_eq!(
            cox_proportional_hazards(&t, &e, &huge),
            Err(StatsError::NonConvergence { iterations: 1 })
        );
    }

    #[test]
    fn cox_far_below_maximum_risk_set_does_not_underflow() {
        // Prepend subject Z (time 0.5, censored, x = 1e4) to the no-ties data. Z precedes every
        // event time, so it is in no event's risk set and cannot change the fit: the expected
        // beta = ln(2)/2, SE and log partial likelihood are those of the no-ties derivation.
        // After the first Newton step beta = 1/6 / 0.4722... ~ 0.353 > 0, so Z's linear predictor
        // is about 3500 and every real risk-set weight is e^-3500 = 0 relative to a global
        // maximum shift: S0 underflowed to 0 and the fit wrongly reported NonConvergence.
        let (t0, e0, x0) = cox_no_ties();
        let mut t = vec![0.5];
        let mut e = vec![false];
        let mut x = vec![vec![1e4]];
        t.extend(&t0);
        e.extend(&e0);
        x.extend(x0);
        let fit = cox_proportional_hazards(&t, &e, &x).expect("well-posed fit converges");
        let beta = 2.0_f64.ln() / 2.0;
        assert_close(fit.coefficients[0], beta, 1e-8);
        assert_close(
            fit.std_errors[0],
            1.0 / (6.0 * 2.0_f64.sqrt() - 8.0).sqrt(),
            1e-8,
        );
        let y = 2.0_f64.sqrt();
        assert_close(
            fit.log_partial_likelihood,
            beta - (2.0 * y + 2.0).ln() - (y + 2.0).ln(),
            1e-9,
        );
    }

    #[test]
    fn cox_huge_covariate_on_an_early_event_subject_is_separation() {
        // Times [0.5, 1, 2, 3], events [F, T, F, T], x = [1000, 1, 0, 0]. The only informative
        // event is B at t=1 with risk set {B, C, D}: S0 = y + 2, S1 = y, so
        // score = 1 - y/(y+2) = 2/(y+2) > 0 for every y. There is no finite maximum (the
        // event subject always has the largest hazard), so the answer is NonConvergence,
        // not ln 2.
        let t = [0.5, 1.0, 2.0, 3.0];
        let e = [false, true, false, true];
        let x = vec![vec![1000.0], vec![1.0], vec![0.0], vec![0.0]];
        let result = cox_proportional_hazards(&t, &e, &x);
        assert!(
            matches!(result, Err(StatsError::NonConvergence { .. })),
            "got {result:?}"
        );
    }

    #[test]
    fn cox_estimate_beyond_the_documented_threshold_is_rejected() {
        // Scaling the covariate by 1/100 scales the MLE by 100: ln(2)/2 * 100 = 34.7 > 20, which
        // the documented |beta| <= 20 limit reports as NonConvergence even though it is finite.
        let (t, e, x) = cox_no_ties();
        let scaled = |c: f64| -> Vec<Vec<f64>> { x.iter().map(|r| vec![r[0] * c]).collect() };
        assert!(matches!(
            cox_proportional_hazards(&t, &e, &scaled(0.01)),
            Err(StatsError::NonConvergence { .. })
        ));
        // Scaling by 1/10 gives ln(2)/2 * 10 = 3.47, inside the limit.
        let fit = cox_proportional_hazards(&t, &e, &scaled(0.1)).expect("converges");
        assert_close(fit.coefficients[0], 10.0 * 2.0_f64.ln() / 2.0, 1e-7);
    }

    #[test]
    fn cox_zero_width_covariates_are_empty_input() {
        let t = [1.0, 2.0];
        let e = [true, false];
        let x: Vec<Vec<f64>> = vec![Vec::new(), Vec::new()];
        assert_eq!(
            cox_proportional_hazards(&t, &e, &x),
            Err(StatsError::EmptyInput)
        );
    }

    #[test]
    fn cox_error_display_names_the_offending_input() {
        assert_eq!(
            StatsError::NoEvents.to_string(),
            "at least one event is required"
        );
        assert_eq!(
            StatsError::CovariateLengthMismatch {
                rows: 3,
                expected: 4
            }
            .to_string(),
            "covariate matrix must have one row per subject (got 3, expected 4)"
        );
        assert_eq!(
            StatsError::CovariateWidthMismatch {
                row: 1,
                expected: 2,
                got: 3
            }
            .to_string(),
            "covariate row 1 must have 2 columns (got 3)"
        );
        assert_eq!(
            StatsError::InvalidCovariate {
                row: 2,
                column: 5,
                value: f64::NAN
            }
            .to_string(),
            "covariate at row 2, column 5 must be finite (got NaN)"
        );
        assert_eq!(
            StatsError::NonConvergence { iterations: 7 }.to_string(),
            "Newton-Raphson did not converge after 7 iterations (perfect separation, or a singular or non-positive-definite information matrix?)"
        );
    }

    #[test]
    fn cox_validation_errors_are_named() {
        let (t, e, x) = cox_no_ties();
        assert_eq!(
            cox_proportional_hazards(&[], &[], &[]),
            Err(StatsError::EmptyInput)
        );
        assert_eq!(
            cox_proportional_hazards(&t, &e[..3], &x),
            Err(StatsError::LengthMismatch {
                times: 4,
                events: 3
            })
        );
        assert_eq!(
            cox_proportional_hazards(&t, &[false; 4], &x),
            Err(StatsError::NoEvents)
        );
        assert_eq!(
            cox_proportional_hazards(&t, &e, &x[..3]),
            Err(StatsError::CovariateLengthMismatch {
                rows: 3,
                expected: 4
            })
        );
        let ragged = vec![vec![1.0], vec![0.0, 1.0], vec![1.0], vec![0.0]];
        assert_eq!(
            cox_proportional_hazards(&t, &e, &ragged),
            Err(StatsError::CovariateWidthMismatch {
                row: 1,
                expected: 1,
                got: 2
            })
        );
        let mut nan_x = x.clone();
        nan_x[2][0] = f64::NAN;
        assert!(matches!(
            cox_proportional_hazards(&t, &e, &nan_x),
            Err(StatsError::InvalidCovariate {
                row: 2,
                column: 0,
                ..
            })
        ));
        let mut inf_t = t.clone();
        inf_t[0] = f64::INFINITY;
        assert!(matches!(
            cox_proportional_hazards(&inf_t, &e, &x),
            Err(StatsError::InvalidTime { index: 0, .. })
        ));
    }

    #[test]
    fn cox_perfect_separation_is_named_non_convergence() {
        // Covariate decreases with time and every subject fails: the event at t=1 always has
        // the largest hazard in its risk set, so the partial likelihood increases towards 0
        // as beta -> infinity and Newton never settles.
        let t = [1.0, 2.0, 3.0, 4.0];
        let e = [true; 4];
        let x = vec![vec![4.0], vec![3.0], vec![2.0], vec![1.0]];
        let result = cox_proportional_hazards(&t, &e, &x);
        assert!(
            matches!(result, Err(StatsError::NonConvergence { .. })),
            "got {result:?}"
        );
    }

    #[test]
    fn cox_same_input_gives_bit_identical_output() {
        let (t, e, x) = cox_no_ties();
        let first = cox_proportional_hazards(&t, &e, &x).expect("converges");
        let second = cox_proportional_hazards(&t, &e, &x).expect("converges");
        assert_eq!(first, second);
        assert_eq!(
            first.coefficients[0].to_bits(),
            second.coefficients[0].to_bits()
        );
        assert_eq!(
            first.std_errors[0].to_bits(),
            second.std_errors[0].to_bits()
        );
    }

    #[test]
    fn standard_errors_returns_exact_roots_of_positive_diagonal() {
        // Off-diagonal entries are ignored: only inv[k][k] feeds the standard errors.
        let inv = vec![vec![4.0, 100.0], vec![-100.0, 9.0]];
        assert_eq!(standard_errors(&inv), Some(vec![2.0, 3.0]));
    }

    #[test]
    fn standard_errors_rejects_negative_diagonal() {
        // Gauss-Jordan on an ill-conditioned matrix can leave a slightly negative variance.
        let inv = vec![vec![1.0, 0.0], vec![0.0, -1e-12]];
        assert_eq!(standard_errors(&inv), None);
    }

    #[test]
    fn standard_errors_rejects_zero_diagonal() {
        assert_eq!(standard_errors(&[vec![0.0]]), None);
    }

    #[test]
    fn standard_errors_rejects_nan_diagonal() {
        assert_eq!(standard_errors(&[vec![f64::NAN]]), None);
    }

    #[test]
    fn standard_errors_rejects_infinite_diagonal() {
        assert_eq!(standard_errors(&[vec![f64::INFINITY]]), None);
        assert_eq!(standard_errors(&[vec![f64::NEG_INFINITY]]), None);
    }

    #[test]
    fn standard_errors_rejects_one_bad_entry_among_good_ones() {
        // The check must cover every diagonal entry, not only the first.
        let inv = vec![vec![4.0, 0.0], vec![0.0, -1.0]];
        assert_eq!(standard_errors(&inv), None);
    }
}
