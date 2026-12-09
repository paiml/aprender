//! Clinical and genomic biostatistics (BIO-STATS-001, #8239).
//!
//! Pure-Rust, deterministic, zero new dependencies:
//!
//! - [`kaplan_meier`]: product-limit survival estimator with Greenwood standard
//!   errors and symmetric 95% confidence intervals.
//! - [`log_rank_test`]: two-group Mantel-Haenszel (hypergeometric-variance) log-rank test.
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
    /// Right-continuous step function `S(t)`; returns `1.0` before the first event.
    pub fn at(&self, t: f64) -> f64 {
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
        .find(|s| s.survival <= MEDIAN_THRESHOLD)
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
}
