//! Pure-Rust statistical inference primitives for Measurement Rigor v2:
//! exact (`n <= 40`) + tie-adjusted continuity-corrected normal (`n > 40`)
//! Wilcoxon signed-rank test (Wilcoxon 1945) and deterministic SplitMix64
//! paired bootstrap 95% confidence intervals.

/// Threshold above which `wilcoxon_signed_rank_p` switches from exact DP to
/// the continuity-corrected, tie-variance-adjusted normal approximation.
pub const WILCOXON_EXACT_MAX_N: usize = 40;

/// Number of deterministic paired bootstrap resamples for 95% CI estimation.
pub const BOOTSTRAP_RESAMPLES: usize = 2_000;

/// Advances a SplitMix64 PRNG state and returns the next 64-bit output.
#[must_use]
pub const fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Complementary error function `erfc(x)` for `x >= 0` (Abramowitz & Stegun 7.1.26,
/// max absolute error <= 1.5e-7).
fn erfc_nonneg(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (poly * (-x * x).exp()).clamp(0.0, 1.0)
}

fn wilcoxon_exact_dp(r2: &[usize], w_min2: usize) -> f64 {
    let total_r2: usize = r2.iter().sum();
    let mut dp = vec![0.0_f64; total_r2 + 1];
    dp[0] = 1.0;
    for &w in r2 {
        for s in (0..dp.len()).rev() {
            dp[s] = 0.5 * (dp[s] + if s >= w { dp[s - w] } else { 0.0 });
        }
    }
    let bound = w_min2.min(total_r2);
    (2.0 * dp[..=bound].iter().sum::<f64>()).min(1.0)
}

fn wilcoxon_normal_approx(m: usize, w_min2: usize, tie_sum: f64) -> f64 {
    let nf = m as f64;
    let w_min = 0.5 * (w_min2 as f64);
    let mu = nf * (nf + 1.0) / 4.0;
    let var = (nf * (nf + 1.0) * (2.0 * nf + 1.0) - 0.5 * tie_sum) / 24.0;
    if !var.is_finite() || var <= 0.0 {
        return 1.0;
    }
    let z = (mu - w_min - 0.5).max(0.0) / var.sqrt();
    erfc_nonneg(z * std::f64::consts::FRAC_1_SQRT_2)
}

/// Computes the two-sided Wilcoxon signed-rank p-value.
///
/// Uses exact dynamic programming for `n <= 40` non-zero differences and a
/// continuity-corrected, tie-variance-adjusted normal approximation for `n > 40`.
/// Returns `1.0` (non-significant) if any input is non-finite or all differences are zero.
#[must_use]
pub fn wilcoxon_signed_rank_p(diffs: &[f64]) -> f64 {
    if diffs.iter().any(|d| !d.is_finite()) {
        return 1.0;
    }
    let mut nz: Vec<f64> = diffs.iter().copied().filter(|d| d.abs() > 1e-15).collect();
    let m = nz.len();
    if m == 0 {
        return 1.0;
    }
    nz.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let exact = m <= WILCOXON_EXACT_MAX_N;
    let mut r2 = if exact {
        Vec::with_capacity(m)
    } else {
        Vec::new()
    };
    let (mut wp2, mut wn2, mut tie_sum, mut i) = (0_usize, 0_usize, 0.0_f64, 0_usize);
    while i < m {
        let j = (i + 1..m)
            .find(|&k| (nz[k].abs() - nz[i].abs()).abs() > 1e-12)
            .unwrap_or(m);
        let rank2 = i + 1 + j;
        let t = (j - i) as f64;
        tie_sum += t * (t * t - 1.0);
        if exact {
            r2.resize(j, rank2);
        }
        for &v in &nz[i..j] {
            if v > 0.0 {
                wp2 += rank2;
            } else {
                wn2 += rank2;
            }
        }
        i = j;
    }
    if exact {
        wilcoxon_exact_dp(&r2, wp2.min(wn2))
    } else {
        wilcoxon_normal_approx(m, wp2.min(wn2), tie_sum)
    }
}

/// Computes a deterministic paired bootstrap 95% CI `(ci_low, ci_high)` using SplitMix64.
///
/// Returns `(f64::NAN, f64::NAN)` if `diffs` is empty or contains non-finite values.
#[must_use]
pub fn paired_bootstrap_ci95(diffs: &[f64], seed: u64) -> (f64, f64) {
    if diffs.is_empty() || diffs.iter().any(|d| !d.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let n = diffs.len();
    let mut st = seed;
    let mut means: Vec<f64> = (0..BOOTSTRAP_RESAMPLES)
        .map(|_| {
            let mut m = 0.0;
            for k in 0..n {
                let idx = (splitmix64_next(&mut st) as usize) % n;
                m += (diffs[idx] - m) / (k + 1) as f64;
            }
            m
        })
        .collect();
    means.sort_by(f64::total_cmp);
    (means[50], means[1_949])
}

#[cfg(test)]
#[path = "stats_rigor_infer_tests.rs"]
mod tests;
