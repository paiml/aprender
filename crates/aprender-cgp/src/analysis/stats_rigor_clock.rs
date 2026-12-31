//! Bounded clock elasticity adjustment and log-log OLS slope estimation
//! for Measurement Rigor v2 (`scientist42-lab/rooflab` MIT).

/// Adjusts fractional delta `(b/a) - 1.0` for `clk_ratio = clk_b / clk_a` with
/// physically bounded elasticity `e ∈ [0.0, 1.0]`. Returns `(adjusted_delta, e)`.
#[must_use]
pub fn clock_elasticity_adjust(raw_delta: f64, clk_ratio: f64, raw_slope: f64) -> (f64, f64) {
    if !raw_slope.is_finite() {
        return (raw_delta, 0.0);
    }
    let e = raw_slope.clamp(0.0, 1.0);
    if !clk_ratio.is_finite() || clk_ratio <= 0.0 || !raw_delta.is_finite() {
        return (raw_delta, e);
    }
    ((1.0 + raw_delta) / clk_ratio.powf(e) - 1.0, e)
}

/// Computes `mean(clks_b) / mean(clks_a)`, returning `1.0` if either slice is empty
/// and `Err` if the ratio is non-finite or non-positive.
pub fn clock_ratio(clks_a: &[f64], clks_b: &[f64]) -> Result<f64, String> {
    if clks_a.is_empty() || clks_b.is_empty() {
        return Ok(1.0);
    }
    let mc_a = clks_a.iter().sum::<f64>() / clks_a.len() as f64;
    let mc_b = clks_b.iter().sum::<f64>() / clks_b.len() as f64;
    let r = mc_b / mc_a;
    if mc_a.is_finite() && mc_b.is_finite() && mc_a > 0.0 && mc_b > 0.0 && r.is_finite() && r > 0.0
    {
        Ok(r)
    } else {
        Err("non-finite or non-positive clock ratio".into())
    }
}

/// Estimates pooled within-arm log-log OLS slope `d ln(perf) / d ln(clock)` centered
/// around each arm's `mean(ln(clock))` and `mean(ln(perf))` to avoid Jensen's inequality bias.
#[must_use]
pub fn log_slope_arms(arms: &[(&[f64], &[f64])]) -> f64 {
    let (mut vx, mut cxy) = (0.0, 0.0);
    for &(samples, clocks) in arms {
        let pairs: Vec<(f64, f64)> = samples
            .iter()
            .zip(clocks)
            .filter(|(&s, &c)| s.is_finite() && s > 0.0 && c.is_finite() && c > 0.0)
            .map(|(&s, &c)| (c.ln(), s.ln()))
            .collect();
        if pairs.len() < 2 {
            continue;
        }
        let n = pairs.len() as f64;
        let mx = pairs.iter().map(|(x, _)| *x).sum::<f64>() / n;
        let my = pairs.iter().map(|(_, y)| *y).sum::<f64>() / n;
        for (x, y) in pairs {
            let dx = x - mx;
            vx += dx * dx;
            cxy += dx * (y - my);
        }
    }
    if !vx.is_finite() || !cxy.is_finite() || vx <= 1e-12 {
        return 0.0;
    }
    cxy / vx
}

#[cfg(test)]
#[path = "stats_rigor_clock_tests.rs"]
mod tests;
