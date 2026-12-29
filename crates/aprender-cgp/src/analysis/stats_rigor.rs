//! Measurement Rigor v2: counterbalanced AB/BA statistical gate, bounded clock
//! elasticity, and hardware confound detection (`scientist42-lab/rooflab` MIT;
//! Wilcoxon 1945; Kalibera & Jones 2013).

use serde::{Deserialize, Serialize};

pub const EXIT_PASS: i32 = 0;
pub const EXIT_FAIL: i32 = 1;
pub const NEEDS_AA_CALIBRATION: i32 = 2;
pub const POWER_CAP_IMBALANCE_PP: f64 = 15.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AaCalibration {
    pub noise_floor_pct: f64,
    pub min_detectable_effect_pct: f64,
    pub sample_count: usize,
}
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum ConfoundStatus {
    #[default]
    Clean,
    PowerCapConfound {
        imbalance_pp: f64,
    },
    VoidThermal,
    NeedsAaCalibration,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmTelemetry {
    pub samples: Vec<f64>,
    pub clocks_mhz: Vec<f64>,
    pub sw_power_cap_pct: f64,
    pub thermal_throttled: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AbOutcome {
    StatWin,
    NoChange,
    Regression,
    #[default]
    Confounded,
}
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AbVerdict {
    pub outcome: AbOutcome,
    pub confound: ConfoundStatus,
    pub exit_code: i32,
    pub raw_delta_pct: f64,
    pub adjusted_delta_pct: f64,
    pub clock_elasticity: f64,
    pub ci95_low_pct: f64,
    pub ci95_high_pct: f64,
    pub wilcoxon_p: f64,
}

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

/// Evaluates counterbalanced AB/BA runs with mandatory A/A calibration, thermal
/// and `SW_POWER_CAP` confound checks, Wilcoxon signed-rank, and paired bootstrap CI.
#[must_use]
pub fn evaluate_ab_ba(
    aa: Option<&AaCalibration>,
    arm_a: &ArmTelemetry,
    arm_b: &ArmTelemetry,
    seed: u64,
) -> AbVerdict {
    let n = arm_a.samples.len().min(arm_b.samples.len());
    let imb = (arm_a.sw_power_cap_pct - arm_b.sw_power_cap_pct).abs();
    let Some(cal) = aa.filter(|_| n > 0) else {
        return err_verdict(ConfoundStatus::NeedsAaCalibration, NEEDS_AA_CALIBRATION);
    };
    if arm_a.thermal_throttled || arm_b.thermal_throttled {
        return err_verdict(ConfoundStatus::VoidThermal, EXIT_FAIL);
    }
    if imb >= POWER_CAP_IMBALANCE_PP {
        let c = ConfoundStatus::PowerCapConfound { imbalance_pp: imb };
        return err_verdict(c, EXIT_FAIL);
    }
    let raw_frac = rel(mean(&arm_a.samples[..n]), mean(&arm_b.samples[..n]));
    let (mc_a, mc_b) = (mean(&arm_a.clocks_mhz), mean(&arm_b.clocks_mhz));
    let mut clk_r = 1.0;
    if mc_a > 0.0 && mc_b > 0.0 {
        clk_r = mc_b / mc_a;
    }
    let (adj_frac, e) = clock_elasticity_adjust(raw_frac, clk_r, log_slope(arm_a, arm_b));
    let sc = clk_r.powf(e);
    let diffs: Vec<f64> = (0..n)
        .map(|i| 100.0 * rel(arm_a.samples[i], arm_b.samples[i] / sc))
        .collect();
    let wilcoxon_p = wilcoxon_signed_rank_p(&diffs);
    let (ci95_low_pct, ci95_high_pct) = paired_bootstrap_ci95(&diffs, seed);
    let th = cal.noise_floor_pct.max(cal.min_detectable_effect_pct);
    let (outcome, exit_code) = match (wilcoxon_p < 0.05, ci95_low_pct > th, ci95_high_pct < -th) {
        (true, true, _) => (AbOutcome::StatWin, EXIT_PASS),
        (true, _, true) => (AbOutcome::Regression, EXIT_FAIL),
        _ => (AbOutcome::NoChange, EXIT_PASS),
    };
    AbVerdict {
        outcome,
        confound: ConfoundStatus::Clean,
        exit_code,
        raw_delta_pct: raw_frac * 100.0,
        adjusted_delta_pct: adj_frac * 100.0,
        clock_elasticity: e,
        ci95_low_pct,
        ci95_high_pct,
        wilcoxon_p,
    }
}

fn err_verdict(c: ConfoundStatus, e: i32) -> AbVerdict {
    AbVerdict {
        confound: c,
        exit_code: e,
        wilcoxon_p: 1.0,
        ..Default::default()
    }
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len().max(1) as f64
}
fn rel(a: f64, b: f64) -> f64 {
    if a.abs() <= 1e-15 {
        return 0.0;
    }
    (b - a) / a
}

fn log_slope(a: &ArmTelemetry, b: &ArmTelemetry) -> f64 {
    let (mut vx, mut cxy) = (0.0, 0.0);
    for arm in [a, b] {
        let m = arm.samples.len().min(arm.clocks_mhz.len());
        let (mc, ms) = (mean(&arm.clocks_mhz[..m]), mean(&arm.samples[..m]));
        for (&s, &c) in arm.samples[..m].iter().zip(&arm.clocks_mhz[..m]) {
            if m >= 2 && mc * ms > 0.0 && s * c > 0.0 {
                let x = (c / mc).ln();
                vx += x * x;
                cxy += x * (s / ms).ln();
            }
        }
    }
    if vx <= 1e-12 {
        return 0.0;
    }
    cxy / vx
}

fn wilcoxon_signed_rank_p(diffs: &[f64]) -> f64 {
    let mut nz: Vec<f64> = diffs.iter().copied().filter(|d| d.abs() > 1e-15).collect();
    nz.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let (mut r2, mut wp2, mut wn2, mut i) = (Vec::with_capacity(nz.len()), 0, 0, 0);
    while i < nz.len() {
        let j = (i + 1..nz.len())
            .find(|&k| (nz[k].abs() - nz[i].abs()).abs() > 1e-12)
            .unwrap_or(nz.len());
        r2.resize(j, i + 1 + j);
        for &v in &nz[i..j] {
            *(if v > 0.0 { &mut wp2 } else { &mut wn2 }) += i + 1 + j;
        }
        i = j;
    }
    let mut dp = vec![0.0_f64; r2.iter().sum::<usize>() + 1];
    dp[0] = 1.0;
    for &w in &r2 {
        for s in (0..dp.len()).rev() {
            dp[s] = 0.5 * (dp[s] + if s >= w { dp[s - w] } else { 0.0 });
        }
    }
    (2.0 * dp[..=wp2.min(wn2).min(dp.len() - 1)].iter().sum::<f64>()).min(1.0)
}
fn paired_bootstrap_ci95(diffs: &[f64], seed: u64) -> (f64, f64) {
    let (n, mut st) = (diffs.len(), seed.max(1) ^ 0x9E37_79B9_7F4A_7C15);
    let mut means: Vec<f64> = (0..2_000)
        .map(|_| {
            let mut sum = 0.0;
            for _ in 0..n {
                st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                sum += diffs[((st >> 33) as usize) % n];
            }
            sum / n as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    (means[50], means[1_949])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cal() -> AaCalibration {
        AaCalibration {
            noise_floor_pct: 0.6,
            min_detectable_effect_pct: 0.6,
            sample_count: 6,
        }
    }

    fn arm(samples: &[f64], sw_power_cap_pct: f64, thermal_throttled: bool) -> ArmTelemetry {
        ArmTelemetry {
            samples: samples.to_vec(),
            clocks_mhz: vec![1950.0; samples.len()],
            sw_power_cap_pct,
            thermal_throttled,
        }
    }

    #[test]
    fn null_aa_stream_returns_no_change() {
        let a = arm(&[100.1, 99.8, 100.3, 99.9, 100.2, 99.7], 5.0, false);
        let b = arm(&[100.0, 100.1, 99.9, 100.2, 99.8, 100.0], 6.0, false);
        let v = evaluate_ab_ba(Some(&cal()), &a, &b, 42);
        assert_eq!(v.outcome, AbOutcome::NoChange);
        assert_eq!(v.confound, ConfoundStatus::Clean);
        assert_eq!(v.exit_code, EXIT_PASS);
    }

    #[test]
    fn missing_aa_returns_exit_2() {
        let a = arm(&[100.0; 6], 0.0, false);
        let b = arm(&[120.0; 6], 0.0, false);
        let v = evaluate_ab_ba(None, &a, &b, 42);
        assert_eq!(v.outcome, AbOutcome::Confounded);
        assert_eq!(v.confound, ConfoundStatus::NeedsAaCalibration);
        assert_eq!(v.exit_code, NEEDS_AA_CALIBRATION);
    }

    #[test]
    fn power_cap_imbalance_triggers_confound() {
        let a = arm(&[100.0; 6], 10.0, false);
        let b = arm(&[115.0; 6], 28.0, false);
        let v = evaluate_ab_ba(Some(&cal()), &a, &b, 42);
        assert_eq!(v.outcome, AbOutcome::Confounded);
        assert_eq!(
            v.confound,
            ConfoundStatus::PowerCapConfound { imbalance_pp: 18.0 }
        );
        assert_eq!(v.exit_code, EXIT_FAIL);
    }

    #[test]
    fn thermal_throttle_triggers_void() {
        let a = arm(&[100.0; 6], 0.0, false);
        let b = arm(&[115.0; 6], 0.0, true);
        let v = evaluate_ab_ba(Some(&cal()), &a, &b, 42);
        assert_eq!(v.outcome, AbOutcome::Confounded);
        assert_eq!(v.confound, ConfoundStatus::VoidThermal);
        assert_eq!(v.exit_code, EXIT_FAIL);
    }

    #[test]
    fn clock_elasticity_clamps_out_of_range_slopes() {
        let (adj_lo, e_lo) = clock_elasticity_adjust(0.10, 1.05, -0.5);
        assert!((e_lo - 0.0).abs() <= 1e-12);
        assert!((adj_lo - 0.10).abs() <= 1e-12);

        let (adj_hi, e_hi) = clock_elasticity_adjust(0.04, 1.04, 2.5);
        assert!((e_hi - 1.0).abs() <= 1e-12);
        assert!(adj_hi.abs() <= 1e-12);

        let (_, e_nan) = clock_elasticity_adjust(0.10, 1.02, f64::NAN);
        assert!((e_nan - 0.0).abs() <= 1e-12);
    }

    #[test]
    fn clear_gain_returns_stat_win_and_is_deterministic() {
        let a = arm(&[100.1, 99.8, 100.4, 100.0, 99.9, 100.2], 40.0, false);
        let b = arm(&[114.2, 113.8, 114.5, 114.1, 113.9, 114.3], 45.0, false);
        let v1 = evaluate_ab_ba(Some(&cal()), &a, &b, 1337);
        let v2 = evaluate_ab_ba(Some(&cal()), &a, &b, 1337);
        assert_eq!(v1, v2);
        assert_eq!(v1.outcome, AbOutcome::StatWin);
        assert_eq!(v1.exit_code, EXIT_PASS);
        assert!((v1.wilcoxon_p - 0.03125).abs() <= 1e-12);
    }

    #[test]
    fn clear_drop_returns_regression() {
        let a = arm(&[100.1, 99.8, 100.4, 100.0, 99.9, 100.2], 0.0, false);
        let b = arm(&[89.5, 89.2, 89.8, 89.4, 89.1, 89.6], 0.0, false);
        let v = evaluate_ab_ba(Some(&cal()), &a, &b, 7);
        assert_eq!(v.outcome, AbOutcome::Regression);
        assert_eq!(v.exit_code, EXIT_FAIL);
    }
}
