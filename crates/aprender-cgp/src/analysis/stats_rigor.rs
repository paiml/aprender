//! Measurement Rigor v2: counterbalanced AB/BA statistical gate, bounded clock
//! elasticity, and hardware confound detection (`scientist42-lab/rooflab` MIT;
//! Wilcoxon 1945; Kalibera & Jones 2013).

pub use super::stats_rigor_clock::clock_elasticity_adjust;
use super::stats_rigor_clock::{clock_ratio, log_slope_arms};
use super::stats_rigor_infer::{paired_bootstrap_ci95, wilcoxon_signed_rank_p};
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
    InvalidInput {
        reason: String,
    },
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

/// Evaluates counterbalanced AB/BA runs with mandatory A/A calibration, strict input
/// validation, thermal and `SW_POWER_CAP` confound checks, Wilcoxon signed-rank,
/// and deterministic SplitMix64 paired bootstrap 95% CI.
#[must_use]
pub fn evaluate_ab_ba(
    aa: Option<&AaCalibration>,
    arm_a: &ArmTelemetry,
    arm_b: &ArmTelemetry,
    seed: u64,
) -> AbVerdict {
    let Some(cal) = aa else {
        return err_verdict(ConfoundStatus::NeedsAaCalibration, NEEDS_AA_CALIBRATION);
    };
    if let Some(confound) = check_confounds(cal, arm_a, arm_b) {
        return err_verdict(confound, EXIT_FAIL);
    }
    let Ok((raw_frac, adj_frac, e, diffs)) = compute_adjusted_diffs(arm_a, arm_b) else {
        return err_verdict(
            ConfoundStatus::InvalidInput {
                reason: "non-finite adjusted delta or paired diff".into(),
            },
            EXIT_FAIL,
        );
    };
    let wilcoxon_p = wilcoxon_signed_rank_p(&diffs);
    let (ci95_low_pct, ci95_high_pct) = paired_bootstrap_ci95(&diffs, seed);
    let raw_delta_pct = raw_frac * 100.0;
    let adjusted_delta_pct = adj_frac * 100.0;
    if !raw_delta_pct.is_finite()
        || !adjusted_delta_pct.is_finite()
        || !ci95_low_pct.is_finite()
        || !ci95_high_pct.is_finite()
    {
        return err_verdict(
            ConfoundStatus::InvalidInput {
                reason: "non-finite delta or bootstrap CI".into(),
            },
            EXIT_FAIL,
        );
    }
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
        raw_delta_pct,
        adjusted_delta_pct,
        clock_elasticity: e,
        ci95_low_pct,
        ci95_high_pct,
        wilcoxon_p,
    }
}

fn check_confounds(
    cal: &AaCalibration,
    arm_a: &ArmTelemetry,
    arm_b: &ArmTelemetry,
) -> Option<ConfoundStatus> {
    if let Err(reason) = validate_cal(cal)
        .and_then(|()| validate_arm(arm_a))
        .and_then(|()| validate_arm(arm_b))
    {
        return Some(ConfoundStatus::InvalidInput { reason });
    }
    if arm_a.samples.is_empty() || arm_a.samples.len() != arm_b.samples.len() {
        return Some(ConfoundStatus::InvalidInput {
            reason: "arm_a and arm_b must have matching non-empty sample counts".into(),
        });
    }
    if arm_a.thermal_throttled || arm_b.thermal_throttled {
        return Some(ConfoundStatus::VoidThermal);
    }
    let imb = (arm_a.sw_power_cap_pct - arm_b.sw_power_cap_pct).abs();
    (imb >= POWER_CAP_IMBALANCE_PP)
        .then_some(ConfoundStatus::PowerCapConfound { imbalance_pp: imb })
}

fn validate_cal(cal: &AaCalibration) -> Result<(), String> {
    let ok = cal.sample_count > 0
        && cal.noise_floor_pct.is_finite()
        && cal.noise_floor_pct >= 0.0
        && cal.min_detectable_effect_pct.is_finite()
        && cal.min_detectable_effect_pct >= 0.0;
    ok.then_some(()).ok_or_else(|| {
        "A/A calibration requires sample_count > 0 and finite >= 0 thresholds".into()
    })
}

fn validate_arm(arm: &ArmTelemetry) -> Result<(), String> {
    let ok = arm.sw_power_cap_pct.is_finite()
        && (0.0..=100.0).contains(&arm.sw_power_cap_pct)
        && arm.samples.iter().all(|s| s.is_finite() && *s > 0.0)
        && (arm.clocks_mhz.is_empty() || arm.clocks_mhz.len() == arm.samples.len())
        && arm.clocks_mhz.iter().all(|c| c.is_finite() && *c > 0.0);
    ok.then_some(())
        .ok_or_else(|| "arm telemetry has non-finite, out-of-range, or mismatched values".into())
}

fn compute_adjusted_diffs(
    a: &ArmTelemetry,
    b: &ArmTelemetry,
) -> Result<(f64, f64, f64, Vec<f64>), ()> {
    let clk_r = clock_ratio(&a.clocks_mhz, &b.clocks_mhz).map_err(|_| ())?;
    let raw_frac = rel(mean(&a.samples), mean(&b.samples));
    let slope = log_slope_arms(&[(&a.samples, &a.clocks_mhz), (&b.samples, &b.clocks_mhz)]);
    let (adj_frac, e) = clock_elasticity_adjust(raw_frac, clk_r, slope);
    let sc = clk_r.powf(e);
    if !sc.is_finite() || sc <= 0.0 || !raw_frac.is_finite() || !adj_frac.is_finite() {
        return Err(());
    }
    let diffs: Vec<f64> = a
        .samples
        .iter()
        .zip(&b.samples)
        .map(|(&sa, &sb)| 100.0 * rel(sa, sb / sc))
        .collect();
    diffs
        .iter()
        .all(|d| d.is_finite())
        .then_some((raw_frac, adj_frac, e, diffs))
        .ok_or(())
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
    if !a.is_finite() || !b.is_finite() || a <= 0.0 {
        f64::NAN
    } else {
        (b - a) / a
    }
}

#[cfg(test)]
#[path = "stats_rigor_tests.rs"]
mod tests;
