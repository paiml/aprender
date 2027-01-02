//! Two-regime identifiability classifier, `N_crit`, Cantelli ceiling, and `1/rho^2` blowup (`T18c`).

use crate::error::{AprenderError, Result};

/// Evaluation identifiability regime classified by `two_regime_phase_check` (`T18c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseRegime {
    /// Achievable signal clears both surrogate residual and finite-sample paired noise.
    MacroSeparable,
    /// Statistically powered for live eval, but below scalar surrogate resolution.
    SubResidualUnidentifiable,
    /// BF16 ceiling headroom or achievable signal is drowned by paired evaluation noise.
    CeilingNoiseDominated,
}

/// Two-regime identifiability classifier report (`T18c`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoRegimePhaseReport {
    pub regime: PhaseRegime,
    pub headroom: f64,
    pub delta_expected: f64,
    pub delta_eff: f64,
    pub eps_surr: f64,
    pub var_per_prompt: f64,
    pub var_mean: f64,
    pub se: f64,
    pub z_se: f64,
    pub snr: f64,
    pub snr_sq: f64,
    pub n_crit: f64,
    pub n_crit_headroom: f64,
    pub n_crit_uncapped: f64,
    pub cantelli_win_upper_bound: f64,
    pub cantelli_fail_lower_bound: f64,
    pub rho: f64,
    pub blowup_factor: f64,
    pub n_prompts: usize,
    pub k_samples: usize,
    pub z: f64,
}

fn param_err(param: &str, value: String, constraint: &str) -> AprenderError {
    AprenderError::InvalidHyperparameter {
        param: param.to_string(),
        value,
        constraint: constraint.to_string(),
    }
}

fn validate_two_regime_inputs(
    p0: f64,
    p_bf16: f64,
    non_neg: [f64; 4],
    counts: (usize, usize),
    z: f64,
) -> Result<()> {
    let [delta_expected, eps_surr, sigma_b2, sigma_w2] = non_neg;
    for (name, val) in [
        ("p0", p0),
        ("p_bf16", p_bf16),
        ("delta_expected", delta_expected),
        ("eps_surr", eps_surr),
        ("sigma_b2", sigma_b2),
        ("sigma_w2", sigma_w2),
        ("z", z),
    ] {
        if !val.is_finite() {
            return Err(param_err(name, val.to_string(), "finite value"));
        }
    }
    if !(0.0..=1.0).contains(&p0) || !(0.0..=1.0).contains(&p_bf16) {
        return Err(param_err(
            "p0, p_bf16",
            format!("({p0}, {p_bf16})"),
            "in [0, 1]",
        ));
    }
    if non_neg.iter().any(|&v| v < 0.0) {
        return Err(param_err("non_neg", format!("{non_neg:?}"), "all >= 0.0"));
    }
    if z <= 0.0 {
        return Err(param_err("z", z.to_string(), "> 0.0"));
    }
    if counts.0 == 0 || counts.1 == 0 {
        return Err(param_err(
            "n_prompts, k_samples",
            format!("{counts:?}"),
            ">= 1",
        ));
    }
    Ok(())
}

fn safe_inv_sq_ratio(num: f64, denom_base: f64) -> f64 {
    if denom_base > 0.0 {
        num / (denom_base * denom_base)
    } else {
        f64::INFINITY
    }
}

fn safe_snr_ratio(num: f64, denom: f64) -> f64 {
    if denom > 0.0 {
        num / denom
    } else if num > 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

/// Two-regime identifiability classifier, `N_crit`, Cantelli ceiling, and `1 / rho^2` blowup (`T18c`).
///
/// # Errors
/// Returns an error if any floating-point argument is non-finite, `p0`/`p_bf16` is outside `[0, 1]`,
/// any non-negative argument is `< 0`, `z <= 0`, or `n_prompts == 0` / `k_samples == 0`.
#[allow(clippy::too_many_arguments)]
pub fn two_regime_phase_check(
    p0: f64,
    p_bf16: f64,
    delta_expected: f64,
    eps_surr: f64,
    sigma_b2: f64,
    sigma_w2: f64,
    n_prompts: usize,
    k_samples: usize,
    z: f64,
) -> Result<TwoRegimePhaseReport> {
    validate_two_regime_inputs(
        p0,
        p_bf16,
        [delta_expected, eps_surr, sigma_b2, sigma_w2],
        (n_prompts, k_samples),
        z,
    )?;

    let headroom = (p_bf16 - p0).max(0.0);
    let delta_eff = delta_expected.min(headroom);
    let var_per_prompt = sigma_b2 + (sigma_w2 / (k_samples as f64));
    let var_mean = var_per_prompt / (n_prompts as f64);
    let se = var_mean.sqrt();
    let z_se = z * se;
    let z2_v = z * z * var_per_prompt;

    let denom = var_mean + delta_eff * delta_eff;
    let (cantelli_win_upper_bound, cantelli_fail_lower_bound) = if denom > 0.0 {
        ((delta_eff * delta_eff) / denom, var_mean / denom)
    } else {
        (0.0, 1.0)
    };
    let rho = if delta_expected > 0.0 {
        delta_eff / delta_expected
    } else {
        0.0
    };
    let regime = if delta_eff <= 0.0 || delta_eff < z_se {
        PhaseRegime::CeilingNoiseDominated
    } else if delta_eff <= eps_surr {
        PhaseRegime::SubResidualUnidentifiable
    } else {
        PhaseRegime::MacroSeparable
    };

    Ok(TwoRegimePhaseReport {
        regime,
        headroom,
        delta_expected,
        delta_eff,
        eps_surr,
        var_per_prompt,
        var_mean,
        se,
        z_se,
        snr: safe_snr_ratio(delta_eff, se),
        snr_sq: safe_snr_ratio(delta_eff * delta_eff, var_mean),
        n_crit: safe_inv_sq_ratio(z2_v, delta_eff),
        n_crit_headroom: safe_inv_sq_ratio(z2_v, headroom),
        n_crit_uncapped: safe_inv_sq_ratio(z2_v, delta_expected),
        cantelli_win_upper_bound,
        cantelli_fail_lower_bound,
        rho,
        blowup_factor: safe_inv_sq_ratio(1.0, rho),
        n_prompts,
        k_samples,
        z,
    })
}
