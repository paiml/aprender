//! Pillar XVIII (`T18a`) margin-weighted risk sandwich and K-step trajectory accuracy drop.

use crate::error::{AprenderError, Result};

/// Margin-weighted risk summary satisfying the exact algebraic sandwich inequality (`T18a`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarginWeightedRisk {
    /// Unweighted mean divergence `(1 / L) * sum(d_t)`.
    pub mean_unweighted: f64,
    /// Margin-weighted risk `sum(d_t / m_t^2)`.
    pub mw_risk: f64,
    /// Exact sandwich envelope ratio `(m_max / m_min)^2`.
    pub envelope_ratio: f64,
}

fn validate_margin_step(idx: usize, d_t: f64, m_t: f64) -> Result<()> {
    if !d_t.is_finite() || !m_t.is_finite() {
        return Err(AprenderError::ValidationError {
            message: format!("step {idx} contains non-finite values: ({d_t}, {m_t})"),
        });
    }
    if d_t < 0.0 {
        return Err(AprenderError::InvalidHyperparameter {
            param: format!("steps[{idx}].d_t"),
            value: d_t.to_string(),
            constraint: ">= 0.0".to_string(),
        });
    }
    if m_t <= 0.0 {
        return Err(AprenderError::InvalidHyperparameter {
            param: format!("steps[{idx}].m_t"),
            value: m_t.to_string(),
            constraint: "> 0.0".to_string(),
        });
    }
    Ok(())
}

/// Compute unweighted KL mean, margin-weighted risk, and sandwich envelope ratio (`T18a`).
///
/// Uses `(d_t / m_t) / m_t` (short-circuiting `d_t == 0.0`) and `(m_max / m_min)^2` to prevent
/// underflow/overflow NaNs on extreme margins, failing closed if any derived metric is non-finite.
///
/// # Errors
/// Returns an error if `steps` is empty, any input is invalid, or any output overflows.
pub fn margin_weighted_risk(steps: &[(f64, f64)]) -> Result<MarginWeightedRisk> {
    if steps.is_empty() {
        return Err(AprenderError::InvalidHyperparameter {
            param: "steps".to_string(),
            value: "[]".to_string(),
            constraint: "non-empty slice".to_string(),
        });
    }

    let mut total_d = 0.0_f64;
    let mut mw_risk = 0.0_f64;
    let mut m_min = f64::INFINITY;
    let mut m_max = f64::NEG_INFINITY;

    for (idx, &(d_t, m_t)) in steps.iter().enumerate() {
        validate_margin_step(idx, d_t, m_t)?;
        total_d += d_t;
        if d_t > 0.0 {
            mw_risk += (d_t / m_t) / m_t;
        }
        m_min = m_min.min(m_t);
        m_max = m_max.max(m_t);
    }

    let mean_unweighted = total_d / (steps.len() as f64);
    let ratio = m_max / m_min;
    let envelope_ratio = ratio * ratio;

    if !mean_unweighted.is_finite() || !mw_risk.is_finite() || !envelope_ratio.is_finite() {
        return Err(AprenderError::ValidationError {
            message: format!(
                "margin_weighted_risk overflowed to non-finite \
                 (mean={mean_unweighted}, mw_risk={mw_risk}, envelope_ratio={envelope_ratio})"
            ),
        });
    }

    Ok(MarginWeightedRisk {
        mean_unweighted,
        mw_risk,
        envelope_ratio,
    })
}

/// Exact trajectory accuracy drop identity and universal K-step survival bounds (`T18a`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrajectoryAccuracyDrop {
    pub p_b: f64,
    pub p_q: f64,
    pub dp_flip: f64,
    pub h_star: f64,
    pub h_q: f64,
    pub k_checks: u32,
    pub survival_b: f64,
    pub survival_q: f64,
    pub survival_drop: f64,
    pub survival_drop_lower_bound: f64,
    pub survival_drop_upper_bound: f64,
    pub acc_b: f64,
    pub acc_q: f64,
    pub exact_drop: f64,
    pub flip_component: f64,
    pub hazard_component: f64,
    pub drop_lower_bound: f64,
    pub drop_upper_bound: f64,
}

fn validate_unit_prob(name: &str, val: f64) -> Result<()> {
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(AprenderError::InvalidHyperparameter {
            param: name.to_string(),
            value: val.to_string(),
            constraint: "finite in [0.0, 1.0]".to_string(),
        });
    }
    Ok(())
}

/// Compute exact trajectory accuracy drop identity and K-step convexity bounds (`T18a`).
///
/// # Errors
/// Returns an error if `k_checks < 1`, any input is non-finite, `p_b`/`h_star`/`h_q`
/// is outside `[0, 1]`, or `p_q = p_b - dp_flip` is outside `[-1e-12, 1 + 1e-12]`.
pub fn trajectory_accuracy_drop(
    p_b: f64,
    dp_flip: f64,
    h_star: f64,
    h_q: f64,
    k_checks: u32,
) -> Result<TrajectoryAccuracyDrop> {
    if k_checks < 1 {
        return Err(AprenderError::InvalidHyperparameter {
            param: "k_checks".to_string(),
            value: k_checks.to_string(),
            constraint: ">= 1".to_string(),
        });
    }
    validate_unit_prob("p_b", p_b)?;
    validate_unit_prob("h_star", h_star)?;
    validate_unit_prob("h_q", h_q)?;
    let p_q_raw = p_b - dp_flip;
    if !dp_flip.is_finite() || !(-1e-12..=(1.0 + 1e-12)).contains(&p_q_raw) {
        return Err(AprenderError::InvalidHyperparameter {
            param: "p_q = p_b - dp_flip".to_string(),
            value: p_q_raw.to_string(),
            constraint: "finite in [0.0, 1.0]".to_string(),
        });
    }
    let p_q = p_q_raw.clamp(0.0, 1.0);
    let k_f64 = f64::from(k_checks);
    let k_minus_1_f64 = f64::from(k_checks - 1);

    let survival_b = (1.0 - h_star).powf(k_f64);
    let survival_q = (1.0 - h_q).powf(k_f64);
    let survival_drop = survival_b - survival_q;
    let acc_b = survival_b * p_b;
    let acc_q = survival_q * p_q;
    let exact_drop = acc_b - acc_q;
    let flip_component = survival_q * dp_flip;
    let hazard_component = survival_drop * p_b;
    let dh = h_q - h_star;
    let survival_drop_lower_bound = k_f64 * dh * (1.0 - h_q).powf(k_minus_1_f64);
    let survival_drop_upper_bound = k_f64 * dh * (1.0 - h_star).powf(k_minus_1_f64);

    Ok(TrajectoryAccuracyDrop {
        p_b,
        p_q,
        dp_flip,
        h_star,
        h_q,
        k_checks,
        survival_b,
        survival_q,
        survival_drop,
        survival_drop_lower_bound,
        survival_drop_upper_bound,
        acc_b,
        acc_q,
        exact_drop,
        flip_component,
        hazard_component,
        drop_lower_bound: flip_component + survival_drop_lower_bound * p_b,
        drop_upper_bound: flip_component + survival_drop_upper_bound * p_b,
    })
}
