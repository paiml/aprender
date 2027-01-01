//! Multi-channel Goodhart proxy inversion cone and proportionality diagnostic (`T18b`).

use crate::error::{AprenderError, Result};

/// Multi-channel Goodhart proxy inversion cone & proportionality diagnostic (`T18b`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoodhartInversionReport {
    /// True-risk calibrated-channel weight `wc > 0`.
    pub wc: f64,
    /// True-risk off-support weight `woff > 0`.
    pub woff: f64,
    /// Proxy calibrated-channel weight `alpha > 0`.
    pub alpha: f64,
    /// Proxy off-support weight `beta > 0`.
    pub beta: f64,
    /// Calibrated-channel loss reduction `delta_c >= 0`.
    pub delta_c: f64,
    /// True-risk weight ratio `wc / woff`.
    pub weight_ratio_true: f64,
    /// Proxy weight ratio `alpha / beta`.
    pub weight_ratio_proxy: f64,
    /// Proportionality determinant `alpha * woff - beta * wc`.
    pub determinant: f64,
    /// Lower bound `(wc / woff) * delta_c` of the inversion cone.
    pub lower_bound: f64,
    /// Upper bound `(alpha / beta) * delta_c` of the inversion cone.
    pub upper_bound: f64,
    /// Width of the Goodhart inversion cone (`0.0` if empty).
    pub cone_width: f64,
    /// Whether `alpha * woff == beta * wc` within relative tolerance `1e-12`.
    pub is_proportional: bool,
    /// Equivalent to `is_proportional`: both false-promote and false-kill cones vanish.
    pub zero_inversion_guaranteed: bool,
    /// Whether a strictly positive Goodhart false-promote cone exists.
    pub inversion_cone_nonempty: bool,
    /// Midpoint `delta_off` witness inside the inversion cone (when non-empty).
    pub midpoint_delta_off: Option<f64>,
    /// Proxy change `Delta S < 0` at the midpoint witness.
    pub midpoint_proxy_delta: Option<f64>,
    /// True-risk change `Delta R > 0` at the midpoint witness.
    pub midpoint_true_risk_delta: Option<f64>,
}

/// Compute exact multi-channel Goodhart proxy inversion cone & proportionality diagnostic (`T18b`).
///
/// # Errors
/// Returns an error if any parameter is non-finite, any weight is `<= 0.0`, or `delta_c < 0.0`.
pub fn goodhart_inversion_window(
    wc: f64,
    woff: f64,
    alpha: f64,
    beta: f64,
    delta_c: f64,
) -> Result<GoodhartInversionReport> {
    for (name, val) in [
        ("wc", wc),
        ("woff", woff),
        ("alpha", alpha),
        ("beta", beta),
        ("delta_c", delta_c),
    ] {
        if !val.is_finite() {
            return Err(AprenderError::InvalidHyperparameter {
                param: name.to_string(),
                value: val.to_string(),
                constraint: "finite value".to_string(),
            });
        }
    }
    if wc <= 0.0 || woff <= 0.0 || alpha <= 0.0 || beta <= 0.0 {
        return Err(AprenderError::InvalidHyperparameter {
            param: "weights".to_string(),
            value: format!("({wc}, {woff}, {alpha}, {beta})"),
            constraint: "all weights must be > 0.0".to_string(),
        });
    }
    if delta_c < 0.0 {
        return Err(AprenderError::InvalidHyperparameter {
            param: "delta_c".to_string(),
            value: delta_c.to_string(),
            constraint: ">= 0.0".to_string(),
        });
    }

    let ratio_true = wc / woff;
    let ratio_proxy = alpha / beta;
    let lower_bound = ratio_true * delta_c;
    let upper_bound = ratio_proxy * delta_c;
    let lhs = alpha * woff;
    let rhs = beta * wc;
    let determinant = lhs - rhs;
    let tol = (1e-12 * lhs.abs().max(rhs.abs())).max(1e-15);
    let is_proportional = (lhs - rhs).abs() <= tol;

    let inversion_cone_nonempty = delta_c > 0.0 && upper_bound > lower_bound && !is_proportional;
    let cone_width = if inversion_cone_nonempty {
        upper_bound - lower_bound
    } else {
        0.0
    };

    let (midpoint_delta_off, midpoint_proxy_delta, midpoint_true_risk_delta) =
        if inversion_cone_nonempty {
            let mid = 0.5 * (lower_bound + upper_bound);
            let ds = -alpha * delta_c + beta * mid;
            let dr = -wc * delta_c + woff * mid;
            (Some(mid), Some(ds), Some(dr))
        } else {
            (None, None, None)
        };

    Ok(GoodhartInversionReport {
        wc,
        woff,
        alpha,
        beta,
        delta_c,
        weight_ratio_true: ratio_true,
        weight_ratio_proxy: ratio_proxy,
        determinant,
        lower_bound,
        upper_bound,
        cone_width,
        is_proportional,
        zero_inversion_guaranteed: is_proportional,
        inversion_cone_nonempty,
        midpoint_delta_off,
        midpoint_proxy_delta,
        midpoint_true_risk_delta,
    })
}
