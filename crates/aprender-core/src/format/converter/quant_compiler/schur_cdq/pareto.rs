//! Margin-weighted token criticality, post-softcap Fisher Jacobian, and deployed-stream Pareto guard.

use crate::error::{AprenderError, Result};

/// Default final logit softcap (`tau = 20.0`).
pub const OMEGA_SOFTCAP: f64 = 20.0;

/// Lower clipping bound for margin-weighted token criticality (`0.25`).
pub const MARGIN_CLIP_MIN: f64 = 0.25;

/// Upper clipping bound for margin-weighted token criticality (`4.0`).
pub const MARGIN_CLIP_MAX: f64 = 4.0;

/// Compute margin-weighted token criticality `omega_t = clip(1 / m_t^2, 0.25, 4.0)`.
///
/// # Errors
/// Returns an error if `top2_margin` is non-finite or `<= 0.0`.
pub fn margin_weighted_token_criticality(top2_margin: f64) -> Result<f64> {
    if !top2_margin.is_finite() || top2_margin <= 0.0 {
        return Err(AprenderError::InvalidHyperparameter {
            param: "top2_margin".to_string(),
            value: top2_margin.to_string(),
            constraint: "finite value > 0.0".to_string(),
        });
    }
    if top2_margin <= 0.5 {
        return Ok(MARGIN_CLIP_MAX);
    }
    if top2_margin >= 2.0 {
        return Ok(MARGIN_CLIP_MIN);
    }
    let inv = 1.0 / top2_margin;
    Ok((inv * inv).clamp(MARGIN_CLIP_MIN, MARGIN_CLIP_MAX))
}

/// Compute the exact post-softcap Fisher squared Jacobian:
/// `(dz / du)^2 = (1 - (z / tau)^2)^2` for `|z| < tau`, clamped to `0.0` at `|z| >= tau`.
///
/// # Errors
/// Returns an error if `logit` or `softcap` is non-finite or `softcap <= 0.0`.
pub fn softcap_fisher_jacobian_sq(logit: f64, softcap: f64) -> Result<f64> {
    if !logit.is_finite() {
        return Err(AprenderError::InvalidHyperparameter {
            param: "logit".to_string(),
            value: logit.to_string(),
            constraint: "finite value".to_string(),
        });
    }
    if !softcap.is_finite() || softcap <= 0.0 {
        return Err(AprenderError::InvalidHyperparameter {
            param: "softcap".to_string(),
            value: softcap.to_string(),
            constraint: "finite value > 0.0".to_string(),
        });
    }
    let ratio = logit.abs() / softcap;
    if ratio >= 1.0 {
        return Ok(0.0);
    }
    let jac = 1.0 - ratio * ratio;
    Ok(jac * jac)
}

/// Configuration for the deployed-stream (`hv_q`) multi-domain Pareto & spike guard
/// (Boundary Laws #7 & #14).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeployedStreamGuardConfig {
    /// Maximum allowed per-domain relative loss ratio (`cand / base`, default `1.02`).
    pub domain_tol: f64,
    /// Maximum allowed worst-case spike ratio (`cand_l_max / base_l_max`, default `1.15`).
    pub l_max_tol: f64,
    /// Maximum allowed 99.9th-percentile tail ratio (`cand_p999 / base_p999`, default `1.03`).
    pub p999_tol: f64,
}

impl Default for DeployedStreamGuardConfig {
    fn default() -> Self {
        Self {
            domain_tol: 1.02,
            l_max_tol: 1.15,
            p999_tol: 1.03,
        }
    }
}

fn validate_non_negative_scalars(
    pairs: &[(&str, f64)],
    min_val: f64,
    constraint: &str,
) -> Result<()> {
    for &(name, val) in pairs {
        if !val.is_finite() || val < min_val {
            return Err(AprenderError::InvalidHyperparameter {
                param: name.to_string(),
                value: val.to_string(),
                constraint: constraint.to_string(),
            });
        }
    }
    Ok(())
}

/// Enforce per-domain Pareto safety and tail-spike guards strictly on the deployed
/// quantized activation stream `hv_q` (Boundary Laws #7 & #14).
///
/// # Errors
/// Returns an error if domain slices are empty or mismatched in length, or if any
/// loss or tolerance value is non-finite or out of range.
pub fn check_deployed_stream_pareto_guard(
    base_domain_losses: &[f64],
    cand_domain_losses: &[f64],
    base_l_max: f64,
    cand_l_max: f64,
    base_p999: f64,
    cand_p999: f64,
    cfg: &DeployedStreamGuardConfig,
) -> Result<bool> {
    if base_domain_losses.is_empty() {
        return Err(AprenderError::InvalidHyperparameter {
            param: "base_domain_losses".to_string(),
            value: "[]".to_string(),
            constraint: "non-empty slice".to_string(),
        });
    }
    if base_domain_losses.len() != cand_domain_losses.len() {
        return Err(AprenderError::DimensionMismatch {
            expected: base_domain_losses.len().to_string(),
            actual: cand_domain_losses.len().to_string(),
        });
    }
    validate_non_negative_scalars(
        &[
            ("domain_tol", cfg.domain_tol),
            ("l_max_tol", cfg.l_max_tol),
            ("p999_tol", cfg.p999_tol),
        ],
        1.0,
        "finite value >= 1.0",
    )?;
    validate_non_negative_scalars(
        &[
            ("base_l_max", base_l_max),
            ("cand_l_max", cand_l_max),
            ("base_p999", base_p999),
            ("cand_p999", cand_p999),
        ],
        0.0,
        "finite value >= 0.0",
    )?;

    for (idx, (&base, &cand)) in base_domain_losses
        .iter()
        .zip(cand_domain_losses.iter())
        .enumerate()
    {
        if !base.is_finite() || base < 0.0 || !cand.is_finite() || cand < 0.0 {
            return Err(AprenderError::ValidationError {
                message: format!(
                    "domain loss at index {idx} must be finite and >= 0.0 (base={base}, cand={cand})"
                ),
            });
        }
        if cand > base * cfg.domain_tol {
            return Ok(false);
        }
    }

    Ok(cand_l_max <= base_l_max * cfg.l_max_tol && cand_p999 <= base_p999 * cfg.p999_tol)
}
