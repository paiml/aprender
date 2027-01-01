//! IEEE-754 binary16 bracketing, 1D Hessian-Ray, and 2D `(d, dmin)` 4-corner KKT solvers.

use crate::error::{AprenderError, Result};

use super::shrinkage::{f16_bits_to_f64, f64_to_f16_bits_rne, F16_MAX_FINITE};

fn f16_next_up(bits: u16) -> u16 {
    if bits == 0x0000 || bits == 0x8000 {
        0x0001
    } else if (bits & 0x8000) == 0 {
        bits.saturating_add(1).min(0x7bff)
    } else {
        bits - 1
    }
}

fn f16_next_down(bits: u16) -> u16 {
    if bits == 0x0000 || bits == 0x8000 {
        0x8001
    } else if (bits & 0x8000) == 0 {
        bits - 1
    } else {
        bits.saturating_add(1).min(0xfbff)
    }
}

/// Compute exact IEEE-754 binary16 lower/upper bracketing values `(lo, hi)` for `val`.
#[must_use]
pub fn f64_to_f16_bracketing_pair(val: f64) -> (f64, f64) {
    if !val.is_finite() {
        return (val, val);
    }
    let clamped = val.clamp(-F16_MAX_FINITE, F16_MAX_FINITE);
    let r_bits = f64_to_f16_bits_rne(clamped);
    let r_val = f16_bits_to_f64(r_bits);
    if (r_val - clamped).abs() == 0.0 {
        (r_val, r_val)
    } else if r_val < clamped {
        (r_val, f16_bits_to_f64(f16_next_up(r_bits)))
    } else {
        (f16_bits_to_f64(f16_next_down(r_bits)), r_val)
    }
}

fn require_finite(label: &str, val: f64) -> Result<f64> {
    if val.is_finite() {
        Ok(val)
    } else {
        Err(AprenderError::ValidationError {
            message: format!("non-finite {label}: {val}"),
        })
    }
}

fn validate_2d_kkt_inputs(p11: f64, p12: f64, p22: f64, b1: f64, b2: f64) -> Result<f64> {
    for (name, val) in [
        ("p11", p11),
        ("p12", p12),
        ("p22", p22),
        ("b1", b1),
        ("b2", b2),
    ] {
        if !val.is_finite() {
            return Err(AprenderError::InvalidHyperparameter {
                param: name.to_string(),
                value: val.to_string(),
                constraint: "finite value".to_string(),
            });
        }
    }
    for (name, val) in [("p11", p11), ("p22", p22)] {
        if val <= 0.0 {
            return Err(AprenderError::InvalidHyperparameter {
                param: name.to_string(),
                value: val.to_string(),
                constraint: "strictly positive (> 0.0)".to_string(),
            });
        }
    }
    let det = require_finite("2D KKT determinant", p11 * p22 - p12 * p12)?;
    if det <= 0.0 {
        return Err(AprenderError::SingularMatrix { det });
    }
    Ok(det)
}

/// 1D Hessian-Ray FP16 scale optimizer minimizing `phi(d) = a * d^2 - 2 * b * d`.
///
/// Returns `(best_f16_as_f64, loss_reduction_over_naive)`.
///
/// # Errors
/// Returns an error if `a` or `b` is non-finite, `a <= 0.0`, or any intermediate or output
/// scale/objective overflows to a non-finite value.
pub fn hessian_ray_scale_f16(a: f64, b: f64) -> Result<(f64, f64)> {
    if !a.is_finite() || a <= 0.0 {
        return Err(AprenderError::InvalidHyperparameter {
            param: "a".to_string(),
            value: a.to_string(),
            constraint: "finite value > 0.0".to_string(),
        });
    }
    if !b.is_finite() {
        return Err(AprenderError::InvalidHyperparameter {
            param: "b".to_string(),
            value: b.to_string(),
            constraint: "finite value".to_string(),
        });
    }

    let d_star = require_finite("1D Hessian-ray optimum", b / a)?;
    let d_naive = require_finite(
        "1D Hessian-ray naive f16",
        f16_bits_to_f64(f64_to_f16_bits_rne(d_star)),
    )?;
    let (d_lo, d_hi) = f64_to_f16_bracketing_pair(d_star);
    let d_lo = require_finite("1D Hessian-ray d_lo", d_lo)?;
    let d_hi = require_finite("1D Hessian-ray d_hi", d_hi)?;

    let obj = |d: f64| a * d * d - 2.0 * b * d;
    let obj_lo = require_finite("1D Hessian-ray obj_lo", obj(d_lo))?;
    let obj_hi = require_finite("1D Hessian-ray obj_hi", obj(d_hi))?;
    let obj_naive = require_finite("1D Hessian-ray obj_naive", obj(d_naive))?;

    let (best_d, best_obj) = if obj_lo <= obj_hi {
        (d_lo, obj_lo)
    } else {
        (d_hi, obj_hi)
    };
    let loss_reduction = require_finite(
        "1D Hessian-ray loss_reduction",
        (obj_naive - best_obj).max(0.0),
    )?;
    Ok((best_d, loss_reduction))
}

/// Coupled 2D `(d, dmin)` KKT solver over all 4 bracketing FP16 corners (Theorem 20b).
///
/// Minimizes `Q(d, m) = p11*d^2 + 2*p12*d*m + p22*m^2 - 2*b1*d - 2*b2*m`.
/// Returns `(best_d, best_dmin, best_quad_obj)`.
///
/// # Errors
/// Returns an error if any input is non-finite, `p11 <= 0.0`, `p22 <= 0.0`,
/// `p11*p22 - p12^2 <= 0.0`, or any intermediate/output value is non-finite.
pub fn bilinear_2d_d_dmin_kkt(
    p11: f64,
    p12: f64,
    p22: f64,
    b1: f64,
    b2: f64,
) -> Result<(f64, f64, f64)> {
    let det = validate_2d_kkt_inputs(p11, p12, p22, b1, b2)?;
    let d_star = require_finite("2D KKT d_star", (p22 * b1 - p12 * b2) / det)?;
    let dmin_star = require_finite("2D KKT dmin_star", (p11 * b2 - p12 * b1) / det)?;

    let (d_lo, d_hi) = f64_to_f16_bracketing_pair(d_star);
    let (m_lo, m_hi) = f64_to_f16_bracketing_pair(dmin_star);
    let (d_lo, d_hi) = (
        require_finite("2D KKT d_lo", d_lo)?,
        require_finite("2D KKT d_hi", d_hi)?,
    );
    let (m_lo, m_hi) = (
        require_finite("2D KKT m_lo", m_lo)?,
        require_finite("2D KKT m_hi", m_hi)?,
    );

    let quad_obj = |d: f64, m: f64| {
        p11 * d * d + 2.0 * p12 * d * m + p22 * m * m - 2.0 * b1 * d - 2.0 * b2 * m
    };

    let corners = [(d_lo, m_lo), (d_lo, m_hi), (d_hi, m_lo), (d_hi, m_hi)];
    let first_obj = require_finite("2D KKT objective", quad_obj(d_lo, m_lo))?;
    let mut best = (d_lo, m_lo, first_obj);
    for &(d, m) in &corners[1..] {
        let obj = require_finite("2D KKT objective", quad_obj(d, m))?;
        if obj < best.2 {
            best = (d, m, obj);
        }
    }
    Ok(best)
}
