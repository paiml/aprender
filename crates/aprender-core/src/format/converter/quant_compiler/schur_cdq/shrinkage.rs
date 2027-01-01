//! Ledoit-Wolf linear Hessian shrinkage and exact direct `f64 <-> f16` RNE/bracketing.
//!
//! Direct `f64 -> binary16` round-to-nearest-even avoids `f32` double-rounding
//! (unlike `format::converter::f16_convert` which routes through `f32`).

use crate::error::{AprenderError, Result};

/// Default Ledoit-Wolf shrinkage coefficient (`eta = 0.28`).
pub const OMEGA_LW_ETA: f64 = 0.28;

/// Maximum finite IEEE-754 binary16 value (`65504.0`).
pub(super) const F16_MAX_FINITE: f64 = 65_504.0;

/// Relative symmetry tolerance for Hessian precondition validation.
const SYMMETRY_REL_TOL: f64 = 1e-9;

fn validate_lw_hessian(h: &[f64], dim: usize) -> Result<()> {
    for (idx, &val) in h.iter().enumerate() {
        if !val.is_finite() {
            return Err(AprenderError::ValidationError {
                message: format!("non-finite Hessian entry at index {idx}: {val}"),
            });
        }
    }
    for i in 0..dim {
        let diag = h[i * dim + i];
        if diag < 0.0 {
            return Err(AprenderError::ValidationError {
                message: format!("negative Hessian diagonal at index {i}: {diag}"),
            });
        }
        for j in (i + 1)..dim {
            let hij = h[i * dim + j];
            let hji = h[j * dim + i];
            let tol = SYMMETRY_REL_TOL * (1.0 + hij.abs().max(hji.abs()));
            if (hij - hji).abs() > tol {
                return Err(AprenderError::ValidationError {
                    message: format!("asymmetric Hessian at ({i}, {j}): {hij} != {hji}"),
                });
            }
        }
    }
    Ok(())
}

/// Apply exact Ledoit-Wolf linear shrinkage to a symmetric PSD `[dim, dim]` matrix:
/// `S_eta(H) = (1 - eta) * H + eta * diag(diag(H))`.
///
/// # Errors
/// Returns an error if `dim == 0`, `h.len() != dim * dim`, `eta` is outside `[0.0, 1.0]`
/// or non-finite, or `h` is non-finite, asymmetric, or has negative diagonals.
pub fn apply_lw_shrinkage(h: &[f64], dim: usize, eta: f64) -> Result<Vec<f64>> {
    if dim == 0 {
        return Err(AprenderError::InvalidHyperparameter {
            param: "dim".into(),
            value: "0".into(),
            constraint: "dim > 0".into(),
        });
    }
    let expected = dim
        .checked_mul(dim)
        .ok_or_else(|| AprenderError::InvalidHyperparameter {
            param: "dim".into(),
            value: dim.to_string(),
            constraint: "dim * dim must not overflow usize".into(),
        })?;
    if h.len() != expected {
        return Err(AprenderError::DimensionMismatch {
            expected: format!("{dim}x{dim} ({expected})"),
            actual: h.len().to_string(),
        });
    }
    if !eta.is_finite() || !(0.0..=1.0).contains(&eta) {
        return Err(AprenderError::InvalidHyperparameter {
            param: "eta".into(),
            value: eta.to_string(),
            constraint: "finite value in [0.0, 1.0]".into(),
        });
    }
    validate_lw_hessian(h, dim)?;

    let off_scale = 1.0 - eta;
    let out = (0..dim)
        .flat_map(|row| {
            (0..dim).map(move |col| {
                let val = h[row * dim + col];
                if row == col {
                    val
                } else {
                    off_scale * val
                }
            })
        })
        .collect();
    Ok(out)
}

/// Convert an IEEE-754 binary16 bit pattern to `f64`.
pub(super) fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = (bits >> 15) & 1;
    let exp = (bits >> 10) & 0x1f;
    let mant = bits & 0x03ff;

    let mag = match exp {
        0 => f64::from(mant) * 2.0_f64.powi(-24),
        31 if mant == 0 => f64::INFINITY,
        31 => return f64::NAN,
        _ => (1.0 + f64::from(mant) / 1024.0) * 2.0_f64.powi(i32::from(exp) - 15),
    };
    if sign != 0 {
        -mag
    } else {
        mag
    }
}

fn rne_round_shift(sig64: u64, shift: u32) -> (u16, u16) {
    let mant = (sig64 >> shift) as u16;
    let rem = sig64 & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let round_up = u16::from(rem > half || (rem == half && (mant & 1) == 1));
    (mant, round_up)
}

/// Direct `f64 -> binary16` RNE conversion (avoids `f32` double-rounding), clamped to `+/- 65504.0`.
pub(super) fn f64_to_f16_bits_rne(val: f64) -> u16 {
    if val.is_nan() {
        return 0x7e00;
    }
    let clamped = val.clamp(-F16_MAX_FINITE, F16_MAX_FINITE);
    let bits = clamped.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    if clamped == 0.0 {
        return sign;
    }

    let exp64 = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let sig64 = (bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000;

    if exp64 >= -14 {
        let (mant, round_up) = rne_round_shift(sig64, 42);
        let mut biased_exp = (exp64 + 15) as u16;
        let mut m = (mant & 0x03ff) + round_up;
        if m == 0x0400 {
            m = 0;
            biased_exp += 1;
        }
        if biased_exp >= 31 {
            return sign | 0x7bff;
        }
        sign | (biased_exp << 10) | m
    } else if exp64 >= -25 {
        let (mant, round_up) = rne_round_shift(sig64, (-14 - exp64) as u32 + 42);
        sign | (mant + round_up)
    } else {
        sign
    }
}
