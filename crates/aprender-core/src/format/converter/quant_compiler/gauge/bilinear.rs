//! SwiGLU Up<->Down and Pre-Norm diagonal bilinear gauge transforms.

use crate::error::{AprenderError, Result};

use super::config::{check_finite_slice, GaugeBounds, GaugeConfig};

fn check_row_scaled_finite(mat: &[f64], cols: usize, scales: &[f64], name: &str) -> Result<()> {
    for (i, (&s, row)) in scales.iter().zip(mat.chunks_exact(cols)).enumerate() {
        if row.iter().any(|&v| !(v * s).is_finite()) {
            return Err(AprenderError::ValidationError {
                message: format!("Gauge overflow scaling {name} row {i}"),
            });
        }
    }
    Ok(())
}

fn check_col_scaled_finite(mat: &[f64], cols: usize, scales: &[f64], name: &str) -> Result<()> {
    for row in mat.chunks_exact(cols) {
        if row
            .iter()
            .zip(scales.iter())
            .any(|(&v, &s)| !(v * s).is_finite())
        {
            return Err(AprenderError::ValidationError {
                message: format!("Gauge overflow scaling {name} columns"),
            });
        }
    }
    Ok(())
}

fn scale_rows_in_place(mat: &mut [f64], cols: usize, scales: &[f64]) {
    for (&s, row) in scales.iter().zip(mat.chunks_exact_mut(cols)) {
        for val in row.iter_mut() {
            *val *= s;
        }
    }
}

fn scale_cols_in_place(mat: &mut [f64], cols: usize, scales: &[f64]) {
    for row in mat.chunks_exact_mut(cols) {
        for (val, &s) in row.iter_mut().zip(scales.iter()) {
            *val *= s;
        }
    }
}

/// Apply an exact SwiGLU Up<->Down bilinear monomial gauge in place.
///
/// - `w_up`: row-major `[d_ff, d_model]` — row `i` is multiplied by `scales[i]`.
/// - `w_down`: row-major `[d_model, d_ff]` — column `i` is multiplied by `1.0 / scales[i]`.
///
/// Preserves `W_down (silu(W_gate x) * (W_up x))` identically for all inputs `x`.
///
/// # Errors
/// Returns [`AprenderError`] on dimension mismatch, non-finite inputs/overflow, or
/// out-of-bounds scales.
pub fn apply_swiglu_bilinear_gauge(
    w_up: &mut [f64],
    w_down: &mut [f64],
    d_ff: usize,
    d_model: usize,
    scales: &[f64],
    bounds: GaugeBounds,
) -> Result<()> {
    bounds.check_scales(scales)?;
    if d_ff == 0 || d_model == 0 {
        return Err(AprenderError::DimensionMismatch {
            expected: "d_ff > 0 and d_model > 0".to_string(),
            actual: format!("d_ff={d_ff}, d_model={d_model}"),
        });
    }
    if scales.len() != d_ff {
        return Err(AprenderError::DimensionMismatch {
            expected: format!("scales.len() == d_ff ({d_ff})"),
            actual: format!("{}", scales.len()),
        });
    }
    let expected = d_ff
        .checked_mul(d_model)
        .ok_or_else(|| AprenderError::ValidationError {
            message: format!("SwiGLU matrix size overflow: {d_ff}x{d_model}"),
        })?;
    if w_up.len() != expected || w_down.len() != expected {
        return Err(AprenderError::DimensionMismatch {
            expected: format!("w_up.len() == w_down.len() == {expected}"),
            actual: format!("w_up={}, w_down={}", w_up.len(), w_down.len()),
        });
    }
    check_finite_slice("w_up", w_up)?;
    check_finite_slice("w_down", w_down)?;

    let inv_scales: Vec<f64> = scales.iter().map(|&s| 1.0 / s).collect();
    check_row_scaled_finite(w_up, d_model, scales, "w_up")?;
    check_col_scaled_finite(w_down, d_ff, &inv_scales, "w_down")?;

    scale_rows_in_place(w_up, d_model, scales);
    scale_cols_in_place(w_down, d_ff, &inv_scales);
    Ok(())
}

fn validate_prenorm_weights(
    linear_weights: &[&mut [f64]],
    d_model: usize,
    scales: &[f64],
) -> Result<()> {
    if linear_weights.is_empty() {
        return Err(AprenderError::ValidationError {
            message: "apply_prenorm_diagonal_gauge requires at least one downstream linear weight"
                .to_string(),
        });
    }
    for (idx, w) in linear_weights.iter().enumerate() {
        if w.is_empty() || w.len() % d_model != 0 {
            return Err(AprenderError::DimensionMismatch {
                expected: format!("linear_weights[{idx}].len() non-empty multiple of {d_model}"),
                actual: format!("{}", w.len()),
            });
        }
        let name = format!("linear_weights[{idx}]");
        check_finite_slice(&name, w)?;
        check_col_scaled_finite(w, d_model, scales, &name)?;
    }
    Ok(())
}

/// Apply an exact bounded Pre-Norm diagonal gauge in place.
///
/// Updates `norm_gamma[j] /= scales[j]` and multiplies column `j` of every downstream
/// linear projection matrix `W` (`[out_dim, d_model]` row-major) by `scales[j]`,
/// preserving `W (norm_gamma * rmsnorm(x))` identically.
///
/// # Errors
/// Returns [`AprenderError`] on invalid [`GaugeConfig`], empty `linear_weights`,
/// dimension mismatch, non-finite values/overflow, or out-of-bounds scales.
pub fn apply_prenorm_diagonal_gauge(
    norm_gamma: &mut [f64],
    linear_weights: &mut [&mut [f64]],
    d_model: usize,
    scales: &[f64],
    cfg: &GaugeConfig,
) -> Result<()> {
    cfg.validate()?;
    cfg.bounds.check_scales(scales)?;

    if d_model == 0 {
        return Err(AprenderError::DimensionMismatch {
            expected: "d_model > 0".to_string(),
            actual: "0".to_string(),
        });
    }
    if norm_gamma.len() != d_model || scales.len() != d_model {
        return Err(AprenderError::DimensionMismatch {
            expected: format!("norm_gamma.len() == scales.len() == d_model ({d_model})"),
            actual: format!("norm_gamma={}, scales={}", norm_gamma.len(), scales.len()),
        });
    }
    check_finite_slice("norm_gamma", norm_gamma)?;
    if norm_gamma
        .iter()
        .zip(scales.iter())
        .any(|(&g, &s)| !(g / s).is_finite())
    {
        return Err(AprenderError::ValidationError {
            message: "Pre-norm gauge overflow scaling norm_gamma".to_string(),
        });
    }
    validate_prenorm_weights(linear_weights, d_model, scales)?;

    for (g, &s) in norm_gamma.iter_mut().zip(scales.iter()) {
        *g /= s;
    }
    for w in linear_weights.iter_mut() {
        scale_cols_in_place(w, d_model, scales);
    }
    Ok(())
}
