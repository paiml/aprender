//! Inversion-free coordinate-descent block refiner (Theorems 11 & 20b).

use crate::error::{AprenderError, Result};

/// Scale-relative Lyapunov acceptance factor for coordinate-descent flips.
const CDQ_LYAPUNOV_EPS: f64 = 1e-12;

fn param_err(
    param: impl Into<String>,
    value: impl Into<String>,
    constraint: &str,
) -> AprenderError {
    AprenderError::InvalidHyperparameter {
        param: param.into(),
        value: value.into(),
        constraint: constraint.to_string(),
    }
}

fn check_finite(name: &str, slice: &[f64]) -> Result<()> {
    if let Some((idx, &v)) = slice.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(AprenderError::ValidationError {
            message: format!("non-finite {name} entry at index {idx}: {v}"),
        });
    }
    Ok(())
}

fn validate_cdquant_inputs(
    w_orig: &[f64],
    q_init: &[i8],
    h_shrunk: &[f64],
    scale: f64,
    bounds: (i8, i8),
) -> Result<usize> {
    let (n, (q_min, q_max)) = (w_orig.len(), bounds);
    if n == 0 {
        return Err(param_err("w_orig", "[]", "non-empty slice"));
    }
    let expected_h = n
        .checked_mul(n)
        .ok_or_else(|| param_err("w_orig.len()", n.to_string(), "n * n overflow"))?;
    if q_init.len() != n || h_shrunk.len() != expected_h {
        return Err(AprenderError::DimensionMismatch {
            expected: format!("q={n}, H={n}x{n}"),
            actual: format!("q={}, H={}", q_init.len(), h_shrunk.len()),
        });
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(param_err("scale", scale.to_string(), "finite > 0.0"));
    }
    if q_min > q_max {
        return Err(param_err(
            "q_min..=q_max",
            format!("{q_min}..={q_max}"),
            "q_min <= q_max",
        ));
    }
    if let Some((i, &qi)) = q_init
        .iter()
        .enumerate()
        .find(|(_, &v)| v < q_min || v > q_max)
    {
        return Err(param_err(
            format!("q_init[{i}]"),
            qi.to_string(),
            "in [q_min, q_max]",
        ));
    }
    check_finite("weight", w_orig)?;
    check_finite("Hessian", h_shrunk)?;
    if let Some(i) = (0..n).find(|&i| h_shrunk[i * n + i] < 0.0) {
        return Err(AprenderError::ValidationError {
            message: format!("negative Hessian diagonal at index {i}"),
        });
    }
    Ok(n)
}

fn compute_sym_gradient(h_shrunk: &[f64], err: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| 0.5 * (h_shrunk[i * n + j] + h_shrunk[j * n + i]) * err[j])
                .sum()
        })
        .collect()
}

fn best_coordinate_step(
    q_i: i8,
    g_i: f64,
    h_ii: f64,
    scale: f64,
    q_min: i8,
    q_max: i8,
) -> (i8, f64) {
    let cands: [i8; 2] = if h_ii > 0.0 {
        let q_cont =
            (f64::from(q_i) - g_i / (h_ii * scale)).clamp(f64::from(q_min), f64::from(q_max));
        [
            (q_cont.floor() as i8).clamp(q_min, q_max),
            (q_cont.ceil() as i8).clamp(q_min, q_max),
        ]
    } else {
        [q_min, q_max]
    };
    let mut best = (q_i, 0.0_f64);
    for cand in cands {
        if cand == q_i {
            continue;
        }
        let de = f64::from(i16::from(cand) - i16::from(q_i)) * scale;
        let delta_l = 2.0 * de * g_i + h_ii * de * de;
        if delta_l < best.1 {
            best = (cand, delta_l);
        }
    }
    best
}

fn compute_quadratic_loss(h_shrunk: &[f64], err: &[f64], n: usize) -> f64 {
    (0..n)
        .map(|i| {
            let row = &h_shrunk[i * n..(i + 1) * n];
            let he_i: f64 = row.iter().zip(err.iter()).map(|(&h, &e)| h * e).sum();
            err[i] * he_i
        })
        .sum()
}

/// Inversion-free coordinate-descent block refiner (Theorems 11 & 20b).
///
/// Minimizes `L(q) = (q * scale - w_orig)^T H (q * scale - w_orig)` over integer codes
/// `q[i] in [q_min, q_max]` with per-pass exact gradient resynchronization and
/// scale-relative Lyapunov monotone acceptance (`delta_L < -1e-12 * (1 + |L|)`).
///
/// # Errors
/// Returns an error on empty or mismatched dimensions, out-of-range `q_init`,
/// non-finite inputs, `scale <= 0.0`, `q_min > q_max`, or negative Hessian diagonals.
pub fn cdquant_refine_block(
    w_orig: &[f64],
    q_init: &[i8],
    h_shrunk: &[f64],
    scale: f64,
    q_min: i8,
    q_max: i8,
    max_passes: usize,
) -> Result<(Vec<i8>, f64, usize)> {
    let n = validate_cdquant_inputs(w_orig, q_init, h_shrunk, scale, (q_min, q_max))?;
    let mut q = q_init.to_vec();
    let mut err: Vec<f64> = q
        .iter()
        .zip(w_orig.iter())
        .map(|(&qi, &wi)| f64::from(qi) * scale - wi)
        .collect();
    let mut accepted_flips: usize = 0;

    for _pass in 0..max_passes {
        let mut grad = compute_sym_gradient(h_shrunk, &err, n);
        let mut cur_loss = compute_quadratic_loss(h_shrunk, &err, n);
        let mut pass_flips: usize = 0;
        for i in 0..n {
            let (best_q, best_delta) =
                best_coordinate_step(q[i], grad[i], h_shrunk[i * n + i], scale, q_min, q_max);
            let tol = CDQ_LYAPUNOV_EPS * (1.0 + cur_loss.abs());
            if best_q != q[i] && best_delta < -tol {
                let de = f64::from(i16::from(best_q) - i16::from(q[i])) * scale;
                q[i] = best_q;
                err[i] += de;
                cur_loss += best_delta;
                for j in 0..n {
                    grad[j] += 0.5 * (h_shrunk[j * n + i] + h_shrunk[i * n + j]) * de;
                }
                pass_flips += 1;
                accepted_flips += 1;
            }
        }
        if pass_flips == 0 {
            break;
        }
    }

    Ok((q, compute_quadratic_loss(h_shrunk, &err, n), accepted_flips))
}
