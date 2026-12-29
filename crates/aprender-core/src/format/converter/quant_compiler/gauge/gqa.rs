//! GQA Wreath-Monomial V<->O bilinear gauge transform.

use crate::error::{AprenderError, Result};

use super::config::{check_finite_slice, GaugeBounds};

struct GqaShape {
    n_kv_heads: usize,
    n_q_heads: usize,
    head_dim: usize,
    d_model: usize,
    o_in_dim: usize,
    gqa_ratio: usize,
}

fn validate_permutation(perm: &[usize], head_dim: usize) -> Result<()> {
    if perm.len() != head_dim {
        return Err(AprenderError::DimensionMismatch {
            expected: format!("perm.len() == head_dim ({head_dim})"),
            actual: perm.len().to_string(),
        });
    }
    let mut seen = vec![false; head_dim];
    for &p in perm {
        if p >= head_dim || seen[p] {
            return Err(AprenderError::ValidationError {
                message: format!("Invalid permutation index {p} for head_dim={head_dim}"),
            });
        }
        seen[p] = true;
    }
    Ok(())
}

fn validate_gqa_vo_inputs(
    w_v_len: usize,
    w_o_len: usize,
    dims: (usize, usize, usize, usize),
    scales: &[f64],
    perm: Option<&[usize]>,
) -> Result<GqaShape> {
    let (n_kv_heads, n_q_heads, head_dim, d_model) = dims;
    if n_kv_heads == 0 || n_q_heads == 0 || head_dim == 0 || d_model == 0 {
        return Err(AprenderError::DimensionMismatch {
            expected: "n_kv_heads, n_q_heads, head_dim, d_model > 0".to_string(),
            actual: format!("{n_kv_heads}, {n_q_heads}, {head_dim}, {d_model}"),
        });
    }
    if n_q_heads % n_kv_heads != 0 {
        return Err(AprenderError::DimensionMismatch {
            expected: "n_q_heads divisible by n_kv_heads".to_string(),
            actual: format!("{n_q_heads} % {n_kv_heads}"),
        });
    }
    let v_out_dim = n_kv_heads.saturating_mul(head_dim);
    let o_in_dim = n_q_heads.saturating_mul(head_dim);
    if scales.len() != v_out_dim
        || w_v_len != v_out_dim.saturating_mul(d_model)
        || w_o_len != d_model.saturating_mul(o_in_dim)
    {
        return Err(AprenderError::DimensionMismatch {
            expected: format!(
                "scales={v_out_dim}, w_v={}, w_o={}",
                v_out_dim.saturating_mul(d_model),
                d_model.saturating_mul(o_in_dim)
            ),
            actual: format!("scales={}, w_v={w_v_len}, w_o={w_o_len}", scales.len()),
        });
    }
    if let Some(p) = perm {
        validate_permutation(p, head_dim)?;
    }
    Ok(GqaShape {
        n_kv_heads,
        n_q_heads,
        head_dim,
        d_model,
        o_in_dim,
        gqa_ratio: n_q_heads / n_kv_heads,
    })
}

fn inverse_scale_gqa_wo(w_o: &mut [f64], inv_scales: &[f64], s: &GqaShape) {
    for row in w_o.chunks_exact_mut(s.o_in_dim) {
        for h in 0..s.n_kv_heads {
            let kv_scales = &inv_scales[h * s.head_dim..(h + 1) * s.head_dim];
            for g in 0..s.gqa_ratio {
                let col_base = (h * s.gqa_ratio + g) * s.head_dim;
                for (val, &inv_s) in row[col_base..col_base + s.head_dim]
                    .iter_mut()
                    .zip(kv_scales.iter())
                {
                    *val *= inv_s;
                }
            }
        }
    }
}

fn permute_gqa_vo_heads(w_v: &mut [f64], w_o: &mut [f64], p: &[usize], s: &GqaShape) {
    let mut head_buf = vec![0.0_f64; s.head_dim * s.d_model];
    for h in 0..s.n_kv_heads {
        let head_start = h * s.head_dim * s.d_model;
        let head_slice = &mut w_v[head_start..head_start + s.head_dim * s.d_model];
        for (new_c, &old_c) in p.iter().enumerate() {
            let src = &head_slice[old_c * s.d_model..(old_c + 1) * s.d_model];
            head_buf[new_c * s.d_model..(new_c + 1) * s.d_model].copy_from_slice(src);
        }
        head_slice.copy_from_slice(&head_buf);
    }

    let mut col_buf = vec![0.0_f64; s.head_dim];
    for row in w_o.chunks_exact_mut(s.o_in_dim) {
        for q_head in 0..s.n_q_heads {
            let block = &mut row[q_head * s.head_dim..(q_head + 1) * s.head_dim];
            for (new_c, &old_c) in p.iter().enumerate() {
                col_buf[new_c] = block[old_c];
            }
            block.copy_from_slice(&col_buf);
        }
    }
}

/// Apply an exact GQA Wreath-Monomial V<->O bilinear gauge in place.
///
/// # Errors
/// Returns [`AprenderError`] on dimension mismatch, invalid GQA head ratio, invalid
/// permutation, non-finite inputs, or out-of-bounds scales.
#[allow(clippy::too_many_arguments)]
pub fn apply_gqa_vo_bilinear_gauge(
    w_v: &mut [f64],
    w_o: &mut [f64],
    n_kv_heads: usize,
    n_q_heads: usize,
    head_dim: usize,
    d_model: usize,
    scales: &[f64],
    perm: Option<&[usize]>,
    bounds: GaugeBounds,
) -> Result<()> {
    bounds.check_scales(scales)?;
    let shape = validate_gqa_vo_inputs(
        w_v.len(),
        w_o.len(),
        (n_kv_heads, n_q_heads, head_dim, d_model),
        scales,
        perm,
    )?;
    check_finite_slice("w_v", w_v)?;
    check_finite_slice("w_o", w_o)?;

    for (row_idx, &s) in scales.iter().enumerate() {
        for val in &mut w_v[row_idx * d_model..(row_idx + 1) * d_model] {
            *val *= s;
        }
    }
    let inv_scales: Vec<f64> = scales.iter().map(|&s| 1.0 / s).collect();
    inverse_scale_gqa_wo(w_o, &inv_scales, &shape);

    if let Some(p) = perm {
        permute_gqa_vo_heads(w_v, w_o, p, &shape);
    }
    Ok(())
}
