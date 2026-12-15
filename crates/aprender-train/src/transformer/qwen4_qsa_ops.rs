//! Qwen4 QSA layer 3 autograd ops: partial RoPE (25%) (#8892, G9 S8a).

use crate::transformer::qwen4_gated_residual::wrap_op;
use crate::{Error, Result, Tensor};

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidParameter(msg.into())
}

fn check_finite(name: &str, data: &[f32]) -> Result<()> {
    if data.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(err(format!("qwen4_qsa_ops: non-finite values in {name}")))
    }
}

fn rope_rotate(
    buf: &mut [f32],
    src: &[f32],
    dims: (usize, usize, usize, usize),
    inv_freq: &[f64],
    sign: f32,
) {
    let (seq, n_heads, head_dim, pos_offset) = dims;
    let half = inv_freq.len();
    for t in 0..seq {
        let pos = (pos_offset + t) as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for (i, &freq) in inv_freq.iter().enumerate() {
                let angle = pos * freq;
                let (sin_a, cos_a) = (angle.sin() as f32 * sign, angle.cos() as f32);
                let (x0, x1) = (src[base + i], src[base + half + i]);
                buf[base + i] = x0 * cos_a - x1 * sin_a;
                buf[base + half + i] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
}

/// Apply partial rotary position embedding to the first `rotary_dim` channels of `x`.
pub fn partial_rope_tensor(
    x: &Tensor,
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    pos_offset: usize,
) -> Result<Tensor> {
    if seq == 0
        || n_heads == 0
        || head_dim == 0
        || rotary_dim > head_dim
        || !rotary_dim.is_multiple_of(2)
        || !theta.is_finite()
        || theta <= 0.0
    {
        return Err(err("partial_rope_tensor: invalid dimensions or theta"));
    }
    if x.len() != seq * n_heads * head_dim {
        return Err(err(format!(
            "partial_rope_tensor: len {} != expected {}",
            x.len(),
            seq * n_heads * head_dim
        )));
    }
    let xd = x.data().to_vec();
    check_finite("x", &xd)?;
    let inv_freq: Vec<f64> = (0..rotary_dim / 2)
        .map(|i| (theta as f64).powf(-(2.0 * i as f64) / (rotary_dim as f64)))
        .collect();
    let mut out = xd.clone();
    rope_rotate(&mut out, &xd, (seq, n_heads, head_dim, pos_offset), &inv_freq, 1.0);
    Ok(wrap_op(out, [x], move |g| {
        let mut gx = g.to_vec();
        rope_rotate(&mut gx, g, (seq, n_heads, head_dim, pos_offset), &inv_freq, -1.0);
        Some([gx])
    }))
}
