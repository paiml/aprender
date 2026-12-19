//! Fused `wasm32::simd128` per-head QK-`RMSNorm` + NeoX `RoPE` rotation.
//!
//! Fuses per-head `RMSNorm` (`x * inv_rms * w`) directly into split-half NeoX `RoPE`
//! rotation (`(n1 * c - n2 * s, n1 * s + n2 * c)`) in a single register-resident pass
//! with zero intermediate normalized Q/K buffer.

use crate::error::{RealizarError, Result};

/// Minimum head dimension granularity (`half = head_dim / 2` is a multiple of 4 for `f32x4`).
pub const QK_ROPE_HEAD_ALIGN: usize = 8;

/// Pure-CPU unconditional shape & `eps` validator for fused QK-RMSNorm + RoPE.
///
/// `lens = [x_len, w_len, cos_len, sin_len, out_len]`. Returns `num_heads = x_len / head_dim`.
pub fn validate_qk_rmsnorm_rope(lens: [usize; 5], head_dim: usize, eps: f32) -> Result<usize> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(RealizarError::InvalidShape {
            reason: format!("eps must be finite and >= 0.0, got {eps}"),
        });
    }
    if head_dim == 0 || !head_dim.is_multiple_of(QK_ROPE_HEAD_ALIGN) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "head_dim {head_dim} must be non-zero multiple of {QK_ROPE_HEAD_ALIGN}"
            ),
        });
    }
    let [x, w, c, s, out] = lens;
    if x == 0 || !x.is_multiple_of(head_dim) {
        return Err(RealizarError::InvalidShape {
            reason: format!("x len {x} must be non-zero multiple of head_dim {head_dim}"),
        });
    }
    let half = head_dim / 2;
    if w != head_dim || c != half || s != half || out != x {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "shape mismatch: w={w} cos={c} sin={s} out={out} (x={x}, head_dim={head_dim})"
            ),
        });
    }
    Ok(x / head_dim)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::*;

    #[inline]
    unsafe fn head_inv_rms(xp: *const f32, head_dim: usize, eps: f32) -> f32 {
        let (mut a0, mut a1) = (f32x4_splat(0.0), f32x4_splat(0.0));
        for i in (0..head_dim).step_by(8) {
            let v0 = v128_load(xp.add(i).cast());
            let v1 = v128_load(xp.add(i + 4).cast());
            a0 = f32x4_add(a0, f32x4_mul(v0, v0));
            a1 = f32x4_add(a1, f32x4_mul(v1, v1));
        }
        let s = f32x4_add(a0, a1);
        let ss = f32x4_extract_lane::<0>(s)
            + f32x4_extract_lane::<1>(s)
            + f32x4_extract_lane::<2>(s)
            + f32x4_extract_lane::<3>(s);
        1.0 / (ss / head_dim as f32 + eps).sqrt()
    }

    pub(super) fn qk_rmsnorm_rope(
        x: *const f32,
        w: &[f32],
        cos: &[f32],
        sin: &[f32],
        out: *mut f32,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) {
        let half = head_dim / 2;
        let (wp, cp, sp) = (w.as_ptr(), cos.as_ptr(), sin.as_ptr());
        // SAFETY: callers validated `x`/`out` have `num_heads * head_dim` elements,
        // `head_dim % 8 == 0`, `w.len() == head_dim`, and `cos.len() == sin.len() == half`.
        unsafe {
            for h in 0..num_heads {
                let base = h * head_dim;
                let xh = x.add(base);
                let oh = out.add(base);
                let vinv = f32x4_splat(head_inv_rms(xh, head_dim, eps));
                for i in (0..half).step_by(4) {
                    let x1 = v128_load(xh.add(i).cast());
                    let x2 = v128_load(xh.add(half + i).cast());
                    let w1 = v128_load(wp.add(i).cast());
                    let w2 = v128_load(wp.add(half + i).cast());
                    let c = v128_load(cp.add(i).cast());
                    let s = v128_load(sp.add(i).cast());
                    let n1 = f32x4_mul(f32x4_mul(x1, vinv), w1);
                    let n2 = f32x4_mul(f32x4_mul(x2, vinv), w2);
                    v128_store(
                        oh.add(i).cast(),
                        f32x4_sub(f32x4_mul(n1, c), f32x4_mul(n2, s)),
                    );
                    v128_store(
                        oh.add(half + i).cast(),
                        f32x4_add(f32x4_mul(n1, s), f32x4_mul(n2, c)),
                    );
                }
            }
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn qk_rmsnorm_rope_scalar(
    x: &[f32],
    w: &[f32],
    cos: &[f32],
    sin: &[f32],
    out: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let base = h * head_dim;
        let ss: f32 = x[base..base + head_dim].iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for i in 0..half {
            let n1 = (x[base + i] * inv) * w[i];
            let n2 = (x[base + half + i] * inv) * w[half + i];
            let (c, s) = (cos[i], sin[i]);
            out[base + i] = n1 * c - n2 * s;
            out[base + half + i] = n1 * s + n2 * c;
        }
    }
}

/// Fused per-head QK-`RMSNorm` + NeoX `RoPE` rotation into `out` (zero intermediate buffer).
pub fn fused_qk_rmsnorm_rope_into(
    x: &[f32],
    w: &[f32],
    cos: &[f32],
    sin: &[f32],
    head_dim: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<()> {
    let nh = validate_qk_rmsnorm_rope(
        [x.len(), w.len(), cos.len(), sin.len(), out.len()],
        head_dim,
        eps,
    )?;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    imp::qk_rmsnorm_rope(x.as_ptr(), w, cos, sin, out.as_mut_ptr(), nh, head_dim, eps);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    qk_rmsnorm_rope_scalar(x, w, cos, sin, out, nh, head_dim, eps);
    Ok(())
}

/// In-place fused per-head QK-`RMSNorm` + NeoX `RoPE` rotation on `x` (zero extra buffers).
pub fn fused_qk_rmsnorm_rope_inplace(
    x: &mut [f32],
    w: &[f32],
    cos: &[f32],
    sin: &[f32],
    head_dim: usize,
    eps: f32,
) -> Result<()> {
    let nh = validate_qk_rmsnorm_rope(
        [x.len(), w.len(), cos.len(), sin.len(), x.len()],
        head_dim,
        eps,
    )?;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    imp::qk_rmsnorm_rope(x.as_ptr(), w, cos, sin, x.as_mut_ptr(), nh, head_dim, eps);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let half = head_dim / 2;
        for h in 0..nh {
            let base = h * head_dim;
            let ss: f32 = x[base..base + head_dim].iter().map(|&v| v * v).sum();
            let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
            for i in 0..half {
                let n1 = (x[base + i] * inv) * w[i];
                let n2 = (x[base + half + i] * inv) * w[half + i];
                let (c, s) = (cos[i], sin[i]);
                x[base + i] = n1 * c - n2 * s;
                x[base + half + i] = n1 * s + n2 * c;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "wasm_simd_qk_rope_tests.rs"]
mod tests;
