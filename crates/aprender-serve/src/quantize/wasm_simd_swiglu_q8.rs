//! Fused `wasm32::simd128` `SwiGLU` + `Q8_0` and `Q8_K` (+ `bsums`) in-place quantization.
//!
//! Computes `silu(gate) * up` directly into `Q8_0` or `Q8_K` blocks in L1 stack/registers
//! with zero intermediate F32 FFN hidden buffer allocation.

use super::types::QK_K;
use crate::error::{RealizarError, Result};

/// Elements per `Q8_0` block.
pub const Q8_0_BLOCK: usize = 32;
/// `Q8_K` sub-block `bsums` count per 256-element super-block (`256 / 16 = 16`).
pub const Q8K_BSUMS_PER_SB: usize = 16;

#[inline]
fn scale_inv(max_abs: f32) -> (f32, f32) {
    if max_abs > 1e-10 {
        (max_abs / 127.0, 127.0 / max_abs)
    } else {
        (1.0 / 127.0, 0.0)
    }
}

fn validate_common(g: usize, u: usize, sc: usize, q: usize, blk: usize) -> Result<usize> {
    if g == 0 || !g.is_multiple_of(blk) {
        return Err(RealizarError::InvalidShape {
            reason: format!("gate len {g} must be non-zero multiple of {blk}"),
        });
    }
    let nb = g / blk;
    if u != g || sc != nb || q != g {
        return Err(RealizarError::InvalidShape {
            reason: format!("shape mismatch: up={u} sc={sc} q={q} (g={g}, nb={nb})"),
        });
    }
    Ok(nb)
}

/// Pure-CPU unconditional shape validator for `fused_swiglu_q8_0_into` (`[g, u, sc, q]`).
pub fn validate_swiglu_q8_0(lens: [usize; 4]) -> Result<usize> {
    validate_common(lens[0], lens[1], lens[2], lens[3], Q8_0_BLOCK)
}

/// Pure-CPU unconditional shape validator for `fused_swiglu_q8_k_into` (`[g, u, sc, q, b]`).
pub fn validate_swiglu_q8_k(lens: [usize; 5]) -> Result<usize> {
    let nsb = validate_common(lens[0], lens[1], lens[2], lens[3], QK_K)?;
    if lens[4] != nsb * Q8K_BSUMS_PER_SB {
        return Err(RealizarError::InvalidShape {
            reason: format!("bsums len {} != {}", lens[4], nsb * Q8K_BSUMS_PER_SB),
        });
    }
    Ok(nsb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::super::wasm_simd_ops::exp_f32x4;
    use super::scale_inv;
    use core::arch::wasm32::*;

    #[inline]
    fn q8(bp: *const f32, o: usize, vinv: v128, clo: v128, chi: v128) -> v128 {
        // SAFETY: caller ensures `o + 8 <= BLK`.
        let q4 = |k| unsafe {
            let v = f32x4_mul(v128_load(bp.add(k).cast()), vinv);
            i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(f32x4_min(v, chi), clo)))
        };
        i16x8_narrow_i32x4(q4(o), q4(o + 4))
    }

    pub(super) fn swiglu_quant<const BLK: usize>(
        in_gu: (&[f32], &[f32]),
        out_sq: (&mut [f32], &mut [i8]),
        mut bs: Option<&mut [i16]>,
        nb: usize,
    ) {
        let (gp, up_p, qp) = (in_gu.0.as_ptr(), in_gu.1.as_ptr(), out_sq.1.as_mut_ptr());
        let (one, clo, chi) = (f32x4_splat(1.0), f32x4_splat(-127.0), f32x4_splat(127.0));
        let (subs, mut buf) = (BLK / 16, [0.0f32; BLK]);
        // SAFETY: callers validated `nb * BLK == g.len() == u.len() == q.len()`, `sc.len() == nb`,
        // and `bs.len() == nb * (BLK / 16)` when `Some`.
        unsafe {
            let bp = buf.as_mut_ptr();
            for b in 0..nb {
                let (base, mut vmax) = (b * BLK, f32x4_splat(0.0));
                for i in (0..BLK).step_by(4) {
                    let g = v128_load(gp.add(base + i).cast());
                    let u = v128_load(up_p.add(base + i).cast());
                    let v = f32x4_mul(f32x4_div(g, f32x4_add(one, exp_f32x4(f32x4_neg(g)))), u);
                    v128_store(bp.add(i).cast(), v);
                    vmax = f32x4_pmax(vmax, f32x4_abs(v));
                }
                let m1 = f32x4_pmax(vmax, i32x4_shuffle::<2, 3, 0, 1>(vmax, vmax));
                let max_abs =
                    f32x4_extract_lane::<0>(f32x4_pmax(m1, i32x4_shuffle::<1, 0, 3, 2>(m1, m1)));
                let (scale, inv) = scale_inv(max_abs);
                *out_sq.0.get_unchecked_mut(b) = scale;
                let vinv = f32x4_splat(inv);
                for sub in 0..subs {
                    let o = sub * 16;
                    let qv = i8x16_narrow_i16x8(
                        q8(bp, o, vinv, clo, chi),
                        q8(bp, o + 8, vinv, clo, chi),
                    );
                    v128_store(qp.add(base + o).cast(), qv);
                    if let Some(bs_sl) = bs.as_deref_mut() {
                        let s4 = i32x4_extadd_pairwise_i16x8(i16x8_extadd_pairwise_i8x16(qv));
                        let sum = i32x4_extract_lane::<0>(s4)
                            + i32x4_extract_lane::<1>(s4)
                            + i32x4_extract_lane::<2>(s4)
                            + i32x4_extract_lane::<3>(s4);
                        *bs_sl.get_unchecked_mut(b * subs + sub) = sum as i16;
                    }
                }
            }
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn swiglu_quant_scalar<const BLK: usize>(
    in_gu: (&[f32], &[f32]),
    out_sq: (&mut [f32], &mut [i8]),
    mut bs: Option<&mut [i16]>,
    nb: usize,
) {
    let (subs, mut buf) = (BLK / 16, [0.0f32; BLK]);
    for b in 0..nb {
        let (base, mut max_abs) = (b * BLK, 0.0f32);
        for i in 0..BLK {
            let g = in_gu.0[base + i];
            let v = (g / (1.0 + (-g).exp())) * in_gu.1[base + i];
            buf[i] = v;
            max_abs = max_abs.max(v.abs());
        }
        let (scale, inv) = scale_inv(max_abs);
        out_sq.0[b] = scale;
        for sub in 0..subs {
            let mut sum = 0i16;
            for j in 0..16 {
                let qi = (buf[sub * 16 + j] * inv)
                    .clamp(-127.0, 127.0)
                    .round_ties_even() as i8;
                out_sq.1[base + sub * 16 + j] = qi;
                sum += qi as i16;
            }
            if let Some(bs_sl) = bs.as_deref_mut() {
                bs_sl[b * subs + sub] = sum;
            }
        }
    }
}

/// Fused `SwiGLU` + `Q8_0` in-place quantization (zero intermediate F32 hidden buffer).
pub fn fused_swiglu_q8_0_into(g: &[f32], u: &[f32], sc: &mut [f32], q: &mut [i8]) -> Result<()> {
    let nb = validate_swiglu_q8_0([g.len(), u.len(), sc.len(), q.len()])?;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    imp::swiglu_quant::<Q8_0_BLOCK>((g, u), (sc, q), None, nb);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    swiglu_quant_scalar::<Q8_0_BLOCK>((g, u), (sc, q), None, nb);
    Ok(())
}

/// Fused `SwiGLU` + `Q8_K` + `bsums` in-place quantization (zero intermediate F32 hidden buffer).
pub fn fused_swiglu_q8_k_into(
    g: &[f32],
    u: &[f32],
    sc: &mut [f32],
    q: &mut [i8],
    bs: &mut [i16],
) -> Result<()> {
    let nsb = validate_swiglu_q8_k([g.len(), u.len(), sc.len(), q.len(), bs.len()])?;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    imp::swiglu_quant::<QK_K>((g, u), (sc, q), Some(bs), nsb);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    swiglu_quant_scalar::<QK_K>((g, u), (sc, q), Some(bs), nsb);
    Ok(())
}

#[cfg(test)]
#[path = "wasm_simd_swiglu_q8_tests.rs"]
mod tests;
