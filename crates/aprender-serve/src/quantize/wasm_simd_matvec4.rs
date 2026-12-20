//! Fused `wasm32::simd128` 4-row decode GEMV for `Q8_0 × Q8_0` and `Q4_0 × Q8_0`.
//!
//! Loads and widens each 32-element `Q8_0` activation block once into 4 `i16x8` registers
//! and reuses it across 4 output rows simultaneously (4x lower activation traffic + ILP).

use super::dequant::read_f16;
use crate::error::{RealizarError, Result};

/// Elements per `Q8_0` / `Q4_0` block.
pub const Q8_0_ELEMS: usize = 32;
/// Bytes per `Q8_0` block (2-byte f16 scale + 32 `i8` quants).
pub const Q8_0_BYTES: usize = 34;
/// Bytes per `Q4_0` block (2-byte f16 scale + 16 packed 4-bit nibbles).
pub const Q4_0_BYTES: usize = 18;

/// Pure-CPU unconditional shape validator for 4-row `Q8_0`/`Q4_0` decode GEMV.
///
/// `lens = [w_data_len, a_scales_len, a_quants_len, out_len]`. Returns `blocks_per_row`.
pub fn validate_matvec4(lens: [usize; 4], in_d: usize, out_d: usize, blk: usize) -> Result<usize> {
    if blk == 0 || in_d == 0 || !in_d.is_multiple_of(Q8_0_ELEMS) || out_d == 0 {
        return Err(RealizarError::InvalidShape {
            reason: format!("bad dims: in={in_d} out={out_d} blk={blk}"),
        });
    }
    let nb = in_d / Q8_0_ELEMS;
    let [w, sc, q, out] = lens;
    let need = out_d.checked_mul(nb).and_then(|v| v.checked_mul(blk));
    if Some(w) != need || sc != nb || q != in_d || out != out_d {
        return Err(RealizarError::InvalidShape {
            reason: format!("shape mismatch: w={w} sc={sc} q={q} out={out} (nb={nb}, od={out_d})"),
        });
    }
    Ok(nb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::{read_f16, Q4_0_BYTES, Q8_0_BYTES, Q8_0_ELEMS};
    use core::arch::wasm32::*;

    #[inline]
    unsafe fn dot_blk<const Q4: bool>(wp: *const u8, a: [v128; 4], sc: f32) -> f32 {
        let w_sc = read_f16(core::slice::from_raw_parts(wp, 2));
        let (w0, w1) = if Q4 {
            let (p, m, e) = (
                v128_load(wp.add(2).cast()),
                u8x16_splat(0x0F),
                i8x16_splat(8),
            );
            (i8x16_sub(v128_and(p, m), e), i8x16_sub(u8x16_shr(p, 4), e))
        } else {
            (v128_load(wp.add(2).cast()), v128_load(wp.add(18).cast()))
        };
        let d0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), a[0]);
        let d1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), a[1]);
        let d2 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), a[2]);
        let d3 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), a[3]);
        let s = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
        let sum = i32x4_extract_lane::<0>(s)
            + i32x4_extract_lane::<1>(s)
            + i32x4_extract_lane::<2>(s)
            + i32x4_extract_lane::<3>(s);
        (w_sc * sc) * sum as f32
    }

    pub(super) fn matvec4<const Q4: bool>(
        w: &[u8],
        act: (&[f32], &[i8]),
        out: &mut [f32],
        dims: (usize, usize),
    ) {
        let (nb, od) = dims;
        let blk = if Q4 { Q4_0_BYTES } else { Q8_0_BYTES };
        let (rb, wp, ap, r4) = (nb * blk, w.as_ptr(), act.1.as_ptr(), od & !3);
        // SAFETY: `validate_matvec4` guaranteed `w.len() == od * nb * blk`, `act.0.len() == nb`,
        // `act.1.len() == nb * 32`, `out.len() == od`.
        unsafe {
            let load_a = |b: usize| {
                let (a0, a1) = (
                    v128_load(ap.add(b * Q8_0_ELEMS).cast()),
                    v128_load(ap.add(b * Q8_0_ELEMS + 16).cast()),
                );
                [
                    i16x8_extend_low_i8x16(a0),
                    i16x8_extend_high_i8x16(a0),
                    i16x8_extend_low_i8x16(a1),
                    i16x8_extend_high_i8x16(a1),
                ]
            };
            for r in (0..r4).step_by(4) {
                let mut acc = [0.0f32; 4];
                let rps = [
                    wp.add(r * rb),
                    wp.add((r + 1) * rb),
                    wp.add((r + 2) * rb),
                    wp.add((r + 3) * rb),
                ];
                for b in 0..nb {
                    let (a, a_sc, bo) = (load_a(b), *act.0.get_unchecked(b), b * blk);
                    for k in 0..4 {
                        acc[k] += dot_blk::<Q4>(rps[k].add(bo), a, a_sc);
                    }
                }
                for (k, &v) in acc.iter().enumerate() {
                    *out.get_unchecked_mut(r + k) = v;
                }
            }
            for r in r4..od {
                let (mut acc, rp) = (0.0f32, wp.add(r * rb));
                for b in 0..nb {
                    acc += dot_blk::<Q4>(rp.add(b * blk), load_a(b), *act.0.get_unchecked(b));
                }
                *out.get_unchecked_mut(r) = acc;
            }
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn matvec4_scalar<const Q4: bool>(
    w: &[u8],
    act: (&[f32], &[i8]),
    out: &mut [f32],
    dims: (usize, usize),
) {
    let (nb, od) = dims;
    let blk = if Q4 { Q4_0_BYTES } else { Q8_0_BYTES };
    let rb = nb * blk;
    for (r, slot) in out.iter_mut().take(od).enumerate() {
        let mut acc = 0.0f32;
        for b in 0..nb {
            let (wo, ao) = (r * rb + b * blk, b * Q8_0_ELEMS);
            let scale = read_f16(&w[wo..wo + 2]) * act.0[b];
            let mut sum = 0i32;
            if Q4 {
                for j in 0..16 {
                    let byte = w[wo + 2 + j];
                    sum += ((byte & 0x0F) as i32 - 8) * i32::from(act.1[ao + j]);
                    sum += ((byte >> 4) as i32 - 8) * i32::from(act.1[ao + 16 + j]);
                }
            } else {
                for j in 0..Q8_0_ELEMS {
                    #[allow(clippy::cast_possible_wrap)]
                    let wq = w[wo + 2 + j] as i8;
                    sum += i32::from(wq) * i32::from(act.1[ao + j]);
                }
            }
            acc += scale * sum as f32;
        }
        *slot = acc;
    }
}

fn dispatch<const Q4: bool>(
    w: &[u8],
    sc: &[f32],
    q: &[i8],
    in_d: usize,
    out_d: usize,
    out: &mut [f32],
) -> Result<()> {
    let blk = if Q4 { Q4_0_BYTES } else { Q8_0_BYTES };
    let nb = validate_matvec4([w.len(), sc.len(), q.len(), out.len()], in_d, out_d, blk)?;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    imp::matvec4::<Q4>(w, (sc, q), out, (nb, out_d));
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    matvec4_scalar::<Q4>(w, (sc, q), out, (nb, out_d));
    Ok(())
}

/// Fused 4-row `Q8_0 × Q8_0` decode GEMV into `out`.
pub fn fused_q8_0_q8_0_matvec4_into(
    w: &[u8],
    sc: &[f32],
    q: &[i8],
    in_d: usize,
    out_d: usize,
    out: &mut [f32],
) -> Result<()> {
    dispatch::<false>(w, sc, q, in_d, out_d, out)
}

/// Fused 4-row `Q4_0 × Q8_0` decode GEMV into `out`.
pub fn fused_q4_0_q8_0_matvec4_into(
    w: &[u8],
    sc: &[f32],
    q: &[i8],
    in_d: usize,
    out_d: usize,
    out: &mut [f32],
) -> Result<()> {
    dispatch::<true>(w, sc, q, in_d, out_d, out)
}

#[cfg(test)]
#[path = "wasm_simd_matvec4_tests.rs"]
mod tests;
