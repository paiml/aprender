//! Fused `wasm32::simd128` 4-row decode GEMV for `Q6_K × f32` (hoisted `d`, shared `act` loads).

use super::dequant::read_f16;
use super::types::QK_K;
use crate::error::{RealizarError, Result};

/// Bytes per `Q6_K` super-block (`256` elements: `128B ql`, `64B qh`, `16B sc`, `2B f16 d`).
pub const Q6K_SB_BYTES: usize = 210;

/// Pure-CPU unconditional shape validator for 4-row `Q6_K × f32` decode GEMV.
///
/// `lens = [w_len, act_len, out_len]`. Returns `num_superblocks` per row.
pub fn validate_q6k_matvec4(lens: [usize; 3], in_d: usize, out_d: usize) -> Result<usize> {
    if in_d == 0 || !in_d.is_multiple_of(QK_K) || out_d == 0 {
        return Err(RealizarError::InvalidShape {
            reason: format!("bad dims: in_d={in_d} out_d={out_d}"),
        });
    }
    let nsb = in_d / QK_K;
    let [w, act, out] = lens;
    let need = out_d
        .checked_mul(nsb)
        .and_then(|v| v.checked_mul(Q6K_SB_BYTES));
    if Some(w) != need || act != in_d || out != out_d {
        return Err(RealizarError::InvalidShape {
            reason: format!("shape mismatch: w={w} act={act} out={out} (nsb={nsb})"),
        });
    }
    Ok(nsb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::super::wasm_simd_k::fused_q6k_dot_wasm_simd128;
    use super::{read_f16, Q6K_SB_BYTES, QK_K};
    use core::arch::wasm32::*;

    #[inline]
    fn hsum_f32x4(v: v128) -> f32 {
        f32x4_extract_lane::<0>(v)
            + f32x4_extract_lane::<1>(v)
            + f32x4_extract_lane::<2>(v)
            + f32x4_extract_lane::<3>(v)
    }

    #[inline]
    unsafe fn load4(p: *const f32) -> [v128; 4] {
        [
            v128_load(p.cast()),
            v128_load(p.add(4).cast()),
            v128_load(p.add(8).cast()),
            v128_load(p.add(12).cast()),
        ]
    }

    #[inline]
    fn dot_v(q: v128, a: [v128; 4]) -> v128 {
        let lo = i16x8_extend_low_i8x16(q);
        let hi = i16x8_extend_high_i8x16(q);
        let s0 = f32x4_add(
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo)), a[0]),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo)), a[1]),
        );
        let s1 = f32x4_add(
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi)), a[2]),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi)), a[3]),
        );
        f32x4_add(s0, s1)
    }

    #[inline]
    fn acc_scaled(acc: v128, sc: i8, q: v128, a: [v128; 4]) -> v128 {
        f32x4_add(acc, f32x4_mul(f32x4_splat(f32::from(sc)), dot_v(q, a)))
    }

    pub(super) fn matvec4(w: &[u8], act: &[f32], out: &mut [f32], dims: (usize, usize)) {
        let ((nsb, od), m0f, m03, b32) =
            (dims, u8x16_splat(0x0F), u8x16_splat(0x03), i8x16_splat(32));
        let (rb, wp, ap, r4) = (nsb * Q6K_SB_BYTES, w.as_ptr(), act.as_ptr(), od & !3);
        let q6 = |lo: v128, hi: v128| i8x16_sub(v128_or(lo, u8x16_shl(hi, 4)), b32);
        // SAFETY: `validate_q6k_matvec4` guaranteed all slice bounds match `od`, `nsb`, and `QK_K`.
        unsafe {
            for r in (0..r4).step_by(4) {
                let mut acc = [0.0f32; 4];
                let rps = [
                    wp.add(r * rb),
                    wp.add((r + 1) * rb),
                    wp.add((r + 2) * rb),
                    wp.add((r + 3) * rb),
                ];
                for sb in 0..nsb {
                    let (so, ab) = (sb * Q6K_SB_BYTES, ap.add(sb * QK_K));
                    let ds: [f32; 4] = core::array::from_fn(|k| {
                        read_f16(core::slice::from_raw_parts(rps[k].add(so + 208), 2))
                    });
                    let mut sv = [f32x4_splat(0.0); 4];
                    for idx in 0..2 {
                        let a_half = ab.add(128 * idx);
                        let (qlo, qho, sco) =
                            (so + 64 * idx, so + 128 + 32 * idx, so + 192 + 8 * idx);
                        for is in 0..2 {
                            let off = is * 16;
                            let a0 = load4(a_half.add(off));
                            let a1 = load4(a_half.add(off + 32));
                            let a2 = load4(a_half.add(off + 64));
                            let a3 = load4(a_half.add(off + 96));
                            for k in 0..4 {
                                let rp = rps[k];
                                let ql0 = v128_load(rp.add(qlo + off).cast());
                                let ql1 = v128_load(rp.add(qlo + off + 32).cast());
                                let qh0 = v128_load(rp.add(qho + off).cast());
                                let sp = rp.add(sco);
                                let q1 = q6(v128_and(ql0, m0f), v128_and(qh0, m03));
                                let q2 = q6(v128_and(ql1, m0f), v128_and(u8x16_shr(qh0, 2), m03));
                                let q3 = q6(u8x16_shr(ql0, 4), v128_and(u8x16_shr(qh0, 4), m03));
                                let q4 = q6(u8x16_shr(ql1, 4), u8x16_shr(qh0, 6));
                                let mut v = acc_scaled(sv[k], *sp.add(is) as i8, q1, a0);
                                v = acc_scaled(v, *sp.add(is + 2) as i8, q2, a1);
                                v = acc_scaled(v, *sp.add(is + 4) as i8, q3, a2);
                                sv[k] = acc_scaled(v, *sp.add(is + 6) as i8, q4, a3);
                            }
                        }
                    }
                    for k in 0..4 {
                        acc[k] += ds[k] * hsum_f32x4(sv[k]);
                    }
                }
                out[r..r + 4].copy_from_slice(&acc);
            }
        }
        for r in r4..od {
            out[r] = fused_q6k_dot_wasm_simd128(&w[r * rb..(r + 1) * rb], act).unwrap_or(0.0);
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn matvec4_scalar(w: &[u8], act: &[f32], out: &mut [f32], dims: (usize, usize)) {
    let ((nsb, od), rb) = (dims, dims.0 * Q6K_SB_BYTES);
    for (r, slot) in out.iter_mut().take(od).enumerate() {
        let mut total = 0.0f32;
        for sb in 0..nsb {
            let (so, ab) = (r * rb + sb * Q6K_SB_BYTES, &act[sb * QK_K..]);
            let d = read_f16(&w[so + 208..so + 210]);
            let mut sb_sum = 0.0f32;
            for idx in 0..2 {
                let (ql, qh, sc, a) = (
                    &w[so + 64 * idx..],
                    &w[so + 128 + 32 * idx..],
                    &w[so + 192 + 8 * idx..],
                    &ab[128 * idx..],
                );
                for is in 0..2 {
                    let (off, mut s) = (is * 16, [0.0f32; 4]);
                    for l in 0..16 {
                        let (l0, l1, h0) = (ql[off + l], ql[off + 32 + l], qh[off + l]);
                        s[0] += f32::from(((l0 & 0x0F) | ((h0 & 3) << 4)) as i8 - 32) * a[off + l];
                        s[1] += f32::from(((l1 & 0x0F) | (((h0 >> 2) & 3) << 4)) as i8 - 32)
                            * a[off + 32 + l];
                        s[2] += f32::from(((l0 >> 4) | (((h0 >> 4) & 3) << 4)) as i8 - 32)
                            * a[off + 64 + l];
                        s[3] +=
                            f32::from(((l1 >> 4) | ((h0 >> 6) << 4)) as i8 - 32) * a[off + 96 + l];
                    }
                    for j in 0..4 {
                        sb_sum += f32::from(sc[is + 2 * j] as i8) * s[j];
                    }
                }
            }
            total += d * sb_sum;
        }
        *slot = total;
    }
}

/// Fused 4-row `Q6_K × f32` decode GEMV into `out`.
pub fn fused_q6k_matvec4_into(
    w: &[u8],
    act: &[f32],
    in_d: usize,
    out_d: usize,
    out: &mut [f32],
) -> Result<()> {
    let nsb = validate_q6k_matvec4([w.len(), act.len(), out.len()], in_d, out_d)?;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    imp::matvec4(w, act, out, (nsb, out_d));
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    matvec4_scalar(w, act, out, (nsb, out_d));
    Ok(())
}

#[cfg(test)]
#[path = "wasm_simd_q6k_matvec4_tests.rs"]
mod tests;
