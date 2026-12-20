//! Fused `wasm32::simd128` 4-row decode GEMV for `Q4_K × Q8_K` with precomputed `bsums`.
//!
//! Hoists per-super-block `d`/`dmin`/`scales` decoding once per super-block and reuses each
//! widened 64-element `Q8_K` activation chunk across 4 `Q4_K` output rows simultaneously.

use super::dequant::read_f16;
use super::simd::extract_scale_min;
use super::types::QK_K;
use crate::error::{RealizarError, Result};

/// Bytes per `Q4_K` super-block (`256` elements: `d`, `dmin`, `12B` scales, `128B` quants).
pub const Q4K_SB_BYTES: usize = 144;

/// Pure-CPU unconditional shape validator for 4-row `Q4_K × Q8_K` decode GEMV with `bsums`.
///
/// `lens = [w_len, sc_len, q_len, bsums_len, out_len]`. Returns `num_superblocks` per row.
pub fn validate_q4k_matvec4(lens: [usize; 5], in_d: usize, out_d: usize) -> Result<usize> {
    if in_d == 0 || !in_d.is_multiple_of(QK_K) || out_d == 0 {
        return Err(RealizarError::InvalidShape {
            reason: format!("bad dims: in_d={in_d} out_d={out_d}"),
        });
    }
    let nsb = in_d / QK_K;
    let [w, sc, q, bs, out] = lens;
    let need = out_d
        .checked_mul(nsb)
        .and_then(|v| v.checked_mul(Q4K_SB_BYTES));
    if Some(w) != need || sc != nsb || q != in_d || bs != nsb || out != out_d {
        return Err(RealizarError::InvalidShape {
            reason: format!("shape mismatch: w={w} sc={sc} q={q} bs={bs} out={out} (nsb={nsb})"),
        });
    }
    Ok(nsb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::super::wasm_simd::fused_q4k_q8k_dot_wasm_simd128;
    use super::{extract_scale_min, read_f16, Q4K_SB_BYTES, QK_K};
    use core::arch::wasm32::*;

    #[inline]
    fn dot32(u0: v128, u1: v128, a: [(v128, v128); 2]) -> f32 {
        let s0 = i32x4_add(
            i32x4_dot_i16x8(i16x8_extend_low_u8x16(u0), a[0].0),
            i32x4_dot_i16x8(i16x8_extend_high_u8x16(u0), a[0].1),
        );
        let s1 = i32x4_add(
            i32x4_dot_i16x8(i16x8_extend_low_u8x16(u1), a[1].0),
            i32x4_dot_i16x8(i16x8_extend_high_u8x16(u1), a[1].1),
        );
        let s = i32x4_add(s0, s1);
        (i32x4_extract_lane::<0>(s)
            + i32x4_extract_lane::<1>(s)
            + i32x4_extract_lane::<2>(s)
            + i32x4_extract_lane::<3>(s)) as f32
    }

    #[inline]
    unsafe fn load_meta(p: *const u8, q8_sc: f32) -> (f32, f32, [u8; 12]) {
        let mut sc = [0u8; 12];
        sc.copy_from_slice(core::slice::from_raw_parts(p.add(4), 12));
        let d = read_f16(core::slice::from_raw_parts(p, 2)) * q8_sc;
        let dm = read_f16(core::slice::from_raw_parts(p.add(2), 2)) * q8_sc;
        (d, dm, sc)
    }

    #[inline]
    unsafe fn load_w(p: *const i8) -> (v128, v128) {
        let v = v128_load(p.cast());
        (i16x8_extend_low_i8x16(v), i16x8_extend_high_i8x16(v))
    }

    pub(super) fn matvec4(
        w: &[u8],
        act: (&[f32], &[i8], &[[i32; 8]]),
        out: &mut [f32],
        dims: (usize, usize),
    ) {
        let ((nsb, od), mask) = (dims, u8x16_splat(0x0F));
        let (rb, wp, ap, r4) = (nsb * Q4K_SB_BYTES, w.as_ptr(), act.1.as_ptr(), od & !3);
        // SAFETY: `validate_q4k_matvec4` guaranteed all slice bounds match `od`, `nsb`, and `QK_K`.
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
                    let q8_sc = *act.0.get_unchecked(sb);
                    let (q8_p, bs, so) = (
                        ap.add(sb * QK_K),
                        act.2.get_unchecked(sb),
                        sb * Q4K_SB_BYTES,
                    );
                    let meta =
                        core::array::from_fn::<_, 4, _>(|k| load_meta(rps[k].add(so), q8_sc));
                    let (mut sq, mut sm) = ([0.0f32; 4], [0.0f32; 4]);
                    for c in 0..4 {
                        let (j, is, qo) = (c * 64, c * 2, so + 16 + c * 32);
                        let al = [load_w(q8_p.add(j)), load_w(q8_p.add(j + 16))];
                        let ah = [load_w(q8_p.add(j + 32)), load_w(q8_p.add(j + 48))];
                        let (b0, b1) = (bs[is] as f32, bs[is + 1] as f32);
                        for k in 0..4 {
                            let (sc1, m1) = extract_scale_min(&meta[k].2, is);
                            let (sc2, m2) = extract_scale_min(&meta[k].2, is + 1);
                            let q0 = v128_load(rps[k].add(qo).cast());
                            let q1 = v128_load(rps[k].add(qo + 16).cast());
                            sq[k] += sc1 * dot32(v128_and(q0, mask), v128_and(q1, mask), al)
                                + sc2 * dot32(u8x16_shr(q0, 4), u8x16_shr(q1, 4), ah);
                            sm[k] += m1 * b0 + m2 * b1;
                        }
                    }
                    for k in 0..4 {
                        acc[k] += meta[k].0 * sq[k] - meta[k].1 * sm[k];
                    }
                }
                out[r..r + 4].copy_from_slice(&acc);
            }
        }
        for r in r4..od {
            out[r] =
                fused_q4k_q8k_dot_wasm_simd128(&w[r * rb..(r + 1) * rb], act.0, act.1, Some(act.2))
                    .unwrap_or(0.0);
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn matvec4_scalar(
    w: &[u8],
    act: (&[f32], &[i8], &[[i32; 8]]),
    out: &mut [f32],
    dims: (usize, usize),
) {
    let ((nsb, od), rb) = (dims, dims.0 * Q4K_SB_BYTES);
    for (r, slot) in out.iter_mut().take(od).enumerate() {
        let mut total = 0.0f32;
        for sb in 0..nsb {
            let so = r * rb + sb * Q4K_SB_BYTES;
            let d = read_f16(&w[so..so + 2]) * act.0[sb];
            let dm = read_f16(&w[so + 2..so + 4]) * act.0[sb];
            let mut sc_b = [0u8; 12];
            sc_b.copy_from_slice(&w[so + 4..so + 16]);
            let (qs, q8, bs) = (
                &w[so + 16..so + Q4K_SB_BYTES],
                &act.1[sb * QK_K..],
                &act.2[sb],
            );
            for c in 0..4 {
                let (j, qo, is) = (c * 64, c * 32, c * 2);
                let (sc1, m1) = extract_scale_min(&sc_b, is);
                let (sc2, m2) = extract_scale_min(&sc_b, is + 1);
                let (mut s_lo, mut s_hi) = (0i32, 0i32);
                for l in 0..32 {
                    let b = qs[qo + l];
                    s_lo += i32::from(b & 0x0F) * i32::from(q8[j + l]);
                    s_hi += i32::from(b >> 4) * i32::from(q8[j + 32 + l]);
                }
                total += d * (sc1 * s_lo as f32 + sc2 * s_hi as f32)
                    - dm * (m1 * bs[is] as f32 + m2 * bs[is + 1] as f32);
            }
        }
        *slot = total;
    }
}

/// Fused 4-row `Q4_K × Q8_K` decode GEMV with precomputed `bsums` into `out`.
pub fn fused_q4k_q8k_matvec4_with_bsums_into(
    w: &[u8],
    sc: &[f32],
    q: &[i8],
    bsums: &[[i32; 8]],
    in_d: usize,
    out_d: usize,
    out: &mut [f32],
) -> Result<()> {
    let nsb = validate_q4k_matvec4(
        [w.len(), sc.len(), q.len(), bsums.len(), out.len()],
        in_d,
        out_d,
    )?;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    imp::matvec4(w, (sc, q, bsums), out, (nsb, out_d));
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    matvec4_scalar(w, (sc, q, bsums), out, (nsb, out_d));
    Ok(())
}

#[cfg(test)]
#[path = "wasm_simd_q4k_matvec4_tests.rs"]
mod tests;
