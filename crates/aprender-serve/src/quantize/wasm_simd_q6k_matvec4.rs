//! Fused `wasm32::simd128` 4-row decode GEMV for `Q6_K × f32` (hoisted `d`, shared `act` loads).

use super::types::QK_K;
use crate::error::{RealizarError, Result};

/// Bytes per `Q6_K` super-block (`256` elements: `128B ql`, `64B qh`, `16B sc`, `2B f16 d`).
pub const Q6K_SB_BYTES: usize = 210;

/// Pure-CPU unconditional shape validator for 4-row `Q6_K × f32` decode GEMV.
/// `lens = [w_len, act_len, out_len]`. Returns `num_superblocks` per row.
pub fn validate_q6k_matvec4(lens: [usize; 3], in_d: usize, out_d: usize) -> Result<usize> {
    let err = |reason| Err(RealizarError::InvalidShape { reason });
    if in_d == 0 || !in_d.is_multiple_of(QK_K) || out_d == 0 {
        return err(format!("bad dims: in_d={in_d} out_d={out_d}"));
    }
    let (nsb, [w, act, out]) = (in_d / QK_K, lens);
    let need = out_d
        .checked_mul(nsb)
        .and_then(|v| v.checked_mul(Q6K_SB_BYTES));
    if Some(w) != need || act != in_d || out != out_d {
        return err(format!(
            "shape mismatch: w={w} act={act} out={out} (nsb={nsb})"
        ));
    }
    Ok(nsb)
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) mod imp {
    use super::super::dequant::read_f16;
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    use super::super::fused_q5k_q6k::fused_q6k_dot as tail_dot;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use super::super::wasm_simd_k::fused_q6k_dot_wasm_simd128 as tail_dot;
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    use super::tests::wasm_shim::*;
    use super::{Result, Q6K_SB_BYTES, QK_K};
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use core::arch::wasm32::*;

    #[inline]
    fn hsum(v: v128) -> f32 {
        f32x4_extract_lane::<0>(v)
            + f32x4_extract_lane::<1>(v)
            + f32x4_extract_lane::<2>(v)
            + f32x4_extract_lane::<3>(v)
    }

    #[inline]
    unsafe fn load4(p: *const f32) -> [v128; 4] {
        core::array::from_fn(|i| v128_load(p.add(i * 4).cast()))
    }

    #[inline]
    fn acc_scaled(acc: v128, sc: i8, q: v128, a: [v128; 4]) -> v128 {
        let (lo, hi) = (i16x8_extend_low_i8x16(q), i16x8_extend_high_i8x16(q));
        let d0 = f32x4_add(
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo)), a[0]),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo)), a[1]),
        );
        let d1 = f32x4_add(
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi)), a[2]),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi)), a[3]),
        );
        f32x4_add(
            acc,
            f32x4_mul(f32x4_splat(f32::from(sc)), f32x4_add(d0, d1)),
        )
    }

    #[inline]
    unsafe fn sb_step(rps: [*const u8; 4], so: usize, ab: *const f32, acc: &mut [f32; 4]) {
        let (m0f, m03, b32) = (u8x16_splat(0x0F), u8x16_splat(0x03), i8x16_splat(32));
        let q6 = |lo: v128, hi: v128| i8x16_sub(v128_or(lo, u8x16_shl(hi, 4)), b32);
        let ds: [f32; 4] = core::array::from_fn(|k| {
            read_f16(core::slice::from_raw_parts(rps[k].add(so + 208), 2))
        });
        let mut sv = [f32x4_splat(0.0); 4];
        for idx in 0..2 {
            let (ah, qlo, qho, sco) = (
                ab.add(128 * idx),
                so + 64 * idx,
                so + 128 + 32 * idx,
                so + 192 + 8 * idx,
            );
            for is in 0..2 {
                let off = is * 16;
                let (a0, a1, a2, a3) = (
                    load4(ah.add(off)),
                    load4(ah.add(off + 32)),
                    load4(ah.add(off + 64)),
                    load4(ah.add(off + 96)),
                );
                for k in 0..4 {
                    let (rp, sp) = (rps[k], rps[k].add(sco));
                    let (ql0, ql1, qh0) = (
                        v128_load(rp.add(qlo + off).cast()),
                        v128_load(rp.add(qlo + off + 32).cast()),
                        v128_load(rp.add(qho + off).cast()),
                    );
                    let mut v = acc_scaled(
                        sv[k],
                        *sp.add(is) as i8,
                        q6(v128_and(ql0, m0f), v128_and(qh0, m03)),
                        a0,
                    );
                    v = acc_scaled(
                        v,
                        *sp.add(is + 2) as i8,
                        q6(v128_and(ql1, m0f), v128_and(u8x16_shr(qh0, 2), m03)),
                        a1,
                    );
                    v = acc_scaled(
                        v,
                        *sp.add(is + 4) as i8,
                        q6(u8x16_shr(ql0, 4), v128_and(u8x16_shr(qh0, 4), m03)),
                        a2,
                    );
                    sv[k] = acc_scaled(
                        v,
                        *sp.add(is + 6) as i8,
                        q6(u8x16_shr(ql1, 4), u8x16_shr(qh0, 6)),
                        a3,
                    );
                }
            }
        }
        for k in 0..4 {
            acc[k] += ds[k] * hsum(sv[k]);
        }
    }

    pub(super) fn matvec4(
        w: &[u8],
        act: &[f32],
        out: &mut [f32],
        dims: (usize, usize),
    ) -> Result<()> {
        let ((nsb, od), rb) = (dims, dims.0 * Q6K_SB_BYTES);
        let (wp, ap, r4) = (w.as_ptr(), act.as_ptr(), od & !3);
        // SAFETY: `validate_q6k_matvec4` guaranteed all slice bounds match `od`, `nsb`, and `QK_K`.
        unsafe {
            for r in (0..r4).step_by(4) {
                let (mut acc, rps) = ([0.0f32; 4], core::array::from_fn(|k| wp.add((r + k) * rb)));
                for sb in 0..nsb {
                    sb_step(rps, sb * Q6K_SB_BYTES, ap.add(sb * QK_K), &mut acc);
                }
                out[r..r + 4].copy_from_slice(&acc);
            }
        }
        for r in r4..od {
            out[r] = tail_dot(&w[r * rb..(r + 1) * rb], act)?;
        }
        Ok(())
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
    return imp::matvec4(w, act, out, (nsb, out_d));
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let rb = nsb * Q6K_SB_BYTES;
        for (r, slot) in out.iter_mut().take(out_d).enumerate() {
            *slot = super::fused_q5k_q6k::fused_q6k_dot(&w[r * rb..(r + 1) * rb], act)?;
        }
        Ok(())
    }
}

/// Fused 4-row SIMD128 `Q6_K × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub(crate) fn q6k_f32_matvec4_simd_into(
    w: &[u8],
    act: &[f32],
    d: (usize, usize),
    out: &mut [f32],
) -> Result<()> {
    let nsb = validate_q6k_matvec4([w.len(), act.len(), out.len()], d.0, d.1)?;
    imp::matvec4(w, act, out, (nsb, d.1))
}

#[cfg(test)]
#[path = "wasm_simd_q6k_matvec4_tests.rs"]
mod tests;
