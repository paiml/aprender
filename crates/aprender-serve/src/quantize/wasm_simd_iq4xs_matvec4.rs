//! Fused `wasm32::simd128` 4-row decode GEMV for `IQ4_XS × f32` (shared `f32x4` loads + `i8x16_swizzle` LUT).
use super::iq4_xs::IQ4_XS_BLOCK_ELEMS;
use crate::error::{RealizarError, Result};
/// Pure-CPU unconditional shape validator for 4-row `IQ4_XS × f32` decode GEMV.
pub fn validate_iq4xs_matvec4(lens: [usize; 3], in_d: usize, out_d: usize) -> Result<usize> {
    let ([w, act, out], nsb) = (lens, in_d / IQ4_XS_BLOCK_ELEMS);
    let need = out_d.checked_mul(nsb).and_then(|v| v.checked_mul(136));
    let bad = in_d == 0 || !in_d.is_multiple_of(IQ4_XS_BLOCK_ELEMS) || out_d == 0;
    if bad || Some(w) != need || act != in_d || out != out_d {
        let reason = format!("bad iq4_xs shape: {w}/{act}/{out} ({in_d}x{out_d})");
        return Err(RealizarError::InvalidShape { reason });
    }
    Ok(nsb)
}
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) mod imp {
    use super::super::iq4_xs::IQ4_XS_BLOCK_BYTES;
    use super::super::iq_grids::KVALUES_IQ4NL;
    use super::super::simd::read_f16;
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    use super::tests::wasm_shim::*;
    use super::{Result, IQ4_XS_BLOCK_ELEMS};
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use core::arch::wasm32::*;
    fn hsum(v: v128) -> f32 {
        let a = f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v);
        a + f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v)
    }
    fn dot16(q: v128, a: [v128; 4]) -> v128 {
        let d8 = |x, u, v| {
            let l = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(x)), u);
            f32x4_add(
                l,
                f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(x)), v),
            )
        };
        let lo = d8(i16x8_extend_low_i8x16(q), a[0], a[1]);
        f32x4_add(lo, d8(i16x8_extend_high_i8x16(q), a[2], a[3]))
    }
    /// SAFETY: `p` must point to at least 16 readable `f32` elements.
    unsafe fn ld4(p: *const f32) -> [v128; 4] {
        core::array::from_fn(|i| v128_load(p.add(i * 4).cast()))
    }
    /// SAFETY: `p` must point to an `IQ4_XS` header (at least 8 readable bytes).
    unsafe fn sb_scales(p: *const u8) -> [f32; 8] {
        let d = read_f16(core::slice::from_raw_parts(p, 2));
        let sh = u16::from_le_bytes([*p.add(2), *p.add(3)]);
        let sl = core::slice::from_raw_parts(p.add(4), 4);
        core::array::from_fn(|ib| {
            let lo = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16;
            let ls = lo | (((sh >> (2 * ib)) & 3) << 4);
            d * (f32::from(ls) - 32.0)
        })
    }
    /// SAFETY: `qp` must point to at least 16 readable quantized bytes.
    unsafe fn sub_dot(qp: *const u8, a0: [v128; 4], a1: [v128; 4], m: v128, lut: v128) -> f32 {
        let qb = v128_load(qp.cast());
        let (q0, q1) = (
            i8x16_swizzle(lut, v128_and(qb, m)),
            i8x16_swizzle(lut, u8x16_shr(qb, 4)),
        );
        hsum(f32x4_add(dot16(q0, a0), dot16(q1, a1)))
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        let nsb = super::validate_iq4xs_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let (rb, m, wp, ap, r4) = (
            nsb * IQ4_XS_BLOCK_BYTES,
            u8x16_splat(0x0F),
            w.as_ptr(),
            x.as_ptr(),
            d.1 & !3,
        );
        // SAFETY: `validate_iq4xs_matvec4` guaranteed bounds; `KVALUES_IQ4NL` is 16 bytes.
        unsafe {
            let lut = v128_load(KVALUES_IQ4NL.as_ptr().cast());
            for r in (0..r4).step_by(4) {
                let rps: [*const u8; 4] = core::array::from_fn(|k| wp.add((r + k) * rb));
                let mut acc = [0.0f32; 4];
                for sb in 0..nsb {
                    let (so, ab) = (sb * IQ4_XS_BLOCK_BYTES, ap.add(sb * IQ4_XS_BLOCK_ELEMS));
                    let dls: [[f32; 8]; 4] = core::array::from_fn(|k| sb_scales(rps[k].add(so)));
                    for ib in 0..8 {
                        let (a0, a1) = (ld4(ab.add(ib * 32)), ld4(ab.add(ib * 32 + 16)));
                        for k in 0..4 {
                            acc[k] +=
                                dls[k][ib] * sub_dot(rps[k].add(so + 8 + ib * 16), a0, a1, m, lut);
                        }
                    }
                }
                out[r..r + 4].copy_from_slice(&acc);
            }
            for (r, slot) in out.iter_mut().enumerate().skip(r4) {
                let (mut acc, rp) = (0.0f32, wp.add(r * rb));
                for sb in 0..nsb {
                    let (so, ab) = (sb * IQ4_XS_BLOCK_BYTES, ap.add(sb * IQ4_XS_BLOCK_ELEMS));
                    let dls = sb_scales(rp.add(so));
                    for (ib, &dl) in dls.iter().enumerate() {
                        let (a0, a1) = (ld4(ab.add(ib * 32)), ld4(ab.add(ib * 32 + 16)));
                        acc += dl * sub_dot(rp.add(so + 8 + ib * 16), a0, a1, m, lut);
                    }
                }
                *slot = acc;
            }
        }
        Ok(())
    }
}
/// Fused 4-row `IQ4_XS × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn iq4xs_f32_matvec4_into(w: &[u8], x: &[f32], d: (usize, usize), o: &mut [f32]) -> Result<()> {
    imp::run(w, x, d, o)
}
#[cfg(test)]
#[path = "wasm_simd_iq4xs_matvec4_tests.rs"]
mod tests;
