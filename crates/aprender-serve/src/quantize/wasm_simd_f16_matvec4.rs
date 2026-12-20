//! Fused `wasm32::simd128` 4-row decode GEMV for `F16 × f32` (shared `f32x4` activation loads).
use crate::error::{RealizarError, Result};
/// Pure-CPU unconditional shape validator for 4-row `F16 × f32` decode GEMV.
pub fn validate_f16_matvec4(lens: [usize; 3], in_d: usize, out_d: usize) -> Result<()> {
    let [w, act, out] = lens;
    let need = out_d.checked_mul(in_d).and_then(|v| v.checked_mul(2));
    if in_d == 0 || out_d == 0 || Some(w) != need || act != in_d || out != out_d {
        let reason = format!("bad f16 shape: {w}/{act}/{out} ({in_d}x{out_d})");
        return Err(RealizarError::InvalidShape { reason });
    }
    Ok(())
}
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) mod imp {
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    use super::tests::wasm_shim::*;
    use super::Result;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use core::arch::wasm32::*;
    fn hsum(v: v128) -> f32 {
        let a = f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v);
        a + f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v)
    }
    fn f16x4(h: v128) -> v128 {
        let (exp, z) = (
            v128_and(u32x4_shr(h, 10), u32x4_splat(0x1f)),
            u32x4_splat(0),
        );
        let mant = v128_and(h, u32x4_splat(0x03ff));
        let sub = v128_and(u32x4_eq(exp, z), v128_not(u32x4_eq(mant, z)));
        if !v128_any_true(v128_or(sub, u32x4_eq(exp, u32x4_splat(31)))) {
            let s = u32x4_shl(v128_and(h, u32x4_splat(0x8000)), 16);
            let e = u32x4_shl(u32x4_add(exp, u32x4_splat(112)), 23);
            let norm = v128_or(v128_or(s, e), u32x4_shl(mant, 13));
            return v128_bitselect(s, norm, u32x4_eq(v128_and(h, u32x4_splat(0x7fff)), z));
        }
        let f = |v: u32| half::f16::from_bits(v as u16).to_f32();
        let (a, b) = (f(u32x4_extract_lane::<0>(h)), f(u32x4_extract_lane::<1>(h)));
        let (c, d) = (f(u32x4_extract_lane::<2>(h)), f(u32x4_extract_lane::<3>(h)));
        f32x4(a, b, c, d)
    }
    unsafe fn f16_tail(p: *const u8, ap: *const f32, c8: usize, id: usize) -> f32 {
        (c8..id).fold(0.0f32, |s, c| {
            let b = core::slice::from_raw_parts(p.add(c * 2), 2);
            s + half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32() * *ap.add(c)
        })
    }
    unsafe fn dot8_f16(p: *const u8, a0: v128, a1: v128) -> v128 {
        let raw = v128_load(p.cast());
        let w0 = f16x4(u32x4_extend_low_u16x8(raw));
        let w1 = f16x4(u32x4_extend_high_u16x8(raw));
        f32x4_add(f32x4_mul(w0, a0), f32x4_mul(w1, a1))
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        super::validate_f16_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let ((id, od), rb) = (d, d.0 * 2);
        let (wp, ap, r4, c8) = (w.as_ptr(), x.as_ptr(), od & !3, id & !7);
        // SAFETY: `validate_f16_matvec4` guaranteed all slice bounds match `od`, `id`, and `rb`.
        unsafe {
            for r in (0..r4).step_by(4) {
                let rps: [*const u8; 4] = core::array::from_fn(|k| wp.add((r + k) * rb));
                let mut acc = [f32x4_splat(0.0); 4];
                for c in (0..c8).step_by(8) {
                    let (a0, a1) = (v128_load(ap.add(c).cast()), v128_load(ap.add(c + 4).cast()));
                    for k in 0..4 {
                        acc[k] = f32x4_add(acc[k], dot8_f16(rps[k].add(c * 2), a0, a1));
                    }
                }
                for k in 0..4 {
                    out[r + k] = hsum(acc[k]) + f16_tail(rps[k], ap, c8, id);
                }
            }
            for (r, slot) in out.iter_mut().enumerate().skip(r4) {
                let (rp, mut acc) = (wp.add(r * rb), f32x4_splat(0.0));
                for c in (0..c8).step_by(8) {
                    let (a0, a1) = (v128_load(ap.add(c).cast()), v128_load(ap.add(c + 4).cast()));
                    acc = f32x4_add(acc, dot8_f16(rp.add(c * 2), a0, a1));
                }
                *slot = hsum(acc) + f16_tail(rp, ap, c8, id);
            }
        }
        Ok(())
    }
}
/// Fused 4-row `F16 × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn f16_f32_matvec4_into(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
    imp::run(w, x, d, out)
}
#[cfg(test)]
#[path = "wasm_simd_f16_matvec4_tests.rs"]
mod tests;
