//! Fused `wasm32::simd128` 4-row decode GEMV for `F32 × f32` (shared `f32x4` activation loads).
use crate::error::{RealizarError, Result};
/// Pure-CPU unconditional shape validator for 4-row `F32 × f32` decode GEMV.
pub fn validate_f32_matvec4(lens: [usize; 3], in_d: usize, out_d: usize) -> Result<()> {
    let err = |reason| Err(RealizarError::InvalidShape { reason });
    if in_d == 0 || out_d == 0 {
        return err(format!("bad dims: {in_d}x{out_d}"));
    }
    let [w, act, out] = lens;
    let need = out_d.checked_mul(in_d).and_then(|v| v.checked_mul(4));
    if Some(w) != need || act != in_d || out != out_d {
        return err(format!("bad shape: {w}/{act}/{out}"));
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
    unsafe fn f32_tail(p: *const u8, ap: *const f32, c8: usize, id: usize) -> f32 {
        let mut s = 0.0f32;
        for c in c8..id {
            let b = core::slice::from_raw_parts(p.add(c * 4), 4);
            s += f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * *ap.add(c);
        }
        s
    }
    unsafe fn dot8_le(p: *const u8, a0: v128, a1: v128) -> v128 {
        let w0 = v128_load(p.cast());
        let w1 = v128_load(p.add(16).cast());
        f32x4_add(f32x4_mul(w0, a0), f32x4_mul(w1, a1))
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        super::validate_f32_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let ((id, od), rb) = (d, d.0 * 4);
        let (wp, ap, r4, c8) = (w.as_ptr(), x.as_ptr(), od & !3, id & !7);
        // SAFETY: `validate_f32_matvec4` guaranteed all slice bounds match `od`, `id`, and `rb`.
        unsafe {
            for r in (0..r4).step_by(4) {
                let rps: [*const u8; 4] = core::array::from_fn(|k| wp.add((r + k) * rb));
                let mut acc = [f32x4_splat(0.0); 4];
                for c in (0..c8).step_by(8) {
                    let (a0, a1) = (v128_load(ap.add(c).cast()), v128_load(ap.add(c + 4).cast()));
                    for k in 0..4 {
                        acc[k] = f32x4_add(acc[k], dot8_le(rps[k].add(c * 4), a0, a1));
                    }
                }
                for k in 0..4 {
                    out[r + k] = hsum(acc[k]) + f32_tail(rps[k], ap, c8, id);
                }
            }
            for (r, slot) in out.iter_mut().enumerate().skip(r4) {
                let (rp, mut acc) = (wp.add(r * rb), f32x4_splat(0.0));
                for c in (0..c8).step_by(8) {
                    let (a0, a1) = (v128_load(ap.add(c).cast()), v128_load(ap.add(c + 4).cast()));
                    acc = f32x4_add(acc, dot8_le(rp.add(c * 4), a0, a1));
                }
                *slot = hsum(acc) + f32_tail(rp, ap, c8, id);
            }
        }
        Ok(())
    }
}
/// Fused 4-row `F32 × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn f32_matvec4_into(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
    imp::run(w, x, d, out)
}
#[cfg(test)]
#[path = "wasm_simd_f32_matvec4_tests.rs"]
mod tests;
