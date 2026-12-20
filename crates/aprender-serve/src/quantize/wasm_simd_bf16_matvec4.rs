//! Fused `wasm32::simd128` 4-row decode GEMV for `BF16 × f32` (shared `f32x4` activation loads).
use crate::error::{RealizarError, Result};
/// Pure-CPU unconditional shape validator for 4-row `BF16 × f32` decode GEMV.
pub fn validate_bf16_matvec4(lens: [usize; 3], in_d: usize, out_d: usize) -> Result<()> {
    let err = |reason| Err(RealizarError::InvalidShape { reason });
    if in_d == 0 || out_d == 0 {
        return err(format!("bad dims: {in_d}x{out_d}"));
    }
    let [w, act, out] = lens;
    let need = out_d.checked_mul(in_d).and_then(|v| v.checked_mul(2));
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
    fn dot8(b: v128, a0: v128, a1: v128) -> v128 {
        let f0 = i32x4_shl(u32x4_extend_low_u16x8(b), 16);
        let f1 = i32x4_shl(u32x4_extend_high_u16x8(b), 16);
        f32x4_add(f32x4_mul(f0, a0), f32x4_mul(f1, a1))
    }
    unsafe fn bf16_tail(p: *const u8, ap: *const f32, c8: usize, id: usize) -> f32 {
        let mut s = 0.0f32;
        for c in c8..id {
            let bits = u16::from_le_bytes([*p.add(c * 2), *p.add(c * 2 + 1)]);
            s += f32::from_bits(u32::from(bits) << 16) * *ap.add(c);
        }
        s
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        super::validate_bf16_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let ((id, od), rb) = (d, d.0 * 2);
        let (wp, ap, r4, c8) = (w.as_ptr(), x.as_ptr(), od & !3, id & !7);
        // SAFETY: `validate_bf16_matvec4` guaranteed all slice bounds match `od`, `id`, and `rb`.
        unsafe {
            for r in (0..r4).step_by(4) {
                let rps: [*const u8; 4] = core::array::from_fn(|k| wp.add((r + k) * rb));
                let mut acc = [f32x4_splat(0.0); 4];
                for c in (0..c8).step_by(8) {
                    let (a0, a1) = (v128_load(ap.add(c).cast()), v128_load(ap.add(c + 4).cast()));
                    for k in 0..4 {
                        let b = v128_load(rps[k].add(c * 2).cast());
                        acc[k] = f32x4_add(acc[k], dot8(b, a0, a1));
                    }
                }
                for k in 0..4 {
                    out[r + k] = hsum(acc[k]) + bf16_tail(rps[k], ap, c8, id);
                }
            }
            for (r, slot) in out.iter_mut().enumerate().skip(r4) {
                let (rp, mut acc) = (wp.add(r * rb), f32x4_splat(0.0));
                for c in (0..c8).step_by(8) {
                    let (a0, a1) = (v128_load(ap.add(c).cast()), v128_load(ap.add(c + 4).cast()));
                    acc = f32x4_add(acc, dot8(v128_load(rp.add(c * 2).cast()), a0, a1));
                }
                *slot = hsum(acc) + bf16_tail(rp, ap, c8, id);
            }
        }
        Ok(())
    }
}
/// Fused 4-row `BF16 × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn bf16_f32_matvec4_into(
    w: &[u8],
    x: &[f32],
    d: (usize, usize),
    out: &mut [f32],
) -> Result<()> {
    imp::run(w, x, d, out)
}
#[cfg(test)]
#[path = "wasm_simd_bf16_matvec4_tests.rs"]
mod tests;
