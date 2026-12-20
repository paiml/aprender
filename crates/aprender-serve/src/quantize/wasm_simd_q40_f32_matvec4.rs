//! Fused `wasm32::simd128` 4-row decode GEMV for `Q4_0 × f32` (shared `f32x4` activation loads).
use super::types::BLOCK_SIZE;
use crate::error::{RealizarError, Result};
/// Bytes per `Q4_0` block (`32` elems: `2B f16 d` + `16B` packed 4-bit `qs`).
pub const Q40_BLK_BYTES: usize = 18;
/// Pure-CPU unconditional shape validator for 4-row `Q4_0 × f32` decode GEMV.
pub fn validate_q40_f32_matvec4(lens: [usize; 3], in_d: usize, out_d: usize) -> Result<usize> {
    let err = |reason| Err(RealizarError::InvalidShape { reason });
    if in_d == 0 || !in_d.is_multiple_of(BLOCK_SIZE) || out_d == 0 {
        return err(format!("bad dims: {in_d}x{out_d}"));
    }
    let (nb, [w, act, out]) = (in_d / BLOCK_SIZE, lens);
    let need = out_d.checked_mul(nb).and_then(|v| v.checked_mul(18));
    if Some(w) != need || act != in_d || out != out_d {
        return err(format!("bad shape: {w}/{act}/{out}"));
    }
    Ok(nb)
}
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) mod imp {
    use super::super::dequant::read_f16;
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    use super::tests::wasm_shim::*;
    use super::{Result, BLOCK_SIZE, Q40_BLK_BYTES};
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use core::arch::wasm32::*;
    fn hsum(v: v128) -> f32 {
        let a = f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v);
        a + f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v)
    }
    fn dot16(q: v128, a: [v128; 4]) -> v128 {
        let d8 = |x, u, v| {
            let l = f32x4_convert_i32x4(i32x4_extend_low_i16x8(x));
            let h = f32x4_convert_i32x4(i32x4_extend_high_i16x8(x));
            f32x4_add(f32x4_mul(l, u), f32x4_mul(h, v))
        };
        let lo = d8(i16x8_extend_low_i8x16(q), a[0], a[1]);
        f32x4_add(lo, d8(i16x8_extend_high_i8x16(q), a[2], a[3]))
    }
    unsafe fn ld4(p: *const f32) -> [v128; 4] {
        core::array::from_fn(|i| v128_load(p.add(i * 4).cast()))
    }
    unsafe fn blk_dot(p: *const u8, a0: [v128; 4], a1: [v128; 4], m: v128, b8: v128) -> f32 {
        let d = read_f16(core::slice::from_raw_parts(p, 2));
        let qb = v128_load(p.add(2).cast());
        let q0 = i8x16_sub(v128_and(qb, m), b8);
        let q1 = i8x16_sub(u8x16_shr(qb, 4), b8);
        d * hsum(f32x4_add(dot16(q0, a0), dot16(q1, a1)))
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        let nb = super::validate_q40_f32_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let ((od, rb), (m, b8)) = (
            (d.1, nb * Q40_BLK_BYTES),
            (u8x16_splat(0x0F), i8x16_splat(8)),
        );
        let (wp, ap, r4) = (w.as_ptr(), x.as_ptr(), od & !3);
        // SAFETY: `validate_q40_f32_matvec4` guaranteed all slice bounds match `od`, `nb`, and `BLOCK_SIZE`.
        unsafe {
            for r in (0..r4).step_by(4) {
                let rps: [*const u8; 4] = core::array::from_fn(|k| wp.add((r + k) * rb));
                let mut acc = [0.0f32; 4];
                for b in 0..nb {
                    let (bo, ab) = (b * Q40_BLK_BYTES, ap.add(b * BLOCK_SIZE));
                    let (a0, a1) = (ld4(ab), ld4(ab.add(16)));
                    for k in 0..4 {
                        acc[k] += blk_dot(rps[k].add(bo), a0, a1, m, b8);
                    }
                }
                out[r..r + 4].copy_from_slice(&acc);
            }
            for (r, slot) in out.iter_mut().enumerate().skip(r4) {
                let (mut acc, rp) = (0.0f32, wp.add(r * rb));
                for b in 0..nb {
                    let ab = ap.add(b * BLOCK_SIZE);
                    acc += blk_dot(rp.add(b * Q40_BLK_BYTES), ld4(ab), ld4(ab.add(16)), m, b8);
                }
                *slot = acc;
            }
        }
        Ok(())
    }
}
/// Fused 4-row `Q4_0 × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn q40_f32_matvec4_into(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
    imp::run(w, x, d, out)
}
#[cfg(test)]
#[path = "wasm_simd_q40_f32_matvec4_tests.rs"]
mod tests;
