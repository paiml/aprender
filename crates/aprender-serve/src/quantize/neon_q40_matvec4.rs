//! Native ARM64 NEON 4-row decode GEMV for `Q4_0 × f32` (`vld1q_u8` + `vfmaq_f32`).
#[cfg(any(test, target_arch = "aarch64"))]
use crate::error::Result;
#[cfg(any(test, target_arch = "aarch64"))]
pub(super) mod imp {
    use super::super::simd::read_f16;
    use super::super::types::BLOCK_SIZE;
    use super::super::wasm_simd_q40_f32_matvec4::{validate_q40_f32_matvec4, Q40_BLK_BYTES};
    #[cfg(not(target_arch = "aarch64"))]
    use super::tests::neon_shim::*;
    use super::Result;
    #[cfg(target_arch = "aarch64")]
    use core::arch::aarch64::*;
    unsafe fn dot16(q: int8x16_t, a: [float32x4_t; 4]) -> float32x4_t {
        let d8 = |x: int16x8_t, u: float32x4_t, v: float32x4_t| {
            let l = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(x))), u);
            vfmaq_f32(l, vcvtq_f32_s32(vmovl_high_s16(x)), v)
        };
        let lo = d8(vmovl_s8(vget_low_s8(q)), a[0], a[1]);
        vaddq_f32(lo, d8(vmovl_high_s8(q), a[2], a[3]))
    }
    unsafe fn ld4(p: *const f32) -> [float32x4_t; 4] {
        core::array::from_fn(|i| vld1q_f32(p.add(i * 4)))
    }
    unsafe fn blk_dot(p: *const u8, a0: [float32x4_t; 4], a1: [float32x4_t; 4]) -> f32 {
        let d = read_f16(core::slice::from_raw_parts(p, 2));
        let (m, b8, qb) = (vdupq_n_u8(0x0F), vdupq_n_s8(8), vld1q_u8(p.add(2)));
        let q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qb, m)), b8);
        let q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(qb)), b8);
        d * vaddvq_f32(vaddq_f32(dot16(q0, a0), dot16(q1, a1)))
    }
    unsafe fn dot_row4(rps: [*const u8; 4], ap: *const f32, nb: usize, dst: &mut [f32]) {
        let mut acc = [0.0f32; 4];
        for b in 0..nb {
            let (bo, ab) = (b * Q40_BLK_BYTES, ap.add(b * BLOCK_SIZE));
            let (a0, a1) = (ld4(ab), ld4(ab.add(16)));
            for k in 0..4 {
                acc[k] += blk_dot(rps[k].add(bo), a0, a1);
            }
        }
        dst.copy_from_slice(&acc);
    }
    unsafe fn dot_row1(rp: *const u8, ap: *const f32, nb: usize) -> f32 {
        let mut acc = 0.0f32;
        for b in 0..nb {
            let ab = ap.add(b * BLOCK_SIZE);
            acc += blk_dot(rp.add(b * Q40_BLK_BYTES), ld4(ab), ld4(ab.add(16)));
        }
        acc
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        let nb = validate_q40_f32_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let (rb, wp, ap, r4) = (nb * Q40_BLK_BYTES, w.as_ptr(), x.as_ptr(), d.1 & !3);
        // SAFETY: `validate_q40_f32_matvec4` verified all buffer bounds.
        unsafe {
            for r in (0..r4).step_by(4) {
                let rps: [*const u8; 4] = core::array::from_fn(|k| wp.add((r + k) * rb));
                dot_row4(rps, ap, nb, &mut out[r..r + 4]);
            }
            for (r, slot) in out.iter_mut().enumerate().skip(r4) {
                *slot = dot_row1(wp.add(r * rb), ap, nb);
            }
        }
        Ok(())
    }
}
/// Fused NEON 4-row `Q4_0 × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, target_arch = "aarch64"))]
pub fn q40_f32_matvec4_neon_into(
    w: &[u8],
    x: &[f32],
    d: (usize, usize),
    o: &mut [f32],
) -> Result<()> {
    imp::run(w, x, d, o)
}
#[cfg(test)]
#[path = "neon_q40_matvec4_tests.rs"]
mod tests;
