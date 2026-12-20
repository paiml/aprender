//! Native ARM64 NEON 4-row decode GEMV for `IQ4_NL × f32` (`vqtbl1q_s8` LUT + `vfmaq_f32`).
#[cfg(any(test, target_arch = "aarch64"))]
use crate::error::Result;
#[cfg(any(test, target_arch = "aarch64"))]
pub(super) mod imp {
    use super::super::iq4_nl::{IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_ELEMS};
    use super::super::iq_grids::KVALUES_IQ4NL;
    use super::super::simd::read_f16;
    use super::super::wasm_simd_iq4nl_matvec4::validate_iq4nl_matvec4;
    #[cfg(not(target_arch = "aarch64"))]
    use super::tests::neon_shim::*;
    use super::Result;
    #[cfg(target_arch = "aarch64")]
    use core::arch::aarch64::*;
    /// SAFETY: All NEON ops are baseline `aarch64` value operations.
    unsafe fn dot16(q: int8x16_t, a: [float32x4_t; 4]) -> float32x4_t {
        let d8 = |x: int16x8_t, u: float32x4_t, v: float32x4_t| {
            let l = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(x))), u);
            vfmaq_f32(l, vcvtq_f32_s32(vmovl_high_s16(x)), v)
        };
        let lo = d8(vmovl_s8(vget_low_s8(q)), a[0], a[1]);
        vaddq_f32(lo, d8(vmovl_high_s8(q), a[2], a[3]))
    }
    /// SAFETY: `p` must point to at least 16 readable `f32` elements.
    unsafe fn ld4(p: *const f32) -> [float32x4_t; 4] {
        core::array::from_fn(|i| vld1q_f32(p.add(i * 4)))
    }
    /// SAFETY: `p` must point to an `IQ4_NL` block (at least 18 readable bytes).
    unsafe fn blk_dot(
        p: *const u8,
        a0: [float32x4_t; 4],
        a1: [float32x4_t; 4],
        m: uint8x16_t,
        lut: int8x16_t,
    ) -> f32 {
        let (d, qb) = (
            read_f16(core::slice::from_raw_parts(p, 2)),
            vld1q_u8(p.add(2)),
        );
        let (q0, q1) = (
            vqtbl1q_s8(lut, vandq_u8(qb, m)),
            vqtbl1q_s8(lut, vshrq_n_u8::<4>(qb)),
        );
        d * vaddvq_f32(vaddq_f32(dot16(q0, a0), dot16(q1, a1)))
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        let nb = validate_iq4nl_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let (rb, wp, ap, r4) = (nb * IQ4_NL_BLOCK_BYTES, w.as_ptr(), x.as_ptr(), d.1 & !3);
        // SAFETY: `validate_iq4nl_matvec4` guaranteed all bounds; `KVALUES_IQ4NL` is 16 bytes.
        unsafe {
            let (lut, m) = (vld1q_s8(KVALUES_IQ4NL.as_ptr()), vdupq_n_u8(0x0F));
            for r in (0..r4).step_by(4) {
                let rps: [*const u8; 4] = core::array::from_fn(|k| wp.add((r + k) * rb));
                let mut acc = [0.0f32; 4];
                for b in 0..nb {
                    let (bo, ab) = (b * IQ4_NL_BLOCK_BYTES, ap.add(b * IQ4_NL_BLOCK_ELEMS));
                    let (a0, a1) = (ld4(ab), ld4(ab.add(16)));
                    for k in 0..4 {
                        acc[k] += blk_dot(rps[k].add(bo), a0, a1, m, lut);
                    }
                }
                out[r..r + 4].copy_from_slice(&acc);
            }
            for (r, slot) in out.iter_mut().enumerate().skip(r4) {
                let (mut acc, rp) = (0.0f32, wp.add(r * rb));
                for b in 0..nb {
                    let ab = ap.add(b * IQ4_NL_BLOCK_ELEMS);
                    acc += blk_dot(
                        rp.add(b * IQ4_NL_BLOCK_BYTES),
                        ld4(ab),
                        ld4(ab.add(16)),
                        m,
                        lut,
                    );
                }
                *slot = acc;
            }
        }
        Ok(())
    }
}
/// Fused NEON 4-row `IQ4_NL × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, target_arch = "aarch64"))]
pub fn iq4nl_f32_matvec4_neon_into(
    w: &[u8],
    x: &[f32],
    d: (usize, usize),
    o: &mut [f32],
) -> Result<()> {
    imp::run(w, x, d, o)
}
#[cfg(test)]
#[path = "neon_iq4nl_matvec4_tests.rs"]
mod tests;
