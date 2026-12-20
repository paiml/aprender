//! Native ARM64 NEON 4-row decode GEMV for `BF16 × f32` (`vshll_n_u16` + `vfmaq_f32`).
#[cfg(any(test, target_arch = "aarch64"))]
use crate::error::Result;
#[cfg(any(test, target_arch = "aarch64"))]
pub(super) mod imp {
    use super::super::wasm_simd_bf16_matvec4::validate_bf16_matvec4;
    #[cfg(not(target_arch = "aarch64"))]
    use super::tests::neon_shim::*;
    use super::Result;
    #[cfg(target_arch = "aarch64")]
    use core::arch::aarch64::*;
    #[inline]
    unsafe fn bf16_tail(rp: *const u8, ap: *const f32, c4: usize, in_d: usize) -> f32 {
        let mut s = 0.0f32;
        for c in c4..in_d {
            let bits = u16::from_le_bytes(*(rp.add(c * 2) as *const [u8; 2]));
            s += f32::from_bits(u32::from(bits) << 16) * *ap.add(c);
        }
        s
    }
    #[inline]
    unsafe fn ld_bf16x4(p: *const u8) -> float32x4_t {
        let mut tmp = [0u16; 4];
        core::ptr::copy_nonoverlapping(p, tmp.as_mut_ptr().cast(), 8);
        vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(tmp.as_ptr())))
    }
    unsafe fn dot_row4(
        rps: [*const u8; 4],
        ap: *const f32,
        c4: usize,
        in_d: usize,
        dst: &mut [f32],
    ) {
        let mut acc = [vdupq_n_f32(0.0); 4];
        for c in (0..c4).step_by(4) {
            let a = vld1q_f32(ap.add(c));
            for k in 0..4 {
                acc[k] = vfmaq_f32(acc[k], ld_bf16x4(rps[k].add(c * 2)), a);
            }
        }
        for k in 0..4 {
            dst[k] = vaddvq_f32(acc[k]) + bf16_tail(rps[k], ap, c4, in_d);
        }
    }
    unsafe fn dot_row1(rp: *const u8, ap: *const f32, c4: usize, in_d: usize) -> f32 {
        let mut acc = vdupq_n_f32(0.0);
        for c in (0..c4).step_by(4) {
            acc = vfmaq_f32(acc, ld_bf16x4(rp.add(c * 2)), vld1q_f32(ap.add(c)));
        }
        vaddvq_f32(acc) + bf16_tail(rp, ap, c4, in_d)
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        validate_bf16_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let (in_d, out_d) = d;
        let (rb, c4, r4, wp, ap) = (in_d * 2, in_d & !3, out_d & !3, w.as_ptr(), x.as_ptr());
        // SAFETY: `validate_bf16_matvec4` guaranteed `w.len() == out_d * in_d * 2`, `x.len() == in_d`, `out.len() == out_d`.
        unsafe {
            for r in (0..r4).step_by(4) {
                let rps: [*const u8; 4] = core::array::from_fn(|k| wp.add((r + k) * rb));
                dot_row4(rps, ap, c4, in_d, &mut out[r..r + 4]);
            }
            for (r, slot) in out.iter_mut().enumerate().skip(r4) {
                *slot = dot_row1(wp.add(r * rb), ap, c4, in_d);
            }
        }
        Ok(())
    }
}
/// Fused NEON 4-row `BF16 × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, target_arch = "aarch64"))]
pub fn bf16_f32_matvec4_neon_into(
    w: &[u8],
    x: &[f32],
    d: (usize, usize),
    o: &mut [f32],
) -> Result<()> {
    imp::run(w, x, d, o)
}
#[cfg(test)]
#[path = "neon_bf16_matvec4_tests.rs"]
mod tests;
