//! Native ARM64 NEON 4-row decode GEMV for `Q6_K × f32` (hoisted `d`, shared `act` loads).
#[cfg(any(test, target_arch = "aarch64"))]
use crate::error::Result;
#[cfg(any(test, target_arch = "aarch64"))]
pub(super) mod imp {
    use super::super::simd::read_f16;
    use super::super::types::QK_K;
    use super::super::wasm_simd_q6k_matvec4::{validate_q6k_matvec4, Q6K_SB_BYTES};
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
    unsafe fn acc16(acc: float32x4_t, sc: i8, q: int8x16_t, a: [float32x4_t; 4]) -> float32x4_t {
        vfmaq_f32(acc, vdupq_n_f32(f32::from(sc)), dot16(q, a))
    }
    unsafe fn ld4(p: *const f32) -> [float32x4_t; 4] {
        core::array::from_fn(|i| vld1q_f32(p.add(i * 4)))
    }
    unsafe fn slice_dot(
        sb: *const u8,
        h: usize,
        p: usize,
        a: [[float32x4_t; 4]; 4],
    ) -> float32x4_t {
        let (off, is) = (p * 16, h * 8 + p);
        let (m0f, m03, bias) = (vdupq_n_u8(0x0F), vdupq_n_u8(0x03), vdupq_n_s8(32));
        let ql0 = vld1q_u8(sb.add(h * 64 + off));
        let ql1 = vld1q_u8(sb.add(h * 64 + 32 + off));
        let qh = vld1q_u8(sb.add(128 + h * 32 + off));
        let mk = |lo: uint8x16_t, hi: uint8x16_t| {
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, vshlq_n_u8::<4>(hi))), bias)
        };
        let sc = |k: usize| *sb.add(192 + is + k) as i8;
        let q0 = mk(vandq_u8(ql0, m0f), vandq_u8(qh, m03));
        let q1 = mk(vandq_u8(ql1, m0f), vandq_u8(vshrq_n_u8::<2>(qh), m03));
        let q2 = mk(vshrq_n_u8::<4>(ql0), vandq_u8(vshrq_n_u8::<4>(qh), m03));
        let q3 = mk(vshrq_n_u8::<4>(ql1), vshrq_n_u8::<6>(qh));
        let s = acc16(vdupq_n_f32(0.0), sc(0), q0, a[0]);
        let s = acc16(s, sc(2), q1, a[1]);
        let s = acc16(s, sc(4), q2, a[2]);
        acc16(s, sc(6), q3, a[3])
    }
    unsafe fn load_slice_acts(ab: *const f32, h: usize, p: usize) -> [[float32x4_t; 4]; 4] {
        let base = h * 128 + p * 16;
        core::array::from_fn(|q| ld4(ab.add(base + q * 32)))
    }
    unsafe fn read_d(sb: *const u8) -> f32 {
        read_f16(core::slice::from_raw_parts(sb.add(208), 2))
    }
    unsafe fn sb_step4(rps: [*const u8; 4], so: usize, ab: *const f32, acc: &mut [f32; 4]) {
        let sbs: [*const u8; 4] = core::array::from_fn(|k| rps[k].add(so));
        let mut sq = [vdupq_n_f32(0.0); 4];
        for h in 0..2usize {
            for p in 0..2usize {
                let a = load_slice_acts(ab, h, p);
                (0..4).for_each(|k| sq[k] = vaddq_f32(sq[k], slice_dot(sbs[k], h, p, a)));
            }
        }
        (0..4).for_each(|k| acc[k] += read_d(sbs[k]) * vaddvq_f32(sq[k]));
    }
    unsafe fn sb_step1(sb: *const u8, ab: *const f32) -> f32 {
        let mut sq = vdupq_n_f32(0.0);
        for h in 0..2usize {
            for p in 0..2usize {
                sq = vaddq_f32(sq, slice_dot(sb, h, p, load_slice_acts(ab, h, p)));
            }
        }
        read_d(sb) * vaddvq_f32(sq)
    }
    unsafe fn dot_row4(rps: [*const u8; 4], ap: *const f32, nsb: usize, dst: &mut [f32]) {
        let mut acc = [0.0f32; 4];
        for sb in 0..nsb {
            sb_step4(rps, sb * Q6K_SB_BYTES, ap.add(sb * QK_K), &mut acc);
        }
        dst.copy_from_slice(&acc);
    }
    unsafe fn dot_row1(rp: *const u8, ap: *const f32, nsb: usize) -> f32 {
        (0..nsb).fold(0.0f32, |acc, sb| {
            acc + sb_step1(rp.add(sb * Q6K_SB_BYTES), ap.add(sb * QK_K))
        })
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        let nsb = validate_q6k_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let (rb, wp, ap, r4) = (nsb * Q6K_SB_BYTES, w.as_ptr(), x.as_ptr(), d.1 & !3);
        // SAFETY: `validate_q6k_matvec4` verified all buffer bounds.
        unsafe {
            for r in (0..r4).step_by(4) {
                let rps: [*const u8; 4] = core::array::from_fn(|k| wp.add((r + k) * rb));
                dot_row4(rps, ap, nsb, &mut out[r..r + 4]);
            }
            for (r, slot) in out.iter_mut().enumerate().skip(r4) {
                *slot = dot_row1(wp.add(r * rb), ap, nsb);
            }
        }
        Ok(())
    }
}
/// Fused NEON 4-row `Q6_K × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, target_arch = "aarch64"))]
pub fn q6k_f32_matvec4_neon_into(
    w: &[u8],
    x: &[f32],
    d: (usize, usize),
    o: &mut [f32],
) -> Result<()> {
    imp::run(w, x, d, o)
}
#[cfg(test)]
#[path = "neon_q6k_all_values_tests.rs"]
mod all_values_tests;
#[cfg(test)]
#[path = "neon_q6k_matvec4_tests.rs"]
mod tests;
