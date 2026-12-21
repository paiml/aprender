//! Native ARM64 NEON 4-row decode GEMV for `Q5_K × f32` (hoisted meta, shared `act` + sums).
#[cfg(any(test, target_arch = "aarch64"))]
use crate::error::Result;
#[cfg(any(test, target_arch = "aarch64"))]
pub(super) mod imp {
    use super::super::simd::{extract_scale_min, read_f16};
    use super::super::types::QK_K;
    use super::super::wasm_simd_q5k_matvec4::validate_q5k_matvec4;
    #[cfg(not(target_arch = "aarch64"))]
    use super::tests::neon_shim::*;
    use super::Result;
    #[cfg(target_arch = "aarch64")]
    use core::arch::aarch64::*;
    const Q5K_SB_BYTES: usize = 176;
    unsafe fn dot16(q: uint8x16_t, a: [float32x4_t; 4]) -> float32x4_t {
        let d8 = |x: uint16x8_t, u: float32x4_t, v: float32x4_t| {
            let l = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(x))), u);
            vfmaq_f32(l, vcvtq_f32_u32(vmovl_high_u16(x)), v)
        };
        let lo = d8(vmovl_u8(vget_low_u8(q)), a[0], a[1]);
        vaddq_f32(lo, d8(vmovl_high_u8(q), a[2], a[3]))
    }
    unsafe fn acc2(
        acc: float32x4_t,
        sc: f32,
        q: [uint8x16_t; 2],
        a: [[float32x4_t; 4]; 2],
    ) -> float32x4_t {
        let s = vaddq_f32(dot16(q[0], a[0]), dot16(q[1], a[1]));
        vfmaq_f32(acc, vdupq_n_f32(sc), s)
    }
    unsafe fn ld4(p: *const f32) -> [float32x4_t; 4] {
        core::array::from_fn(|i| vld1q_f32(p.add(i * 4)))
    }
    unsafe fn sum32(a: [[float32x4_t; 4]; 2]) -> f32 {
        let s4 = |u: [float32x4_t; 4]| vaddq_f32(vaddq_f32(u[0], u[1]), vaddq_f32(u[2], u[3]));
        vaddvq_f32(vaddq_f32(s4(a[0]), s4(a[1])))
    }
    unsafe fn read_meta(p: *const u8) -> (f32, f32, [u8; 12]) {
        let s = core::slice::from_raw_parts(p, 16);
        let mut sc = [0u8; 12];
        sc.copy_from_slice(&s[4..16]);
        (read_f16(&s[..2]), read_f16(&s[2..4]), sc)
    }
    unsafe fn chunk_dot(
        sb: *const u8,
        sc: &[u8; 12],
        c: usize,
        a: [[[float32x4_t; 4]; 2]; 2],
        asum: [f32; 2],
    ) -> (float32x4_t, f32) {
        let (m0f, m16) = (vdupq_n_u8(0x0F), vdupq_n_u8(16));
        let (b0, b1) = (vdupq_n_u8(1u8 << (2 * c)), vdupq_n_u8(1u8 << (2 * c + 1)));
        let ((sc0, m0), (sc1, m1)) = (
            extract_scale_min(sc, 2 * c),
            extract_scale_min(sc, 2 * c + 1),
        );
        let (qh0, qh1) = (vld1q_u8(sb.add(16)), vld1q_u8(sb.add(32)));
        let (q0, q1) = (vld1q_u8(sb.add(48 + c * 32)), vld1q_u8(sb.add(64 + c * 32)));
        let hi = |qh: uint8x16_t, b: uint8x16_t| vandq_u8(vtstq_u8(qh, b), m16);
        let lo0 = vorrq_u8(vandq_u8(q0, m0f), hi(qh0, b0));
        let lo1 = vorrq_u8(vandq_u8(q1, m0f), hi(qh1, b0));
        let hi0 = vorrq_u8(vshrq_n_u8::<4>(q0), hi(qh0, b1));
        let hi1 = vorrq_u8(vshrq_n_u8::<4>(q1), hi(qh1, b1));
        let sq = acc2(vdupq_n_f32(0.0), sc0, [lo0, lo1], a[0]);
        let sq = acc2(sq, sc1, [hi0, hi1], a[1]);
        (sq, m0 * asum[0] + m1 * asum[1])
    }
    unsafe fn load_chunk_acts(ab: *const f32, c: usize) -> ([[[float32x4_t; 4]; 2]; 2], [f32; 2]) {
        let a01 = [ld4(ab.add(c * 64)), ld4(ab.add(c * 64 + 16))];
        let a23 = [ld4(ab.add(c * 64 + 32)), ld4(ab.add(c * 64 + 48))];
        ([a01, a23], [sum32(a01), sum32(a23)])
    }
    unsafe fn sb_step4(rps: [*const u8; 4], so: usize, ab: *const f32, acc: &mut [f32; 4]) {
        let sbs: [*const u8; 4] = core::array::from_fn(|k| rps[k].add(so));
        let meta = core::array::from_fn::<_, 4, _>(|k| read_meta(sbs[k]));
        let (mut sq, mut sm) = ([vdupq_n_f32(0.0); 4], [0.0f32; 4]);
        for c in 0..4usize {
            let (a, asum) = load_chunk_acts(ab, c);
            (0..4).for_each(|k| {
                let (dq, dm) = chunk_dot(sbs[k], &meta[k].2, c, a, asum);
                sq[k] = vaddq_f32(sq[k], dq);
                sm[k] += dm;
            });
        }
        (0..4).for_each(|k| acc[k] += meta[k].0 * vaddvq_f32(sq[k]) - meta[k].1 * sm[k]);
    }
    unsafe fn sb_step1(sb: *const u8, ab: *const f32) -> f32 {
        let (d, dmin, sc) = read_meta(sb);
        let (mut sq, mut sm) = (vdupq_n_f32(0.0), 0.0f32);
        for c in 0..4usize {
            let (a, asum) = load_chunk_acts(ab, c);
            let (dq, dm) = chunk_dot(sb, &sc, c, a, asum);
            sq = vaddq_f32(sq, dq);
            sm += dm;
        }
        d * vaddvq_f32(sq) - dmin * sm
    }
    unsafe fn dot_row4(rps: [*const u8; 4], ap: *const f32, nsb: usize, dst: &mut [f32]) {
        let mut acc = [0.0f32; 4];
        for sb in 0..nsb {
            sb_step4(rps, sb * Q5K_SB_BYTES, ap.add(sb * QK_K), &mut acc);
        }
        dst.copy_from_slice(&acc);
    }
    unsafe fn dot_row1(rp: *const u8, ap: *const f32, nsb: usize) -> f32 {
        (0..nsb).fold(0.0f32, |acc, sb| {
            acc + sb_step1(rp.add(sb * Q5K_SB_BYTES), ap.add(sb * QK_K))
        })
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        let nsb = validate_q5k_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let (rb, wp, ap, r4) = (nsb * Q5K_SB_BYTES, w.as_ptr(), x.as_ptr(), d.1 & !3);
        // SAFETY: `validate_q5k_matvec4` verified all buffer bounds.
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
/// Fused NEON 4-row `Q5_K × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, target_arch = "aarch64"))]
pub fn q5k_f32_matvec4_neon_into(
    w: &[u8],
    x: &[f32],
    d: (usize, usize),
    o: &mut [f32],
) -> Result<()> {
    imp::run(w, x, d, o)
}
#[cfg(test)]
#[path = "neon_q5k_matvec4_tests.rs"]
mod tests;
