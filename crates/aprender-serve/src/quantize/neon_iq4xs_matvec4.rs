//! Native ARM64 NEON 4-row decode GEMV for `IQ4_XS × f32` (`vqtbl1q_s8` LUT + `vfmaq_f32`).
#[cfg(any(test, target_arch = "aarch64"))]
use crate::error::Result;
#[cfg(any(test, target_arch = "aarch64"))]
pub(super) mod imp {
    use super::super::iq4_xs::{IQ4_XS_BLOCK_BYTES as BB, IQ4_XS_BLOCK_ELEMS as BE};
    use super::super::iq_grids::KVALUES_IQ4NL;
    use super::super::simd::read_f16;
    use super::super::wasm_simd_iq4xs_matvec4::validate_iq4xs_matvec4;
    #[cfg(not(target_arch = "aarch64"))]
    use super::tests::neon_shim::*;
    use super::Result;
    #[cfg(target_arch = "aarch64")]
    use core::arch::aarch64::*;
    type Act = ([float32x4_t; 4], [float32x4_t; 4]);
    type Tbl = (uint8x16_t, int8x16_t);
    /// SAFETY: All NEON ops are baseline `aarch64` value operations.
    unsafe fn dot16(q: int8x16_t, a: [float32x4_t; 4]) -> float32x4_t {
        let d8 = |x: int16x8_t, u: float32x4_t, v: float32x4_t| {
            let l = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(x))), u);
            vfmaq_f32(l, vcvtq_f32_s32(vmovl_high_s16(x)), v)
        };
        let lo = d8(vmovl_s8(vget_low_s8(q)), a[0], a[1]);
        vaddq_f32(lo, d8(vmovl_high_s8(q), a[2], a[3]))
    }
    /// SAFETY: `p` must point to at least 32 readable `f32` elements.
    unsafe fn ld8(p: *const f32) -> Act {
        let f = |o| core::array::from_fn(|i| vld1q_f32(p.add(o + i * 4)));
        (f(0), f(16))
    }
    /// SAFETY: `p` must point to an `IQ4_XS` header (at least 8 readable bytes).
    unsafe fn sb_scales(p: *const u8) -> [f32; 8] {
        let d = read_f16(core::slice::from_raw_parts(p, 2));
        let sh = u16::from_le_bytes([*p.add(2), *p.add(3)]);
        let sl = core::slice::from_raw_parts(p.add(4), 4);
        core::array::from_fn(|ib| {
            let lo = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16;
            d * (f32::from(lo | (((sh >> (2 * ib)) & 3) << 4)) - 32.0)
        })
    }
    /// SAFETY: `qp` must point to at least 16 readable quantized bytes.
    unsafe fn sub_dot(qp: *const u8, a: Act, t: Tbl) -> f32 {
        let qb = vld1q_u8(qp);
        let q0 = vqtbl1q_s8(t.1, vandq_u8(qb, t.0));
        let q1 = vqtbl1q_s8(t.1, vshrq_n_u8::<4>(qb));
        vaddvq_f32(vaddq_f32(dot16(q0, a.0), dot16(q1, a.1)))
    }
    /// SAFETY: `rps` point to valid `IQ4_XS` super-blocks; `ab` points to 256 `f32`s.
    unsafe fn acc4_sb(rps: [*const u8; 4], so: usize, ab: *const f32, t: Tbl, acc: &mut [f32; 4]) {
        let dls: [[f32; 8]; 4] = core::array::from_fn(|k| sb_scales(rps[k].add(so)));
        for ib in 0..8 {
            let a = ld8(ab.add(ib * 32));
            for k in 0..4 {
                acc[k] += dls[k][ib] * sub_dot(rps[k].add(so + 8 + ib * 16), a, t);
            }
        }
    }
    /// SAFETY: `rp` points to a valid `IQ4_XS` super-block; `ab` points to 256 `f32`s.
    unsafe fn dot1_sb(rp: *const u8, ab: *const f32, t: Tbl) -> f32 {
        sb_scales(rp)
            .into_iter()
            .enumerate()
            .map(|(ib, dl)| dl * sub_dot(rp.add(8 + ib * 16), ld8(ab.add(ib * 32)), t))
            .sum()
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        let nsb = validate_iq4xs_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let (rb, wp, ap, r4) = (nsb * BB, w.as_ptr(), x.as_ptr(), d.1 & !3);
        // SAFETY: `validate_iq4xs_matvec4` guaranteed bounds; `KVALUES_IQ4NL` is 16 bytes.
        unsafe {
            let t = (vdupq_n_u8(0x0F), vld1q_s8(KVALUES_IQ4NL.as_ptr()));
            for r in (0..r4).step_by(4) {
                let rps: [*const u8; 4] = core::array::from_fn(|k| wp.add((r + k) * rb));
                let mut acc = [0.0f32; 4];
                (0..nsb).for_each(|sb| acc4_sb(rps, sb * BB, ap.add(sb * BE), t, &mut acc));
                out[r..r + 4].copy_from_slice(&acc);
            }
            for (r, slot) in out.iter_mut().enumerate().skip(r4) {
                let rp = wp.add(r * rb);
                *slot = (0..nsb)
                    .map(|sb| dot1_sb(rp.add(sb * BB), ap.add(sb * BE), t))
                    .sum();
            }
        }
        Ok(())
    }
}
/// Fused NEON 4-row `IQ4_XS × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, target_arch = "aarch64"))]
pub fn iq4xs_f32_matvec4_neon_into(
    w: &[u8],
    x: &[f32],
    d: (usize, usize),
    o: &mut [f32],
) -> Result<()> {
    #[cfg(test)]
    tests::bump_calls();
    imp::run(w, x, d, o)
}
#[cfg(test)]
#[path = "neon_iq4xs_matvec4_tests.rs"]
pub(crate) mod tests;
