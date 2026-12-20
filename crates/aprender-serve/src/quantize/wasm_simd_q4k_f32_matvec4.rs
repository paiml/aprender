//! Fused `wasm32::simd128` 4-row decode GEMV for `Q4_K × f32` (hoisted meta, shared `act` + sums).
use super::types::QK_K;
use crate::error::{RealizarError, Result};
/// Bytes per `Q4_K` super-block (`256` elems: `2B d`, `2B dmin`, `12B sc`, `128B qs`).
pub const Q4K_SB_BYTES: usize = 144;
/// Pure-CPU unconditional shape validator for 4-row `Q4_K × f32` decode GEMV.
pub fn validate_q4k_f32_matvec4(lens: [usize; 3], in_d: usize, out_d: usize) -> Result<usize> {
    let err = |reason| Err(RealizarError::InvalidShape { reason });
    if in_d == 0 || !in_d.is_multiple_of(QK_K) || out_d == 0 {
        return err(format!("bad dims: {in_d}x{out_d}"));
    }
    let (nsb, [w, act, out]) = (in_d / QK_K, lens);
    let need = out_d.checked_mul(nsb).and_then(|v| v.checked_mul(144));
    if Some(w) != need || act != in_d || out != out_d {
        return err(format!("bad shape: {w}/{act}/{out}"));
    }
    Ok(nsb)
}
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) mod imp {
    use super::super::{dequant::read_f16, simd::extract_scale_min};
    use super::{Result, Q4K_SB_BYTES, QK_K};
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    use {super::super::fused_k::fused_q4k_dot as tail_dot, super::tests::wasm_shim::*};
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use {
        super::super::wasm_simd_k::fused_q4k_dot_wasm_simd128 as tail_dot, core::arch::wasm32::*,
    };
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
        let lo = d8(i16x8_extend_low_u8x16(q), a[0], a[1]);
        f32x4_add(lo, d8(i16x8_extend_high_u8x16(q), a[2], a[3]))
    }
    fn acc2(acc: v128, sc: f32, q: [v128; 2], a: [[v128; 4]; 2]) -> v128 {
        let s = f32x4_add(dot16(q[0], a[0]), dot16(q[1], a[1]));
        f32x4_add(acc, f32x4_mul(f32x4_splat(sc), s))
    }
    unsafe fn sb_step(rps: [*const u8; 4], so: usize, ab: *const f32, acc: &mut [f32; 4]) {
        let m0f = u8x16_splat(0x0F);
        let meta = core::array::from_fn::<_, 4, _>(|k| {
            let s = core::slice::from_raw_parts(rps[k].add(so), 16);
            let mut sc = [0u8; 12];
            sc.copy_from_slice(&s[4..16]);
            (read_f16(&s[..2]), read_f16(&s[2..4]), sc)
        });
        let (mut sq, mut sm) = ([f32x4_splat(0.0); 4], [0.0f32; 4]);
        let ld = |p: *const f32| core::array::from_fn(|i| v128_load(p.add(i * 4).cast()));
        let s4 = |u: [v128; 4]| f32x4_add(f32x4_add(u[0], u[1]), f32x4_add(u[2], u[3]));
        for c in 0..4usize {
            let (s0, s1, qo) = (2 * c, 2 * c + 1, so + 16 + c * 32);
            let a01 = [ld(ab.add(s0 * 32)), ld(ab.add(s0 * 32 + 16))];
            let a23 = [ld(ab.add(s1 * 32)), ld(ab.add(s1 * 32 + 16))];
            let as0 = hsum(f32x4_add(s4(a01[0]), s4(a01[1])));
            let as1 = hsum(f32x4_add(s4(a23[0]), s4(a23[1])));
            for k in 0..4 {
                let (sc0, m0) = extract_scale_min(&meta[k].2, s0);
                let (sc1, m1) = extract_scale_min(&meta[k].2, s1);
                let q0 = v128_load(rps[k].add(qo).cast());
                let q1 = v128_load(rps[k].add(qo + 16).cast());
                sq[k] = acc2(sq[k], sc0, [v128_and(q0, m0f), v128_and(q1, m0f)], a01);
                sq[k] = acc2(sq[k], sc1, [u8x16_shr(q0, 4), u8x16_shr(q1, 4)], a23);
                sm[k] += m0 * as0 + m1 * as1;
            }
        }
        for k in 0..4 {
            acc[k] += meta[k].0 * hsum(sq[k]) - meta[k].1 * sm[k];
        }
    }
    pub(super) fn matvec4(w: &[u8], act: &[f32], out: &mut [f32], d: (usize, usize)) -> Result<()> {
        let ((nsb, od), rb) = (d, d.0 * Q4K_SB_BYTES);
        let (wp, ap, r4) = (w.as_ptr(), act.as_ptr(), od & !3);
        // SAFETY: `validate_q4k_f32_matvec4` guaranteed all slice bounds match `od`, `nsb`, and `QK_K`.
        unsafe {
            for r in (0..r4).step_by(4) {
                let (mut acc, rps) = ([0.0f32; 4], core::array::from_fn(|k| wp.add((r + k) * rb)));
                for sb in 0..nsb {
                    sb_step(rps, sb * Q4K_SB_BYTES, ap.add(sb * QK_K), &mut acc);
                }
                out[r..r + 4].copy_from_slice(&acc);
            }
        }
        for r in r4..od {
            out[r] = tail_dot(&w[r * rb..(r + 1) * rb], act)?;
        }
        Ok(())
    }
    pub(super) fn run(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
        let nsb = super::validate_q4k_f32_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        matvec4(w, x, out, (nsb, d.1))
    }
}
/// Fused 4-row `Q4_K × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
pub fn q4k_f32_matvec4_into(w: &[u8], x: &[f32], d: (usize, usize), out: &mut [f32]) -> Result<()> {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return imp::run(w, x, d, out);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let nsb = validate_q4k_f32_matvec4([w.len(), x.len(), out.len()], d.0, d.1)?;
        let rb = nsb * Q4K_SB_BYTES;
        for (r, slot) in out.iter_mut().enumerate() {
            *slot = super::fused_k::fused_q4k_dot(&w[r * rb..(r + 1) * rb], x)?;
        }
        Ok(())
    }
}
#[cfg(test)]
#[path = "wasm_simd_q4k_f32_matvec4_tests.rs"]
mod tests;
