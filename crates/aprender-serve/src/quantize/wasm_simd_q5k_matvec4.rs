//! Fused `wasm32::simd128` 4-row decode GEMV for `Q5_K × f32` (hoisted meta, shared `act` + sums).
use super::types::QK_K;
use crate::error::{RealizarError, Result};
/// Bytes per `Q5_K` super-block (`256` elems: `2B d`, `2B dmin`, `12B sc`, `32B qh`, `128B qs`).
pub const Q5K_SB_BYTES: usize = 176;
/// Pure-CPU unconditional shape validator for 4-row `Q5_K × f32` decode GEMV.
pub fn validate_q5k_matvec4(lens: [usize; 3], in_d: usize, out_d: usize) -> Result<usize> {
    let err = |reason| Err(RealizarError::InvalidShape { reason });
    if in_d == 0 || !in_d.is_multiple_of(QK_K) || out_d == 0 {
        return err(format!("bad dims: in_d={in_d} out_d={out_d}"));
    }
    let (nsb, [w, act, out]) = (in_d / QK_K, lens);
    let need = out_d
        .checked_mul(nsb)
        .and_then(|v| v.checked_mul(Q5K_SB_BYTES));
    if Some(w) != need || act != in_d || out != out_d {
        return err(format!("bad shape: w={w} act={act} out={out} nsb={nsb}"));
    }
    Ok(nsb)
}

#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub(super) mod imp {
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    use super::super::fused_q5k_q6k::fused_q5k_dot as tail_dot;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use super::super::wasm_simd_q40_q5k::fused_q5k_dot_wasm_simd128 as tail_dot;
    use super::super::{dequant::read_f16, simd::extract_scale_min};
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    use super::tests::wasm_shim::*;
    use super::{Result, Q5K_SB_BYTES, QK_K};
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use core::arch::wasm32::*;

    fn hsum(v: v128) -> f32 {
        f32x4_extract_lane::<0>(v)
            + f32x4_extract_lane::<1>(v)
            + f32x4_extract_lane::<2>(v)
            + f32x4_extract_lane::<3>(v)
    }
    fn dot16(q: v128, a: [v128; 4]) -> v128 {
        let d8 = |x, u, v| {
            let l = f32x4_convert_i32x4(i32x4_extend_low_i16x8(x));
            let h = f32x4_convert_i32x4(i32x4_extend_high_i16x8(x));
            f32x4_add(f32x4_mul(l, u), f32x4_mul(h, v))
        };
        f32x4_add(
            d8(i16x8_extend_low_u8x16(q), a[0], a[1]),
            d8(i16x8_extend_high_u8x16(q), a[2], a[3]),
        )
    }
    fn acc_pair(acc: v128, sc: f32, q: (v128, v128), a: ([v128; 4], [v128; 4])) -> v128 {
        let s = f32x4_add(dot16(q.0, a.0), dot16(q.1, a.1));
        f32x4_add(acc, f32x4_mul(f32x4_splat(sc), s))
    }
    unsafe fn load_meta(p: *const u8) -> (f32, f32, [u8; 12], v128, v128) {
        let mut sc = [0u8; 12];
        sc.copy_from_slice(core::slice::from_raw_parts(p.add(4), 12));
        let d = read_f16(core::slice::from_raw_parts(p, 2));
        let dm = read_f16(core::slice::from_raw_parts(p.add(2), 2));
        let (q0, q1) = (v128_load(p.add(16).cast()), v128_load(p.add(32).cast()));
        (d, dm, sc, q0, q1)
    }
    unsafe fn sb_step(rps: [*const u8; 4], so: usize, ab: *const f32, acc: &mut [f32; 4]) {
        let (m0f, m01) = (u8x16_splat(0x0F), u8x16_splat(0x01));
        let meta = core::array::from_fn::<_, 4, _>(|k| load_meta(rps[k].add(so)));
        let (mut sq, mut sm) = ([f32x4_splat(0.0); 4], [0.0f32; 4]);
        let hi = |qh: v128, s: usize| u8x16_shl(v128_and(u8x16_shr(qh, s as u32), m01), 4);
        let ld =
            |p: *const f32| core::array::from_fn::<_, 4, _>(|i| v128_load(p.add(i * 4).cast()));
        let s8 = |u: [v128; 4], v: [v128; 4]| {
            hsum(f32x4_add(
                f32x4_add(f32x4_add(u[0], u[1]), f32x4_add(u[2], u[3])),
                f32x4_add(f32x4_add(v[0], v[1]), f32x4_add(v[2], v[3])),
            ))
        };
        for c in 0..4usize {
            let (s0, s1, qo) = (2 * c, 2 * c + 1, so + 48 + c * 32);
            let (a0, a1) = (ld(ab.add(s0 * 32)), ld(ab.add(s0 * 32 + 16)));
            let (a2, a3) = (ld(ab.add(s1 * 32)), ld(ab.add(s1 * 32 + 16)));
            let (as0, as1) = (s8(a0, a1), s8(a2, a3));
            for k in 0..4 {
                let (sc0, m0) = extract_scale_min(&meta[k].2, s0);
                let (sc1, m1) = extract_scale_min(&meta[k].2, s1);
                let (ql0, ql1) = (
                    v128_load(rps[k].add(qo).cast()),
                    v128_load(rps[k].add(qo + 16).cast()),
                );
                let (qh0, qh1) = (meta[k].3, meta[k].4);
                let q_lo = (
                    v128_or(v128_and(ql0, m0f), hi(qh0, s0)),
                    v128_or(v128_and(ql1, m0f), hi(qh1, s0)),
                );
                let q_hi = (
                    v128_or(u8x16_shr(ql0, 4), hi(qh0, s1)),
                    v128_or(u8x16_shr(ql1, 4), hi(qh1, s1)),
                );
                sq[k] = acc_pair(acc_pair(sq[k], sc0, q_lo, (a0, a1)), sc1, q_hi, (a2, a3));
                sm[k] += m0 * as0 + m1 * as1;
            }
        }
        for k in 0..4 {
            acc[k] += meta[k].0 * hsum(sq[k]) - meta[k].1 * sm[k];
        }
    }

    pub(super) fn matvec4(w: &[u8], act: &[f32], out: &mut [f32], d: (usize, usize)) -> Result<()> {
        let ((nsb, od), rb) = (d, d.0 * Q5K_SB_BYTES);
        let (wp, ap, r4) = (w.as_ptr(), act.as_ptr(), od & !3);
        // SAFETY: `validate_q5k_matvec4` guaranteed all slice bounds match `od`, `nsb`, and `QK_K`.
        unsafe {
            for r in (0..r4).step_by(4) {
                let (mut acc, rps) = ([0.0f32; 4], core::array::from_fn(|k| wp.add((r + k) * rb)));
                for sb in 0..nsb {
                    sb_step(rps, sb * Q5K_SB_BYTES, ap.add(sb * QK_K), &mut acc);
                }
                out[r..r + 4].copy_from_slice(&acc);
            }
        }
        for r in r4..od {
            out[r] = tail_dot(&w[r * rb..(r + 1) * rb], act)?;
        }
        Ok(())
    }
}

/// Fused 4-row `Q5_K × f32` decode GEMV into `out`.
pub fn fused_q5k_matvec4_into(
    w: &[u8],
    act: &[f32],
    in_d: usize,
    out_d: usize,
    out: &mut [f32],
) -> Result<()> {
    let nsb = validate_q5k_matvec4([w.len(), act.len(), out.len()], in_d, out_d)?;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return imp::matvec4(w, act, out, (nsb, out_d));
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let rb = nsb * Q5K_SB_BYTES;
        for (r, slot) in out.iter_mut().take(out_d).enumerate() {
            *slot = super::fused_q5k_q6k::fused_q5k_dot(&w[r * rb..(r + 1) * rb], act)?;
        }
        Ok(())
    }
}

/// Fused 4-row SIMD128 `Q5_K × f32` decode GEMV into `out` (`d = (in_d, out_d)`).
#[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
pub(crate) fn q5k_f32_matvec4_simd_into(
    w: &[u8],
    act: &[f32],
    d: (usize, usize),
    out: &mut [f32],
) -> Result<()> {
    let nsb = validate_q5k_matvec4([w.len(), act.len(), out.len()], d.0, d.1)?;
    imp::matvec4(w, act, out, (nsb, d.1))
}

#[cfg(test)]
#[path = "wasm_simd_q5k_matvec4_tests.rs"]
mod tests;
