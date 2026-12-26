//! WebAssembly SIMD128 (`+simd128`) RoPE rotation, fused SwiGLU, and Softmax kernels.

const LOG2_E: f32 = std::f32::consts::LOG2_E;
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
const EXP_MIN: f32 = -87.336_55;
const EXP_MAX: f32 = 88.0;

/// Range-reduced Cody-Waite degree-6 `exp(x)` on `(-87.33655, 88.0)` (`<5e-7` rel err;
/// saturates to `0.0` at `<= EXP_MIN` and `+inf` at `>= EXP_MAX`, matching `exp_f32x4`).
#[inline]
pub(crate) fn fast_exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= EXP_MIN {
        return 0.0;
    }
    if x >= EXP_MAX {
        return f32::INFINITY;
    }
    let k = (x * LOG2_E).round_ties_even();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut p = 1.0f32 / 720.0;
    for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = c + r * p;
    }
    f32::from_bits(((k as i32 + 127) as u32) << 23) * p
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::{EXP_MAX, EXP_MIN, LN2_HI, LN2_LO, LOG2_E};
    use core::arch::wasm32::*;

    #[inline]
    pub(crate) fn exp_f32x4(x: v128) -> v128 {
        let xc = f32x4_max(f32x4_min(x, f32x4_splat(EXP_MAX)), f32x4_splat(EXP_MIN));
        let k = f32x4_nearest(f32x4_mul(xc, f32x4_splat(LOG2_E)));
        let r = f32x4_sub(
            f32x4_sub(xc, f32x4_mul(k, f32x4_splat(LN2_HI))),
            f32x4_mul(k, f32x4_splat(LN2_LO)),
        );
        let mut p = f32x4_splat(1.0 / 720.0);
        for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
            p = f32x4_add(f32x4_splat(c), f32x4_mul(r, p));
        }
        let pow2k = i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(k), i32x4_splat(127)), 23);
        let res = v128_bitselect(
            f32x4_splat(0.0),
            f32x4_mul(pow2k, p),
            f32x4_le(x, f32x4_splat(EXP_MIN)),
        );
        let res = v128_bitselect(
            f32x4_splat(f32::INFINITY),
            res,
            f32x4_ge(x, f32x4_splat(EXP_MAX)),
        );
        v128_bitselect(f32x4_splat(f32::NAN), res, f32x4_ne(x, x))
    }

    pub(crate) fn apply_rope_rotation_wasm_simd128(
        x1: &mut [f32],
        x2: &mut [f32],
        cos_vals: &[f32],
        sin_vals: &[f32],
    ) {
        let n = x1.len();
        assert!(x2.len() >= n && cos_vals.len() >= n && sin_vals.len() >= n);
        let (s4, p1, p2, pc, ps) = (
            n & !3,
            x1.as_mut_ptr(),
            x2.as_mut_ptr(),
            cos_vals.as_ptr(),
            sin_vals.as_ptr(),
        );
        // SAFETY: `s4 <= n <= min(x1, x2, cos_vals, sin_vals)` (asserted above).
        unsafe {
            for i in (0..s4).step_by(4) {
                let (v1, v2) = (v128_load(p1.add(i).cast()), v128_load(p2.add(i).cast()));
                let (c, s) = (v128_load(pc.add(i).cast()), v128_load(ps.add(i).cast()));
                v128_store(
                    p1.add(i).cast(),
                    f32x4_sub(f32x4_mul(v1, c), f32x4_mul(v2, s)),
                );
                v128_store(
                    p2.add(i).cast(),
                    f32x4_add(f32x4_mul(v1, s), f32x4_mul(v2, c)),
                );
            }
        }
        for i in s4..n {
            let (v1, v2, c, s) = (x1[i], x2[i], cos_vals[i], sin_vals[i]);
            x1[i] = v1 * c - v2 * s;
            x2[i] = v1 * s + v2 * c;
        }
    }

    pub(crate) fn fused_swiglu_wasm_simd128(gate: &mut [f32], up: &[f32]) {
        let n = gate.len().min(up.len());
        let (s4, gp, up_p, one) = (n & !3, gate.as_mut_ptr(), up.as_ptr(), f32x4_splat(1.0));
        // SAFETY: `s4 <= n <= min(gate.len(), up.len())`.
        unsafe {
            for i in (0..s4).step_by(4) {
                let (g, u) = (v128_load(gp.add(i).cast()), v128_load(up_p.add(i).cast()));
                let sig = f32x4_div(g, f32x4_add(one, exp_f32x4(f32x4_neg(g))));
                v128_store(gp.add(i).cast(), f32x4_mul(sig, u));
            }
        }
        for i in s4..n {
            let g = gate[i];
            gate[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
    }

    pub(crate) fn softmax_wasm_simd128(x: &mut [f32]) {
        let (n, s4, xp) = (x.len(), x.len() & !3, x.as_mut_ptr());
        // SAFETY: `s4 <= n == x.len()`.
        unsafe {
            let mut vmax = f32x4_splat(f32::NEG_INFINITY);
            for i in (0..s4).step_by(4) {
                vmax = f32x4_pmax(vmax, v128_load(xp.add(i).cast()));
            }
            let mut max = f32x4_extract_lane::<0>(vmax)
                .max(f32x4_extract_lane::<1>(vmax))
                .max(f32x4_extract_lane::<2>(vmax))
                .max(f32x4_extract_lane::<3>(vmax));
            for i in s4..n {
                max = max.max(*xp.add(i));
            }
            // The sum is taken in f64: an f32 sum drifts on long rows.
            let (vm, mut vsum) = (f32x4_splat(max), f64x2_splat(0.0));
            for i in (0..s4).step_by(4) {
                let e = exp_f32x4(f32x4_sub(v128_load(xp.add(i).cast()), vm));
                v128_store(xp.add(i).cast(), e);
                let high = i32x4_shuffle::<2, 3, 2, 3>(e, e);
                vsum = f64x2_add(vsum, f64x2_promote_low_f32x4(e));
                vsum = f64x2_add(vsum, f64x2_promote_low_f32x4(high));
            }
            let mut sum = f64x2_extract_lane::<0>(vsum) + f64x2_extract_lane::<1>(vsum);
            for i in s4..n {
                let e = (*xp.add(i) - max).exp();
                *xp.add(i) = e;
                sum += f64::from(e);
            }
            let sum = sum as f32;
            let (inv, vinv) = (1.0 / sum, f32x4_splat(1.0 / sum));
            for i in (0..s4).step_by(4) {
                v128_store(
                    xp.add(i).cast(),
                    f32x4_mul(v128_load(xp.add(i).cast()), vinv),
                );
            }
            for i in s4..n {
                *xp.add(i) *= inv;
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use imp::{
    apply_rope_rotation_wasm_simd128, exp_f32x4, fused_swiglu_wasm_simd128, softmax_wasm_simd128,
};

#[cfg(test)]
#[path = "wasm_simd_ops_tests.rs"]
mod tests;
