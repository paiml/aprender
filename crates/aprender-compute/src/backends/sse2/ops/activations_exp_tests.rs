use super::{
    SSE2_EXP_FAST_VECS, SSE2_EXP_POLY, SSE2_GELU_COEFF, SSE2_GELU_FAST_VECS, SSE2_GELU_SQRT_2_PI,
    SSE2_GELU_SQRT_2_PI_F64, SSE2_LN2_HI, SSE2_LN2_LO, SSE2_TANH_FAST_VECS, SSE2_TANH_GELU_GUARD,
};
use crate::backends::sse2::Sse2Backend;
use crate::backends::VectorBackend;

const SENTINEL: f32 = -999.0;

fn reset_fast() {
    SSE2_EXP_FAST_VECS.with(|c| c.set(0));
    SSE2_GELU_FAST_VECS.with(|c| c.set(0));
    SSE2_TANH_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    SSE2_EXP_FAST_VECS.with(core::cell::Cell::get)
}

fn gelu_fast_vecs() -> usize {
    SSE2_GELU_FAST_VECS.with(core::cell::Cell::get)
}

fn tanh_fast_vecs() -> usize {
    SSE2_TANH_FAST_VECS.with(core::cell::Cell::get)
}

#[test]
fn sse2_exp_poly_coefficients_match_exact_factorials() {
    let expected: [f32; 6] = [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 1.0 / 2.0, 1.0];
    for (i, (&got, &exp)) in SSE2_EXP_POLY.iter().zip(expected.iter()).enumerate() {
        assert_eq!(got.to_bits(), exp.to_bits(), "coeff[{i}]");
    }
    assert_eq!(SSE2_LN2_HI.to_bits(), 0.693_145_75_f32.to_bits());
    assert_eq!(SSE2_LN2_LO.to_bits(), 1.428_606_8e-6_f32.to_bits());
    assert_eq!(SSE2_GELU_SQRT_2_PI.to_bits(), 0.797_884_56_f32.to_bits());
    assert_eq!(SSE2_GELU_SQRT_2_PI_F64.to_bits(), 0.797_884_56_f64.to_bits());
    assert_eq!(SSE2_GELU_COEFF.to_bits(), 0.044_715_f32.to_bits());
    assert_eq!(SSE2_TANH_GELU_GUARD.to_bits(), 40.0_f32.to_bits());
}

#[test]
fn sse2_exp_matches_scalar_across_closed_range_and_tails() {
    for &len in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64] {
        let a: Vec<f32> = (0..len)
            .map(|i| {
                (-87.0 + (i as f32) * (175.0 / (len.saturating_sub(1).max(1) as f32))).min(88.0)
            })
            .collect();
        let mut got = vec![SENTINEL; len];
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::exp(&a, &mut got);
        }
        assert_eq!(fast_vecs(), len / 4, "len={len}");
        for i in 0..len {
            let e = a[i].exp();
            let rel = (got[i] - e).abs() / e.abs().max(1e-38);
            assert!(
                rel <= 3e-7,
                "len={len} i={i} x={}: got={} exp={e} rel={rel:.2e}",
                a[i],
                got[i]
            );
        }
    }
}

#[test]
fn sse2_exp_isolated_guard_boundaries_and_edges() {
    // Regression: old unguarded SSE2 exp overflowed k+127 into sign bit for x=100/-100.
    // Place each edge at every lane index 0..4 to kill lane-0-only movemask mutations.
    // 1-ULP edges next_up(88.0) = 88.000008 and next_down(-87.0) = -87.000008 leave zero f32 gap.
    let hi_next = f32::from_bits(88.0_f32.to_bits() + 1);
    let lo_next = f32::from_bits((-87.0_f32).to_bits() + 1);
    for &edge in &[
        hi_next,
        88.01f32,
        88.40,
        100.0,
        lo_next,
        -87.01,
        -87.75,
        -100.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        for lane in 0..4usize {
            let mut v = [0.0f32, 1.0, -1.0, 0.5];
            v[lane] = edge;
            let mut got = [SENTINEL; 4];
            reset_fast();
            // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
            unsafe {
                Sse2Backend::exp(&v, &mut got);
            }
            assert_eq!(fast_vecs(), 0, "edge={edge} lane={lane}");
            for j in 0..4 {
                let e = v[j].exp();
                if e.is_nan() {
                    assert!(got[j].is_nan(), "edge={edge} lane={lane} j={j}: got={}", got[j]);
                } else {
                    assert_eq!(
                        got[j].to_bits(),
                        e.to_bits(),
                        "edge={edge} lane={lane} j={j}: got={} exp={e}",
                        got[j]
                    );
                }
            }
        }
    }
}

fn ref_gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_56_f64 * f64::from(x + 0.044_715 * x * x * x)).tanh() as f32)
}

#[test]
fn sse2_tanh_and_gelu_guard_large_inputs_across_lanes() {
    // Regression: unguarded tanh(±20.01/±45/±50) / gelu(±7.35/±10.1/±50) overflowed exp_approx_sse2.
    // Check ALL 4 lanes (including in-range 1.0, -1.0, 0.5) to kill fallback constant mutations (0.044715->0.04).
    for lane in 0..4usize {
        for &t_edge in &[20.01f32, -20.01, 20.05, -20.05, 45.0, -45.0, 50.0, -50.0] {
            let mut vt = [0.0f32, 1.0, -1.0, 0.5];
            vt[lane] = t_edge;
            let mut out_t = [SENTINEL; 4];
            reset_fast();
            // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
            unsafe {
                Sse2Backend::tanh(&vt, &mut out_t);
            }
            assert_eq!(tanh_fast_vecs(), 0, "tanh({t_edge}) lane={lane} must take fallback");
            for j in 0..4 {
                let exp = vt[j].tanh();
                assert!(
                    (out_t[j] - exp).abs() <= 1e-6,
                    "tanh({t_edge}) lane={lane} j={j}: got={} exp={exp}",
                    out_t[j]
                );
            }
        }
        for &g_edge in &[7.35f32, -7.35, 7.4, -7.4, 7.5, -7.5, 10.1, -10.1, 50.0, -50.0] {
            let mut vg = [0.0f32, 1.0, -1.0, 0.5];
            vg[lane] = g_edge;
            let mut out_g = [SENTINEL; 4];
            reset_fast();
            // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
            unsafe {
                Sse2Backend::gelu(&vg, &mut out_g);
            }
            assert_eq!(gelu_fast_vecs(), 0, "gelu({g_edge}) lane={lane} must take fallback");
            for j in 0..4 {
                let exp = ref_gelu(vg[j]);
                assert!(
                    (out_g[j] - exp).abs() <= 1e-5 * exp.abs().max(1.0),
                    "gelu({g_edge}) lane={lane} j={j}: got={} exp={exp}",
                    out_g[j]
                );
            }
        }
    }
}

#[test]
fn sse2_tanh_and_gelu_in_range_and_scalar_tails() {
    // All-in-range SIMD chunks AND scalar tails (len=1, 4, 5, 7) pin both fast path and tail 0.044_715.
    // gelu(±7.3) has two_inner=±39.41 (fast), gelu(±7.35) has ±40.06 (fallback), pinning ±40 within [39.41, 40.06].
    let in_range_t = [20.0f32, -20.0, 19.99, -19.99, -0.991, -1.187, 0.25];
    let in_range_g = [7.3f32, -7.3, 6.5, -6.5, 1.0, -1.0, 2.0];
    for &len in &[1usize, 4, 5, 7] {
        let mut out_t = vec![SENTINEL; len];
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::tanh(&in_range_t[..len], &mut out_t);
        }
        assert_eq!(tanh_fast_vecs(), len / 4, "tanh in-range len={len}");
        for j in 0..len {
            let exp = in_range_t[j].tanh();
            if j >= (len & !3) {
                assert!(
                    out_t[j].to_bits().abs_diff(exp.to_bits()) <= 1,
                    "tanh tail <=1 ULP len={len} j={j}: got={} ({:#010x}) exp={exp} ({:#010x})",
                    out_t[j],
                    out_t[j].to_bits(),
                    exp.to_bits()
                );
            } else {
                assert!((out_t[j] - exp).abs() <= 1e-5, "tanh len={len} j={j}");
            }
        }

        let mut out_g = vec![SENTINEL; len];
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::gelu(&in_range_g[..len], &mut out_g);
        }
        assert_eq!(gelu_fast_vecs(), len / 4, "gelu in-range len={len}");
        for j in 0..len {
            let exp = ref_gelu(in_range_g[j]);
            if j >= (len & !3) {
                assert!(
                    (out_g[j] - exp).abs() <= 1e-6 * exp.abs().max(1.0),
                    "gelu tail len={len} j={j}: got={} exp={exp}",
                    out_g[j]
                );
            } else {
                assert!(
                    (out_g[j] - exp).abs() <= 1e-5 * exp.abs().max(1.0),
                    "gelu len={len} j={j}"
                );
            }
        }
    }
    // Scalar tail of exp, tanh, & gelu with extreme |x| kills routing tails through unguarded SIMD approx.
    for &(tail_x, tanh_exp, gelu_exp) in &[(50.0f32, 1.0f32, 50.0f32), (-50.0f32, -1.0f32, -0.0f32)]
    {
        let v = [0.0f32, 1.0, -1.0, 0.5, tail_x];
        let (mut out_t, mut out_g) = ([SENTINEL; 5], [SENTINEL; 5]);
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::tanh(&v, &mut out_t);
            Sse2Backend::gelu(&v, &mut out_g);
        }
        assert_eq!(tanh_fast_vecs(), 1, "tanh tail {tail_x}");
        assert_eq!(out_t[4].to_bits(), tanh_exp.to_bits(), "tanh tail({tail_x})");
        assert_eq!(gelu_fast_vecs(), 1, "gelu tail {tail_x}");
        assert_eq!(out_g[4].to_bits(), gelu_exp.to_bits(), "gelu tail({tail_x})");
    }
    // Bit-exact exp(0) == 1.0 kills 1-ULP bump of the final 1.0 constant; exp(0.25) with r != 0
    // kills dropping or duplicating the final `p = p * r + 1.0` Horner step (O(r) delta).
    let mut zero_out = [SENTINEL; 4];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe { Sse2Backend::exp(&[0.0f32; 4], &mut zero_out) };
    assert_eq!(fast_vecs(), 1, "exp(0) fast");
    assert_eq!(zero_out.map(f32::to_bits), [1.0_f32.to_bits(); 4], "exp(0) lanes");

    let mut qtr_out = [SENTINEL; 4];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe { Sse2Backend::exp(&[0.25f32; 4], &mut qtr_out) };
    assert_eq!(fast_vecs(), 1, "exp(0.25) fast");
    assert_eq!(qtr_out.map(f32::to_bits), [0x3fa4_5af2u32; 4], "exp(0.25) 0-ULP bits");
    // Scalar tail of exp compared both to host tail_x.exp() and to pinned IEEE-754 bits (<=1 ULP).
    for &(tail_x, pinned_bits) in &[
        (87.0f32, 0x7e36_d809u32),
        (-87.0f32, 0x00b3_3687u32),
        (100.0f32, 0x7f80_0000u32),
        (-100.0f32, 0x0000_001bu32),
    ] {
        let v = [0.0f32, 1.0, -1.0, 0.5, tail_x];
        let mut out_e = [SENTINEL; 5];
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::exp(&v, &mut out_e);
        }
        assert_eq!(fast_vecs(), 1, "exp tail {tail_x}");
        assert_eq!(out_e[4].to_bits(), tail_x.exp().to_bits(), "exp tail({tail_x})");
        assert!(
            out_e[4].to_bits().abs_diff(pinned_bits) <= 1,
            "exp tail({tail_x}) pinned: got={:#010x} pinned={pinned_bits:#010x}",
            out_e[4].to_bits()
        );
    }
}

#[test]
fn sse2_tanh_and_gelu_non_saturated_simd_lanes_and_len6_len9() {
    // Non-saturated SIMD inputs in lanes 0..4 and 4..8 kill two_x->x, gelu num/den swap,
    // inner vs two_inner, and gelu 0.044_715/0.797_884_56 constants in the SIMD body.
    let vals = [0.5f32, 1.0, -1.0, 2.0, -0.5, 0.25, -2.0, 1.5, -0.991];
    for &len in &[4usize, 6, 9] {
        let mut out_t = vec![SENTINEL; len];
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::tanh(&vals[..len], &mut out_t);
        }
        assert_eq!(tanh_fast_vecs(), len / 4, "tanh nonsat len={len}");
        for j in 0..len {
            let exp = vals[j].tanh();
            assert!(
                out_t[j].to_bits().abs_diff(exp.to_bits()) <= 8,
                "tanh nonsat len={len} j={j}: got={} ({:#010x}) exp={exp} ({:#010x})",
                out_t[j],
                out_t[j].to_bits(),
                exp.to_bits()
            );
        }

        let mut out_g = vec![SENTINEL; len];
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::gelu(&vals[..len], &mut out_g);
        }
        assert_eq!(gelu_fast_vecs(), len / 4, "gelu nonsat len={len}");
        for j in 0..len {
            let exp = ref_gelu(vals[j]);
            assert!(
                (out_g[j] - exp).abs() <= 2e-7 * exp.abs().max(1.0),
                "gelu nonsat len={len} j={j}: got={} ({:#010x}) exp={exp} ({:#010x})",
                out_g[j],
                out_g[j].to_bits(),
                exp.to_bits()
            );
        }
    }
}

#[test]
fn sse2_tanh_and_gelu_tight_40_guard_boundaries() {
    // Tight guard pins on two_x (tanh: +-19.998 & +-19.999998 fast, +-20.000002 & +-20.001 fallback)
    // and two_inner (gelu: +-7.3451 -> +-39.997 fast, +-7.3455 -> +-40.002 fallback).
    let mut out = [SENTINEL; 4];
    let t_hi_in = f32::from_bits(20.0_f32.to_bits() - 1);
    let t_hi_out = f32::from_bits(20.0_f32.to_bits() + 1);
    for &(x_fast, x_fall) in &[
        (19.998f32, 20.001f32),
        (-19.998f32, -20.001f32),
        (t_hi_in, t_hi_out),
        (-t_hi_in, -t_hi_out),
    ] {
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe { Sse2Backend::tanh(&[x_fast; 4], &mut out) };
        assert_eq!(tanh_fast_vecs(), 1, "tanh fast {x_fast}");
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe { Sse2Backend::tanh(&[x_fall, 0.0, 0.0, 0.0], &mut out) };
        assert_eq!(tanh_fast_vecs(), 0, "tanh fall {x_fall}");
    }
    for &(x_fast, x_fall) in &[
        (7.3451f32, 7.3455f32),
        (-7.3451f32, -7.3455f32),
        (7.3453f32, 7.34535f32),
        (-7.3453f32, -7.34535f32),
    ] {
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe { Sse2Backend::gelu(&[x_fast; 4], &mut out) };
        assert_eq!(gelu_fast_vecs(), 1, "gelu fast {x_fast}");
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe { Sse2Backend::gelu(&[x_fall, 0.0, 0.0, 0.0], &mut out) };
        assert_eq!(gelu_fast_vecs(), 0, "gelu fall {x_fall}");
    }
}

#[test]
fn sse2_fast_lanes_not_overwritten_by_scalar_tail_loop() {
    // Kills mutating `for j in i..len` -> `for j in 0..len` in exp, gelu, and tanh:
    // each 4-lane SIMD fast-path output differs from the scalar tail formula by 1-16 ULPs,
    // so overwriting lanes 0..4 with the scalar tail breaks the pinned SIMD bit pattern.
    let (mut oe, mut og, mut ot) = ([SENTINEL; 4], [SENTINEL; 4], [SENTINEL; 4]);
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe {
        Sse2Backend::exp(&[-87.0f32; 4], &mut oe);
        Sse2Backend::gelu(&[-4.125_229_84f32, -3.676_060_91, -7.300_000_19, -2.0], &mut og);
        Sse2Backend::tanh(&[-0.991f32, 0.5, 0.25, 0.0], &mut ot);
    }
    assert_eq!(fast_vecs(), 1);
    assert_eq!(gelu_fast_vecs(), 1);
    assert_eq!(tanh_fast_vecs(), 1);
    assert_eq!(oe[0].to_bits(), 0x00b3_3686, "exp(-87) SIMD bits (scalar is 0x00b33687)");
    // 0-ULP gelu SIMD pins kill SQRT_2_PI +1ulp, COEFF +-1ulp, one -1ulp, and tail-loop overwrite.
    assert_eq!(og.map(f32::to_bits), [0xb820_5e4a, 0xb99d_ab26, 0x8000_0000, 0xbd39_f7b0]);
    // 0-ULP bit-exact tanh SIMD pins kill 1-ULP drift in both `one` (1.0) and `two` (2.0),
    // and lane 0 (0xbf41fe6b != scalar 0xbf41fe6c) kills tail-loop i..len -> 0..len overwrite.
    assert_eq!(ot.map(f32::to_bits), [0xbf41_fe6b, 0x3eec_9a9e, 0x3e7a_cbf4, 0x0000_0000]);
    assert_ne!(ot[0].to_bits(), (-0.991f32).tanh().to_bits(), "tanh(-0.991) SIMD != scalar");

    // Bit-exact gelu fallback (0.133, 0.07, 0.30) and scalar tail (0.17, 1.0, -1.0) kill
    // f32/f64 precision downgrades and literal constant drift on both paths.
    let (mut gf, mut gt) = ([SENTINEL; 4], [SENTINEL; 7]);
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe {
        Sse2Backend::gelu(&[50.0f32, 0.133, 0.07, 0.30], &mut gf);
        assert_eq!(gelu_fast_vecs(), 0, "gelu fallback");
        Sse2Backend::gelu(&[0.0f32, 0.0, 0.0, 0.0, 0.17, 1.0, -1.0], &mut gt);
        assert_eq!(gelu_fast_vecs(), 1, "gelu tail");
    }
    assert_eq!(gf[1].to_bits(), 0x3d96_9a10, "gelu fallback f64 const pin");
    assert_eq!(gf[2].to_bits(), 0x3d17_5c41, "gelu fallback 0.07 sqrt literal pin");
    assert_eq!(gf[3].to_bits(), 0x3e3d_d1e0, "gelu fallback 0.30 coeff literal pin");
    assert_eq!(gt[4].to_bits(), 0x3dc5_9417, "gelu tail f64::tanh pin");
    assert_eq!(gt[5].to_bits(), 0x3f57_585c, "gelu tail 1.0 coeff literal pin");
    assert_eq!(gt[6].to_bits(), 0xbe22_9e90, "gelu tail -1.0 sqrt literal pin");
}

#[test]
fn sse2_exp_0ulp_constant_witnesses() {
    // 0-ULP bit-exact exp SIMD pins across 16 witnesses kill +-1 ULP drift in LOG2_E,
    // SSE2_LN2_LO, and SSE2_EXP_POLY[1..=5] on the live SIMD path.
    let xs: [f32; 16] = [
        -16.288_957_6,
        -23.220_430_4,
        69.322_876,
        -84.842_277_5,
        17.641_017_9,
        35.632_888_8,
        48.961_471_6,
        -8.405_243_87,
        84.867_095_9,
        -30.853_450_8,
        -24.586_517_3,
        13.965_734_5,
        f32::from_bits(0x42ad_4b61), // LN2_LO +1ulp
        f32::from_bits(0xc2ab_e6a6), // LN2_LO -1ulp
        f32::from_bits(0x42ac_a1ca), // POLY[1] +1ulp
        0.0,
    ];
    let expected: [u32; 16] = [
        0x33b5_0503,
        0x2eb5_04f4,
        0x7181_0c6a,
        0x0241_ce41,
        0x4c2e_ed4f,
        0x5929_c3bd,
        0x62c6_fa9f,
        0x396a_8ea9,
        0x7cad_5347,
        0x2933_8141,
        0x2db8_b6ec,
        0x498d_db73,
        0x7e00_7da4,
        0x017f_f09d,
        0x7db8_85e5,
        0x3f80_0000,
    ];
    let mut got = [SENTINEL; 16];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe { Sse2Backend::exp(&xs, &mut got) };
    assert_eq!(fast_vecs(), 4);
    assert_eq!(got.map(f32::to_bits), expected);
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_exp_panics_when_result_too_short() {
    let a = [0.5f32; 4];
    let mut out = [0.0f32; 3];
    // SAFETY: SSE2 is baseline on x86_64.
    unsafe {
        Sse2Backend::exp(&a, &mut out);
    }
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_gelu_panics_when_result_too_short() {
    let a = [0.5f32; 4];
    let mut out = [0.0f32; 3];
    // SAFETY: SSE2 is baseline on x86_64.
    unsafe {
        Sse2Backend::gelu(&a, &mut out);
    }
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_tanh_panics_when_result_too_short() {
    let a = [0.5f32; 4];
    let mut out = [0.0f32; 3];
    // SAFETY: SSE2 is baseline on x86_64.
    unsafe {
        Sse2Backend::tanh(&a, &mut out);
    }
}
