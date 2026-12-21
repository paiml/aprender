use super::{Sse2Backend, LOG_FAST_VECS, SSE2_LN_MANT_BASE, SSE2_LN_MANT_OFFSET, SSE2_LN_POLY};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

const SENTINEL: f32 = -999.0;

fn reset_fast() {
    LOG_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    LOG_FAST_VECS.with(core::cell::Cell::get)
}

fn assert_bits_eq(got: &[f32], exp: &[f32], label: &str) {
    assert_eq!(got.len(), exp.len(), "{label} len");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{label} lane {i}: expected NaN, got {g}");
        } else {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "{label} lane {i}: got={g} ({:#010x}) exp={e} ({:#010x})",
                g.to_bits(),
                e.to_bits()
            );
        }
    }
}

#[test]
fn sse2_log_constants_pinned_exact() {
    let expected: [f32; 5] = [1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0];
    for (i, (&g, &e)) in SSE2_LN_POLY.iter().zip(expected.iter()).enumerate() {
        assert_eq!(g.to_bits(), e.to_bits(), "SSE2_LN_POLY[{i}]");
    }
    assert_eq!(SSE2_LN_MANT_OFFSET, 0x004a_fb0d);
    assert_eq!(SSE2_LN_MANT_BASE, 0x3f35_04f3);
}

#[test]
fn sse2_ln_log2_log10_match_scalar_across_lengths_and_tails() {
    let base: [f32; 16] = [
        f32::MIN_POSITIVE,
        1e-20,
        0.5,
        0.707_106_77,
        0.707_106_8,
        0.99,
        1.0,
        1.01,
        1.414_213_5,
        std::f32::consts::E,
        10.0,
        100.0,
        1024.0,
        1e10,
        1e30,
        f32::MAX,
    ];
    for &len in &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 64] {
        let a: Vec<f32> = (0..len).map(|i| base[i % base.len()]).collect();

        let (mut got_ln, mut exp_ln) = (vec![SENTINEL; len], vec![0.0f32; len]);
        let (mut got_l2, mut exp_l2) = (vec![SENTINEL; len], vec![0.0f32; len]);
        let (mut got_l10, mut exp_l10) = (vec![SENTINEL; len], vec![0.0f32; len]);
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            reset_fast();
            Sse2Backend::ln(&a, &mut got_ln);
            assert_eq!(fast_vecs(), len / 4, "ln len={len}");
            ScalarBackend::ln(&a, &mut exp_ln);

            reset_fast();
            Sse2Backend::log2(&a, &mut got_l2);
            assert_eq!(fast_vecs(), len / 4, "log2 len={len}");
            ScalarBackend::log2(&a, &mut exp_l2);

            reset_fast();
            Sse2Backend::log10(&a, &mut got_l10);
            assert_eq!(fast_vecs(), len / 4, "log10 len={len}");
            ScalarBackend::log10(&a, &mut exp_l10);
        }
        for j in 0..len {
            let r_ln = (got_ln[j] - exp_ln[j]).abs() / exp_ln[j].abs().max(1.0);
            let r_l2 = (got_l2[j] - exp_l2[j]).abs() / exp_l2[j].abs().max(1.0);
            let r_l10 = (got_l10[j] - exp_l10[j]).abs() / exp_l10[j].abs().max(1.0);
            assert!(
                r_ln <= 2e-7,
                "ln len={len} j={j} x={}: got={} exp={}",
                a[j],
                got_ln[j],
                exp_ln[j]
            );
            assert!(
                r_l2 <= 2e-7,
                "log2 len={len} j={j} x={}: got={} exp={}",
                a[j],
                got_l2[j],
                exp_l2[j]
            );
            assert!(
                r_l10 <= 2e-7,
                "log10 len={len} j={j} x={}: got={} exp={}",
                a[j],
                got_l10[j],
                exp_l10[j]
            );
        }
    }
}

#[test]
fn sse2_log_exact_literals_powers_of_two_and_unit() {
    // x = 1.0 -> 0.0 bit-exact across all three; powers of two -> exact integer for log2.
    let ones = [1.0f32; 4];
    let (mut o_ln, mut o_l2, mut o_l10) = ([SENTINEL; 4], [SENTINEL; 4], [SENTINEL; 4]);
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe {
        reset_fast();
        Sse2Backend::ln(&ones, &mut o_ln);
        assert_eq!(fast_vecs(), 1);
        reset_fast();
        Sse2Backend::log2(&ones, &mut o_l2);
        assert_eq!(fast_vecs(), 1);
        reset_fast();
        Sse2Backend::log10(&ones, &mut o_l10);
        assert_eq!(fast_vecs(), 1);
    }
    assert_bits_eq(&o_ln, &[0.0; 4], "ln(1)");
    assert_bits_eq(&o_l2, &[0.0; 4], "log2(1)");
    assert_bits_eq(&o_l10, &[0.0; 4], "log10(1)");

    let pow2 = [f32::MIN_POSITIVE, 0.25f32, 8.0, 1024.0];
    let mut got_p2 = [SENTINEL; 4];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe { Sse2Backend::log2(&pow2, &mut got_p2) };
    assert_eq!(fast_vecs(), 1);
    assert_bits_eq(&got_p2, &[-126.0, -2.0, 3.0, 10.0], "log2(pow2)");
}

#[test]
fn sse2_log_tight_ulp_pins_kill_poly_and_scale_drift() {
    // Extreme |t| = 0.1716 (1/sqrt(2) and 1-ULP below sqrt(2)) + large exponents (1024, 1e30) +
    // poly_scale 1-ULP witnesses (0x3f00_b93f for LOG2_E, 0x3f11_1305 & 0x3f01_f09e for LOG10_E):
    // 0-ULP bit-exact pins (each <= 1 ULP of f64 reference) kill dropping 1/9 t^8 and any 1-ULP
    // drift in exp_scale / poly_scale across all 3 bases.
    let x1 = [0.707_106_77f32, f32::from_bits(0x3fb5_04f2), 1024.0, 1e30];
    let (mut o_ln, mut o_l2, mut o_l10) = ([SENTINEL; 4], [SENTINEL; 4], [SENTINEL; 4]);
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe {
        reset_fast();
        Sse2Backend::ln(&x1, &mut o_ln);
        assert_eq!(fast_vecs(), 1);
        reset_fast();
        Sse2Backend::log2(&x1, &mut o_l2);
        assert_eq!(fast_vecs(), 1);
        reset_fast();
        Sse2Backend::log10(&x1, &mut o_l10);
        assert_eq!(fast_vecs(), 1);
    }
    assert_eq!(o_ln.map(f32::to_bits), [0xbeb1_7219, 0x3eb1_7215, 0x40dd_ce9e, 0x428a_27b5]);
    assert_eq!(o_l2.map(f32::to_bits), [0xbf00_0001, 0x3eff_fffb, 0x4120_0000, 0x42c7_50d1]);
    assert_eq!(o_l10.map(f32::to_bits), [0xbe1a_209c, 0x3e1a_2098, 0x4040_a8c2, 0x41f0_0001]);
    for j in 0..4 {
        let xd = f64::from(x1[j]);
        assert!(o_ln[j].to_bits().abs_diff((xd.ln() as f32).to_bits()) <= 1);
        assert!(o_l2[j].to_bits().abs_diff((xd.log2() as f32).to_bits()) <= 1);
        assert!(o_l10[j].to_bits().abs_diff((xd.log10() as f32).to_bits()) <= 1);
    }

    let x2 = [
        f32::from_bits(0x3f00_b93f),
        f32::from_bits(0x3f11_1305),
        f32::from_bits(0x3f01_f09e),
        1.0,
    ];
    let (mut p_l2, mut p_l10) = ([SENTINEL; 4], [SENTINEL; 4]);
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe {
        reset_fast();
        Sse2Backend::log2(&x2, &mut p_l2);
        assert_eq!(fast_vecs(), 1);
        reset_fast();
        Sse2Backend::log10(&x2, &mut p_l10);
        assert_eq!(fast_vecs(), 1);
    }
    assert_eq!(p_l2.map(f32::to_bits), [0xbf7d_eaff, 0xbf51_c10b, 0xbf7a_71d1, 0x0000_0000]);
    assert_eq!(p_l10.map(f32::to_bits), [0xbe98_dfb5, 0xbe7c_91b0, 0xbe96_c85d, 0x0000_0000]);
}

#[test]
fn sse2_log_fallback_specials_and_subnormal_across_lanes() {
    // 1-ULP below f32::MIN_POSITIVE (largest subnormal) + 0, -0, -1, +Inf (1-ULP above f32::MAX),
    // -Inf, NaN placed at every lane 0..4 must fall back (fast_vecs == 0).
    let max_subnormal = f32::from_bits(f32::MIN_POSITIVE.to_bits() - 1);
    let edges = [max_subnormal, 0.0f32, -0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    for &edge in &edges {
        for lane in 0..4usize {
            let mut v = [1.0f32, 2.0, 10.0, 0.5];
            v[lane] = edge;
            let (mut gln, mut eln) = ([SENTINEL; 4], [0.0f32; 4]);
            let (mut gl2, mut el2) = ([SENTINEL; 4], [0.0f32; 4]);
            let (mut gl10, mut el10) = ([SENTINEL; 4], [0.0f32; 4]);
            // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
            unsafe {
                reset_fast();
                Sse2Backend::ln(&v, &mut gln);
                assert_eq!(fast_vecs(), 0, "ln edge={edge:?} lane={lane}");
                ScalarBackend::ln(&v, &mut eln);

                reset_fast();
                Sse2Backend::log2(&v, &mut gl2);
                assert_eq!(fast_vecs(), 0, "log2 edge={edge:?} lane={lane}");
                ScalarBackend::log2(&v, &mut el2);

                reset_fast();
                Sse2Backend::log10(&v, &mut gl10);
                assert_eq!(fast_vecs(), 0, "log10 edge={edge:?} lane={lane}");
                ScalarBackend::log10(&v, &mut el10);
            }
            assert_bits_eq(&gln, &eln, &format!("ln edge={edge:?} lane={lane}"));
            assert_bits_eq(&gl2, &el2, &format!("log2 edge={edge:?} lane={lane}"));
            assert_bits_eq(&gl10, &el10, &format!("log10 edge={edge:?} lane={lane}"));
        }
    }
}

#[test]
fn sse2_log_all_15_non_full_masks() {
    let max_subnormal = f32::from_bits(f32::MIN_POSITIVE.to_bits() - 1);
    for mask in 0u8..15u8 {
        let mut v = [0.0f32; 4];
        for lane in 0..4usize {
            v[lane] = if (mask >> lane) & 1 == 1 {
                if lane % 2 == 0 {
                    f32::MIN_POSITIVE
                } else {
                    f32::MAX
                }
            } else if lane % 2 == 0 {
                max_subnormal
            } else {
                f32::INFINITY
            };
        }
        let (mut got, mut exp) = ([SENTINEL; 4], [0.0f32; 4]);
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::ln(&v, &mut got);
            ScalarBackend::ln(&v, &mut exp);
        }
        assert_eq!(fast_vecs(), 0, "mask={mask:#04x}");
        assert_bits_eq(&got, &exp, &format!("mask={mask:#04x}"));
    }
}

#[test]
fn sse2_log_oversized_result_leaves_tail_untouched() {
    let a = [1.0f32, 2.0, 4.0, 8.0, 16.0];
    let mut got = [SENTINEL; 8];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and result.len() >= a.len().
    unsafe { Sse2Backend::log2(&a, &mut got) };
    assert_eq!(fast_vecs(), 1);
    assert_bits_eq(&got[..5], &[0.0, 1.0, 2.0, 3.0, 4.0], "oversized_prefix");
    assert_bits_eq(&got[5..], &[SENTINEL; 3], "oversized_tail");
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_ln_panics_when_result_too_short() {
    let a = [1.0f32; 5];
    let mut out = [0.0f32; 4];
    // SAFETY: triggers length assertion before pointer access.
    unsafe { Sse2Backend::ln(&a, &mut out) };
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_log2_panics_when_result_too_short() {
    let a = [1.0f32; 5];
    let mut out = [0.0f32; 4];
    // SAFETY: triggers length assertion before pointer access.
    unsafe { Sse2Backend::log2(&a, &mut out) };
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_log10_panics_when_result_too_short() {
    let a = [1.0f32; 5];
    let mut out = [0.0f32; 4];
    // SAFETY: triggers length assertion before pointer access.
    unsafe { Sse2Backend::log10(&a, &mut out) };
}
