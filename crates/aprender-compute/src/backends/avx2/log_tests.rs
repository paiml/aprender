use super::{Avx2Backend, AVX2_LN_MANT_BASE, AVX2_LN_MANT_OFFSET, AVX2_LN_POLY, LOG_FAST_VECS};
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
fn avx2_log_constants_pinned_exact() {
    let expected: [f32; 5] = [1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0];
    for (i, (&g, &e)) in AVX2_LN_POLY.iter().zip(expected.iter()).enumerate() {
        assert_eq!(g.to_bits(), e.to_bits(), "AVX2_LN_POLY[{i}]");
    }
    assert_eq!(AVX2_LN_MANT_OFFSET, 0x004a_fb0d);
    assert_eq!(AVX2_LN_MANT_BASE, 0x3f35_04f3);
}

#[test]
fn avx2_ln_log2_log10_match_scalar_across_lengths_and_tails() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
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
    for &len in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 25, 64] {
        let a: Vec<f32> = (0..len).map(|i| base[i % base.len()]).collect();
        let (mut got_ln, mut exp_ln) = (vec![SENTINEL; len], vec![0.0f32; len]);
        let (mut got_l2, mut exp_l2) = (vec![SENTINEL; len], vec![0.0f32; len]);
        let (mut got_l10, mut exp_l10) = (vec![SENTINEL; len], vec![0.0f32; len]);
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            reset_fast();
            Avx2Backend::ln(&a, &mut got_ln);
            assert_eq!(fast_vecs(), len / 8, "ln len={len}");
            ScalarBackend::ln(&a, &mut exp_ln);

            reset_fast();
            Avx2Backend::log2(&a, &mut got_l2);
            assert_eq!(fast_vecs(), len / 8, "log2 len={len}");
            ScalarBackend::log2(&a, &mut exp_l2);

            reset_fast();
            Avx2Backend::log10(&a, &mut got_l10);
            assert_eq!(fast_vecs(), len / 8, "log10 len={len}");
            ScalarBackend::log10(&a, &mut exp_l10);
        }
        for j in 0..len {
            let r_ln = (got_ln[j] - exp_ln[j]).abs() / exp_ln[j].abs().max(1.0);
            let r_l2 = (got_l2[j] - exp_l2[j]).abs() / exp_l2[j].abs().max(1.0);
            let r_l10 = (got_l10[j] - exp_l10[j]).abs() / exp_l10[j].abs().max(1.0);
            assert!(r_ln <= 2e-7, "ln len={len} j={j}: got={} exp={}", got_ln[j], exp_ln[j]);
            assert!(r_l2 <= 2e-7, "log2 len={len} j={j}: got={} exp={}", got_l2[j], exp_l2[j]);
            assert!(r_l10 <= 2e-7, "log10 len={len} j={j}: got={} exp={}", got_l10[j], exp_l10[j]);
        }
    }
}

#[test]
fn avx2_log_exact_literals_powers_of_two_and_unit() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let ones = [1.0f32; 8];
    let (mut o_ln, mut o_l2, mut o_l10) = ([SENTINEL; 8], [SENTINEL; 8], [SENTINEL; 8]);
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe {
        reset_fast();
        Avx2Backend::ln(&ones, &mut o_ln);
        assert_eq!(fast_vecs(), 1);
        reset_fast();
        Avx2Backend::log2(&ones, &mut o_l2);
        assert_eq!(fast_vecs(), 1);
        reset_fast();
        Avx2Backend::log10(&ones, &mut o_l10);
        assert_eq!(fast_vecs(), 1);
    }
    assert_bits_eq(&o_ln, &[0.0; 8], "ln(1)");
    assert_bits_eq(&o_l2, &[0.0; 8], "log2(1)");
    assert_bits_eq(&o_l10, &[0.0; 8], "log10(1)");

    let pow2 = [f32::MIN_POSITIVE, 0.25f32, 0.5, 1.0, 2.0, 8.0, 1024.0, 65536.0];
    let mut got_p2 = [SENTINEL; 8];
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe { Avx2Backend::log2(&pow2, &mut got_p2) };
    assert_eq!(fast_vecs(), 1);
    assert_bits_eq(&got_p2, &[-126.0, -2.0, -1.0, 0.0, 1.0, 3.0, 10.0, 16.0], "log2(pow2)");
}

#[test]
fn avx2_log_tight_ulp_pins_kill_scale_and_poly3_drift() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // 0-ULP bit-exact pins killing 1-ULP drift in exp_scale/poly_scale (LN_2, LOG2_E, LOG10_2,
    // LOG10_E), MANT_OFFSET/MANT_BASE, and AVX2_LN_POLY[3..=4]; AVX2_LN_POLY[0..=2] are pinned
    // directly in avx2_log_constants_pinned_exact (their +-1 ULP deltas are sub-ULP in f32).
    let x = [
        0.707_106_77f32,
        f32::from_bits(0x3fb5_04f2),
        1024.0,
        1e30,
        f32::from_bits(0x3f00_b93f),
        f32::from_bits(0x3f11_1305),
        f32::from_bits(0x3f01_f09e),
        1.0,
    ];
    let (mut o_ln, mut o_l2, mut o_l10) = ([SENTINEL; 8], [SENTINEL; 8], [SENTINEL; 8]);
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe {
        reset_fast();
        Avx2Backend::ln(&x, &mut o_ln);
        assert_eq!(fast_vecs(), 1);
        reset_fast();
        Avx2Backend::log2(&x, &mut o_l2);
        assert_eq!(fast_vecs(), 1);
        reset_fast();
        Avx2Backend::log10(&x, &mut o_l10);
        assert_eq!(fast_vecs(), 1);
    }
    assert_eq!(
        o_ln[..4].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0xbeb1_7219, 0x3eb1_7215, 0x40dd_ce9e, 0x428a_27b5]
    );
    assert_eq!(
        o_l2.map(f32::to_bits),
        [
            0xbf00_0001,
            0x3eff_fffb,
            0x4120_0000,
            0x42c7_50d1,
            0xbf7d_eaff,
            0xbf51_c10b,
            0xbf7a_71d1,
            0x0000_0000,
        ]
    );
    assert_eq!(
        o_l10.map(f32::to_bits),
        [
            0xbe1a_209c,
            0x3e1a_2098,
            0x4040_a8c2,
            0x41f0_0001,
            0xbe98_dfb5,
            0xbe7c_91b0,
            0xbe96_c85d,
            0x0000_0000,
        ]
    );

    // Exact 0-ULP witnesses for AVX2_LN_POLY[3] (1/3 +1 ULP and -1 ULP):
    let p3_in = [
        f32::from_bits(0x3f35_0540), // poly[3]+1 -> 0xbeb1_713f (head: 0xbeb1_713e)
        f32::from_bits(0x3f35_07f0), // poly[3]-1 -> 0xbeb1_69a4 (head: 0xbeb1_69a5)
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
    ];
    let mut p3_out = [SENTINEL; 8];
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe { Avx2Backend::ln(&p3_in, &mut p3_out) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(p3_out[0].to_bits(), 0xbeb1_713e);
    assert_eq!(p3_out[1].to_bits(), 0xbeb1_69a5);
}

#[test]
fn avx2_log_fallback_specials_and_subnormal_across_lanes() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let max_subnormal = f32::from_bits(f32::MIN_POSITIVE.to_bits() - 1);
    let edges = [max_subnormal, 0.0f32, -0.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    for &edge in &edges {
        for lane in 0..8usize {
            let mut v = [1.0f32, 2.0, 10.0, 0.5, 3.0, 4.0, 5.0, 8.0];
            v[lane] = edge;
            let (mut gln, mut eln) = ([SENTINEL; 8], [0.0f32; 8]);
            let (mut gl2, mut el2) = ([SENTINEL; 8], [0.0f32; 8]);
            let (mut gl10, mut el10) = ([SENTINEL; 8], [0.0f32; 8]);
            // SAFETY: AVX2 support verified above and slice lengths match.
            unsafe {
                reset_fast();
                Avx2Backend::ln(&v, &mut gln);
                assert_eq!(fast_vecs(), 0, "ln edge={edge:?} lane={lane}");
                ScalarBackend::ln(&v, &mut eln);

                reset_fast();
                Avx2Backend::log2(&v, &mut gl2);
                assert_eq!(fast_vecs(), 0, "log2 edge={edge:?} lane={lane}");
                ScalarBackend::log2(&v, &mut el2);

                reset_fast();
                Avx2Backend::log10(&v, &mut gl10);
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
fn avx2_log_all_255_non_full_masks() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let max_subnormal = f32::from_bits(f32::MIN_POSITIVE.to_bits() - 1);
    for mask in 0u8..255u8 {
        let mut v = [0.0f32; 8];
        for lane in 0..8usize {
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
        let (mut got, mut exp) = ([SENTINEL; 8], [0.0f32; 8]);
        reset_fast();
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            Avx2Backend::ln(&v, &mut got);
            ScalarBackend::ln(&v, &mut exp);
        }
        assert_eq!(fast_vecs(), 0, "mask={mask:#010b}");
        assert_bits_eq(&got, &exp, &format!("mask={mask:#010b}"));
    }
}

#[test]
fn avx2_log_oversized_result_leaves_tail_untouched() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let a = [1.0f32, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0];
    let mut got = [SENTINEL; 16];
    reset_fast();
    // SAFETY: AVX2 support verified above and result.len() >= a.len().
    unsafe { Avx2Backend::log2(&a, &mut got) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(got[8].to_bits(), 8.0_f32.to_bits());
    assert_eq!(&got[9..], &[SENTINEL; 7]);
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn avx2_log_panics_when_result_too_short() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let a = [1.0f32; 9];
    let mut out = [0.0f32; 8];
    // SAFETY: triggers length assertion before any pointer access.
    unsafe { Avx2Backend::ln(&a, &mut out) };
}
