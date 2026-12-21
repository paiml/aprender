use super::{Avx2Backend, AVX2_COS_POLY, AVX2_PIO2, AVX2_SIN_POLY, SINCOS_FAST_VECS};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

const SENTINEL: f32 = -999.0;

fn reset_fast() {
    SINCOS_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    SINCOS_FAST_VECS.with(core::cell::Cell::get)
}

#[test]
fn avx2_sin_cos_constants_pinned_exact() {
    assert_eq!(AVX2_PIO2.map(f32::to_bits), [0x3fc9_0000, 0x39fd_a800, 0x3288_85a3]);
    let sin_exp: [f32; 4] = [1.0 / 362_880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0];
    let cos_exp: [f32; 4] = [1.0 / 40_320.0, -1.0 / 720.0, 1.0 / 24.0, -0.5];
    assert_eq!(AVX2_SIN_POLY.map(f32::to_bits), sin_exp.map(f32::to_bits));
    assert_eq!(AVX2_COS_POLY.map(f32::to_bits), cos_exp.map(f32::to_bits));
}

#[test]
fn avx2_sin_and_cos_match_scalar_across_lengths_and_tails() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let base: [f32; 16] = [
        -1024.0,
        -100.5,
        -6.283_185_5,
        -3.141_592_7,
        -1.570_796_4,
        -0.7,
        -0.0,
        0.0,
        0.25,
        0.7,
        1.570_796_4,
        2.2,
        3.8,
        5.4,
        100.5,
        1024.0,
    ];
    for &len in &[0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 32, 64] {
        let a: Vec<f32> = (0..len).map(|i| base[i % base.len()]).collect();
        let (mut gs, mut es) = (vec![SENTINEL; len], vec![0.0f32; len]);
        let (mut gc, mut ec) = (vec![SENTINEL; len], vec![0.0f32; len]);
        // SAFETY: AVX2 verified above and slice lengths match.
        unsafe {
            reset_fast();
            Avx2Backend::sin(&a, &mut gs);
            assert_eq!(fast_vecs(), len / 8, "sin len={len}");
            ScalarBackend::sin(&a, &mut es);

            reset_fast();
            Avx2Backend::cos(&a, &mut gc);
            assert_eq!(fast_vecs(), len / 8, "cos len={len}");
            ScalarBackend::cos(&a, &mut ec);
        }
        for j in 0..len {
            assert!((gs[j] - es[j]).abs() <= 2e-7, "sin len={len} j={j} x={}", a[j]);
            assert!((gc[j] - ec[j]).abs() <= 2e-7, "cos len={len} j={j} x={}", a[j]);
        }
    }
}

#[test]
fn avx2_sin_and_cos_bit_exact_quadrants_signed_zero_and_range() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // All 4 quadrants (0, 1, 2, 3) + high-range +-100.5/+-1024.0 in one 8-lane vector.
    let v8 = [0.7f32, 2.2, 3.8, 5.4, 100.5, -100.5, 1024.0, -1024.0];
    let z8 = [
        -0.0f32,
        0.0,
        std::f32::consts::FRAC_PI_2,
        std::f32::consts::PI,
        f32::from_bits(0x407b_53d2),
        f32::from_bits(0x407b_53d3),
        -f32::from_bits(0x407b_53d2),
        -f32::from_bits(0x407b_53d3),
    ];
    let (mut sv, mut cv, mut sz, mut cz) =
        ([SENTINEL; 8], [SENTINEL; 8], [SENTINEL; 8], [SENTINEL; 8]);
    // SAFETY: AVX2 verified above and slice lengths match.
    unsafe {
        reset_fast();
        Avx2Backend::sin(&v8, &mut sv);
        Avx2Backend::cos(&v8, &mut cv);
        Avx2Backend::sin(&z8, &mut sz);
        Avx2Backend::cos(&z8, &mut cz);
    }
    assert_eq!(fast_vecs(), 4);
    assert_eq!(
        sv.map(f32::to_bits),
        [
            0x3f24_eb73,
            0x3f4e_f99e,
            0xbf1c_a2b7,
            0xbf45_d3e4,
            0xbcfd_9fc2,
            0x3cfd_9fc2,
            0xbe22_5693,
            0x3e22_5693,
        ]
    );
    assert_eq!(
        cv.map(f32::to_bits),
        [
            0x3f43_ccb3,
            0xbf16_a803,
            0xbf4a_7cdd,
            0x3f22_7b3d,
            0x3f7f_e095,
            0x3f7f_e095,
            0x3f7c_c335,
            0x3f7c_c335,
        ]
    );
    assert_eq!(sz[0].to_bits(), 0x8000_0000, "sin(-0.0) == -0.0");
    assert_eq!(sz[1].to_bits(), 0x0000_0000, "sin(+0.0) == +0.0");
    assert_eq!(sz[2].to_bits(), 0x3f80_0000, "sin(pi/2) == 1.0");
    assert_eq!(cz[0].to_bits(), 0x3f80_0000, "cos(-0.0) == 1.0");
    assert_eq!(cz[1].to_bits(), 0x3f80_0000, "cos(+0.0) == 1.0");
    assert_eq!(cz[3].to_bits(), 0xbf80_0000, "cos(pi) == -1.0");
    // Quadrant-boundary inputs around 2.5*(pi/2) kill +-1 ULP drift of FRAC_2_PI (2/pi).
    assert_eq!(
        cz[4..8].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        vec![0xbf35_04f2, 0xbf35_04ee, 0xbf35_04f2, 0xbf35_04ee]
    );
}

#[test]
fn avx2_sin_and_cos_1ulp_guard_edges_specials_and_single_lane_masks() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let hi_next = f32::from_bits(1024.0_f32.to_bits() + 1);
    let lo_next = f32::from_bits((-1024.0_f32).to_bits() + 1);
    for &edge in &[hi_next, lo_next, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for lane in 0..8usize {
            let mut v = [0.0f32, 0.7, -0.7, 1.0, 2.2, -2.2, 1024.0, -1024.0];
            v[lane] = edge;
            let (mut gs, mut es, mut gc, mut ec) =
                ([SENTINEL; 8], [0.0f32; 8], [SENTINEL; 8], [0.0f32; 8]);
            // SAFETY: AVX2 verified above and slice lengths match.
            unsafe {
                reset_fast();
                Avx2Backend::sin(&v, &mut gs);
                assert_eq!(fast_vecs(), 0, "sin edge={edge:?} lane={lane}");
                ScalarBackend::sin(&v, &mut es);
                reset_fast();
                Avx2Backend::cos(&v, &mut gc);
                assert_eq!(fast_vecs(), 0, "cos edge={edge:?} lane={lane}");
                ScalarBackend::cos(&v, &mut ec);
            }
            for j in 0..8 {
                if es[j].is_nan() {
                    assert!(gs[j].is_nan() && gc[j].is_nan());
                } else {
                    assert_eq!(gs[j].to_bits(), es[j].to_bits());
                    assert_eq!(gc[j].to_bits(), ec[j].to_bits());
                }
            }
        }
    }
}

#[test]
fn avx2_sin_and_cos_oversized_result_and_short_result_panics() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let a = [0.0f32, 0.7, 2.2, 3.8, 5.4, 100.5, -100.5, 1024.0, 0.0];
    let (mut gs, mut gc) = ([SENTINEL; 12], [SENTINEL; 12]);
    // SAFETY: AVX2 verified above and result.len() >= a.len().
    unsafe {
        reset_fast();
        Avx2Backend::sin(&a, &mut gs);
        assert_eq!(fast_vecs(), 1);
        reset_fast();
        Avx2Backend::cos(&a, &mut gc);
        assert_eq!(fast_vecs(), 1);
    }
    assert_eq!(&gs[9..], &[SENTINEL; 3]);
    assert_eq!(&gc[9..], &[SENTINEL; 3]);

    let sin_panic = std::panic::catch_unwind(|| {
        let mut out = [0.0f32; 8];
        // SAFETY: AVX2 verified above; triggers length assertion before pointer access.
        unsafe { Avx2Backend::sin(&a, &mut out) };
    });
    assert!(sin_panic.is_err(), "sin must panic on short result slice");

    let cos_panic = std::panic::catch_unwind(|| {
        let mut out = [0.0f32; 8];
        // SAFETY: AVX2 verified above; triggers length assertion before pointer access.
        unsafe { Avx2Backend::cos(&a, &mut out) };
    });
    assert!(cos_panic.is_err(), "cos must panic on short result slice");
}
