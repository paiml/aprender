use super::{Sse2Backend, SINCOS_FAST_VECS, SSE2_COS_POLY, SSE2_PIO2, SSE2_SIN_POLY};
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
fn sse2_sin_cos_constants_pinned_exact() {
    assert_eq!(SSE2_PIO2.map(f32::to_bits), [0x3fc9_0000, 0x39fd_a800, 0x3288_85a3]);
    let sin_exp: [f32; 4] = [1.0 / 362_880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0];
    let cos_exp: [f32; 4] = [1.0 / 40_320.0, -1.0 / 720.0, 1.0 / 24.0, -0.5];
    assert_eq!(SSE2_SIN_POLY.map(f32::to_bits), sin_exp.map(f32::to_bits));
    assert_eq!(SSE2_COS_POLY.map(f32::to_bits), cos_exp.map(f32::to_bits));
}

#[test]
fn sse2_sin_and_cos_match_scalar_across_lengths_and_tails() {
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
    for &len in &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 64] {
        let a: Vec<f32> = (0..len).map(|i| base[i % base.len()]).collect();
        let (mut gs, mut es) = (vec![SENTINEL; len], vec![0.0f32; len]);
        let (mut gc, mut ec) = (vec![SENTINEL; len], vec![0.0f32; len]);
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            reset_fast();
            Sse2Backend::sin(&a, &mut gs);
            assert_eq!(fast_vecs(), len / 4, "sin len={len}");
            ScalarBackend::sin(&a, &mut es);

            reset_fast();
            Sse2Backend::cos(&a, &mut gc);
            assert_eq!(fast_vecs(), len / 4, "cos len={len}");
            ScalarBackend::cos(&a, &mut ec);
        }
        for j in 0..len {
            assert!((gs[j] - es[j]).abs() <= 2e-7, "sin len={len} j={j} x={}", a[j]);
            assert!((gc[j] - ec[j]).abs() <= 2e-7, "cos len={len} j={j} x={}", a[j]);
        }
    }
}

#[test]
fn sse2_sin_and_cos_bit_exact_quadrants_signed_zero_and_range() {
    // All 4 quadrants (0, 1, 2, 3) + high-range +-100.5/+-1024 + exact sin(-0.0) == -0.0 & cos(0) == 1.0.
    let q4 = [0.7f32, 2.2, 3.8, 5.4];
    let hi = [100.5f32, -100.5, 1024.0, -1024.0];
    let z = [-0.0f32, 0.0, std::f32::consts::FRAC_PI_2, std::f32::consts::PI];
    let (mut sq, mut cq, mut sh, mut ch, mut sz, mut cz) =
        ([SENTINEL; 4], [SENTINEL; 4], [SENTINEL; 4], [SENTINEL; 4], [SENTINEL; 4], [SENTINEL; 4]);
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe {
        reset_fast();
        Sse2Backend::sin(&q4, &mut sq);
        Sse2Backend::cos(&q4, &mut cq);
        Sse2Backend::sin(&hi, &mut sh);
        Sse2Backend::cos(&hi, &mut ch);
        Sse2Backend::sin(&z, &mut sz);
        Sse2Backend::cos(&z, &mut cz);
    }
    assert_eq!(fast_vecs(), 6);
    assert_eq!(sq.map(f32::to_bits), [0x3f24_eb73, 0x3f4e_f99e, 0xbf1c_a2b7, 0xbf45_d3e4]);
    assert_eq!(cq.map(f32::to_bits), [0x3f43_ccb3, 0xbf16_a803, 0xbf4a_7cdd, 0x3f22_7b3d]);
    assert_eq!(sh.map(f32::to_bits), [0xbcfd_9fc2, 0x3cfd_9fc2, 0xbe22_5693, 0x3e22_5693]);
    assert_eq!(ch.map(f32::to_bits), [0x3f7f_e095, 0x3f7f_e095, 0x3f7c_c335, 0x3f7c_c335]);
    assert_eq!(sz[0].to_bits(), 0x8000_0000, "sin(-0.0) == -0.0");
    assert_eq!(sz[1].to_bits(), 0x0000_0000, "sin(+0.0) == +0.0");
    assert_eq!(sz[2].to_bits(), 0x3f80_0000, "sin(pi/2) == 1.0");
    assert_eq!(cz[0].to_bits(), 0x3f80_0000, "cos(-0.0) == 1.0");
    assert_eq!(cz[1].to_bits(), 0x3f80_0000, "cos(+0.0) == 1.0");
    assert_eq!(cz[3].to_bits(), 0xbf80_0000, "cos(pi) == -1.0");

    // Quadrant-boundary inputs around 2.5*(pi/2) kill +-1 ULP drift of FRAC_2_PI (2/pi).
    let qb = [
        f32::from_bits(0x407b_53d2),
        f32::from_bits(0x407b_53d3),
        -f32::from_bits(0x407b_53d2),
        -f32::from_bits(0x407b_53d3),
    ];
    let mut cqb = [SENTINEL; 4];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe { Sse2Backend::cos(&qb, &mut cqb) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(cqb.map(f32::to_bits), [0xbf35_04f2, 0xbf35_04ee, 0xbf35_04f2, 0xbf35_04ee]);
}

#[test]
fn sse2_sin_and_cos_1ulp_guard_edges_specials_and_all_15_masks() {
    let hi_next = f32::from_bits(1024.0_f32.to_bits() + 1);
    let lo_next = f32::from_bits((-1024.0_f32).to_bits() + 1);
    for &edge in &[hi_next, lo_next, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for lane in 0..4usize {
            let mut v = [0.0f32, 0.7, -0.7, 1.0];
            v[lane] = edge;
            let (mut gs, mut es, mut gc, mut ec) =
                ([SENTINEL; 4], [0.0f32; 4], [SENTINEL; 4], [0.0f32; 4]);
            // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
            unsafe {
                reset_fast();
                Sse2Backend::sin(&v, &mut gs);
                assert_eq!(fast_vecs(), 0, "sin edge={edge:?} lane={lane}");
                ScalarBackend::sin(&v, &mut es);
                reset_fast();
                Sse2Backend::cos(&v, &mut gc);
                assert_eq!(fast_vecs(), 0, "cos edge={edge:?} lane={lane}");
                ScalarBackend::cos(&v, &mut ec);
            }
            for j in 0..4 {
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
fn sse2_sin_all_15_non_full_masks() {
    let hi_next = f32::from_bits(1024.0_f32.to_bits() + 1);
    for mask in 0u8..15u8 {
        let mut v = [0.0f32; 4];
        for lane in 0..4usize {
            let mag = if (mask >> lane) & 1 == 1 { 1024.0 } else { hi_next };
            v[lane] = if lane % 2 == 0 { mag } else { -mag };
        }
        let (mut gs, mut es) = ([SENTINEL; 4], [0.0f32; 4]);
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::sin(&v, &mut gs);
            ScalarBackend::sin(&v, &mut es);
        }
        assert_eq!(fast_vecs(), 0, "mask={mask:#04x}");
        assert_eq!(gs.map(f32::to_bits), es.map(f32::to_bits));
    }
}

#[test]
fn sse2_sin_and_cos_oversized_result_leaves_tail_untouched() {
    let a = [0.0f32, 0.7, 2.2, 3.8, 0.0];
    let (mut gs, mut gc) = ([SENTINEL; 8], [SENTINEL; 8]);
    // SAFETY: SSE2 is baseline on x86_64 and result.len() >= a.len().
    unsafe {
        reset_fast();
        Sse2Backend::sin(&a, &mut gs);
        assert_eq!(fast_vecs(), 1);
        reset_fast();
        Sse2Backend::cos(&a, &mut gc);
        assert_eq!(fast_vecs(), 1);
    }
    assert_eq!(&gs[5..], &[SENTINEL; 3]);
    assert_eq!(&gc[5..], &[SENTINEL; 3]);
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_sin_panics_when_result_too_short() {
    let a = [0.5f32; 5];
    let mut out = [0.0f32; 4];
    // SAFETY: triggers length assertion before pointer access.
    unsafe { Sse2Backend::sin(&a, &mut out) };
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_cos_panics_when_result_too_short() {
    let a = [0.5f32; 5];
    let mut out = [0.0f32; 4];
    // SAFETY: triggers length assertion before pointer access.
    unsafe { Sse2Backend::cos(&a, &mut out) };
}
