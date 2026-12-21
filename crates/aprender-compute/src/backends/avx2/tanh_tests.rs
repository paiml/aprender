use super::{Avx2Backend, TANH_FAST_VECS};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

const SENTINEL: f32 = -999.0;

fn reset_fast() {
    TANH_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    TANH_FAST_VECS.with(core::cell::Cell::get)
}

#[test]
fn avx2_tanh_matches_scalar_across_closed_range_and_tails() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    for &len in &[0usize, 1, 7, 8, 9, 15, 16, 17, 64] {
        let a: Vec<f32> = (0..len)
            .map(|i| {
                (-20.0 + (i as f32) * (40.0 / (len.saturating_sub(1).max(1) as f32))).min(20.0)
            })
            .collect();
        let (mut got, mut exp) = (vec![SENTINEL; len], vec![0.0f32; len]);
        reset_fast();
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            Avx2Backend::tanh(&a, &mut got);
            ScalarBackend::tanh(&a, &mut exp);
        }
        assert_eq!(fast_vecs(), len / 8, "tanh len={len}");
        for j in 0..len {
            assert!(
                got[j].to_bits().abs_diff(exp[j].to_bits()) <= 2,
                "tanh len={len} j={j} x={}: got={} ({:#010x}) exp={} ({:#010x})",
                a[j],
                got[j],
                got[j].to_bits(),
                exp[j],
                exp[j].to_bits()
            );
        }
    }
}

#[test]
fn avx2_tanh_non_saturated_literals_and_simd_vs_tail_witness() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // Non-saturated SIMD inputs kill two_x->x and num/den sign swaps; extreme scalar tail kills
    // routing tails through unguarded SIMD; SIMD-vs-scalar witness kills tail loop i..len->0..len.
    let vals = [0.0f32, 0.5, 1.0, -1.0, 2.0, -0.5, 0.25, -2.0, 50.0, -50.0];
    let mut got = [SENTINEL; 10];
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe { Avx2Backend::tanh(&vals, &mut got) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(got[0].to_bits(), 0.0_f32.to_bits(), "tanh(0) == 0.0");
    assert_eq!(got[8].to_bits(), 1.0_f32.to_bits(), "tanh(50) tail == 1.0");
    assert_eq!(got[9].to_bits(), (-1.0_f32).to_bits(), "tanh(-50) tail == -1.0");
    for j in 1..8 {
        let e = vals[j].tanh();
        assert!(
            got[j].to_bits().abs_diff(e.to_bits()) <= 2,
            "nonsat j={j}: got={} exp={e}",
            got[j]
        );
    }

    let mut w = [SENTINEL; 9];
    let mut w_in = [-0.991f32; 9];
    w_in[8] = 50.0;
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe { Avx2Backend::tanh(&w_in, &mut w) };
    assert_eq!(fast_vecs(), 1);
    // SIMD lane 0 before scalar tail kills tail loop `i..len` -> `0..len` overwrite.
    assert_eq!(w[0].to_bits(), 0xbf41_fe6b, "SIMD fast lane bits (scalar is 0xbf41fe6c)");
    assert_eq!(w[8].to_bits(), 1.0_f32.to_bits(), "tail lane 8");
    assert_ne!(w[0].to_bits(), (-0.991f32).tanh().to_bits());

    // 0-ULP bit-exact interior pins + IEEE-754 sign-preserving tanh(-0.0) == -0.0 (0x80000000).
    let interior = [0.5f32, 1.0, -1.0, 2.0, -0.5, 0.25, -2.0, -0.0];
    let mut iout = [SENTINEL; 8];
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe { Avx2Backend::tanh(&interior, &mut iout) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(
        iout.map(f32::to_bits),
        [
            0x3eec_9a9e,
            0x3f42_f7d6,
            0xbf42_f7d5,
            0x3f76_ca83,
            0xbeec_9a9f,
            0x3e7a_cbf4,
            0xbf76_ca83,
            0x8000_0000,
        ]
    );

    // SIMD chunk followed by fallback chunk kills fallback prefix `i..i+8` -> `0..i+8` overwrite.
    let mut mixed = [-0.991f32; 16];
    mixed[8..].fill(50.0);
    let mut mout = [SENTINEL; 16];
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe { Avx2Backend::tanh(&mixed, &mut mout) };
    assert_eq!(fast_vecs(), 1, "chunk 0 SIMD, chunk 1 fallback");
    assert!(mout[..8].iter().all(|v| v.to_bits() == 0xbf41_fe6b));
    assert_eq!(mout[8..], [1.0f32; 8]);
}

#[test]
fn avx2_tanh_isolated_1ulp_guard_edges_and_specials() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // 1-ULP edges next_up(20.0) and next_down(-20.0) leave zero f32 gap; NaN/±Inf kill unordered cmp.
    let hi_next = f32::from_bits(20.0_f32.to_bits() + 1);
    let lo_next = f32::from_bits((-20.0_f32).to_bits() + 1);
    for &edge in &[hi_next, lo_next, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for lane in 0..8usize {
            let mut v = [0.0f32, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.25];
            v[lane] = edge;
            let (mut got, mut exp) = ([SENTINEL; 8], [0.0f32; 8]);
            reset_fast();
            // SAFETY: AVX2 support verified above and slice lengths match.
            unsafe {
                Avx2Backend::tanh(&v, &mut got);
                ScalarBackend::tanh(&v, &mut exp);
            }
            assert_eq!(fast_vecs(), 0, "edge={edge:?} lane={lane}");
            for j in 0..8 {
                if exp[j].is_nan() {
                    assert!(got[j].is_nan(), "expected NaN at lane {j}");
                } else {
                    assert_eq!(
                        got[j].to_bits(),
                        exp[j].to_bits(),
                        "edge={edge:?} lane={lane} j={j}"
                    );
                }
            }
        }
    }
}

#[test]
fn avx2_tanh_all_255_non_full_masks() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let hi_next = f32::from_bits(20.0_f32.to_bits() + 1);
    let lo_next = f32::from_bits((-20.0_f32).to_bits() + 1);
    for mask in 0u8..255u8 {
        let mut v = [0.0f32; 8];
        for lane in 0..8usize {
            let mag_in = if lane % 2 == 0 { 20.0 } else { -20.0 };
            let mag_out = if lane % 2 == 0 { hi_next } else { lo_next };
            v[lane] = if (mask >> lane) & 1 == 1 { mag_in } else { mag_out };
        }
        let (mut got, mut exp) = ([SENTINEL; 8], [0.0f32; 8]);
        reset_fast();
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            Avx2Backend::tanh(&v, &mut got);
            ScalarBackend::tanh(&v, &mut exp);
        }
        assert_eq!(fast_vecs(), 0, "mask={mask:#04x}");
        assert_eq!(got, exp, "mask={mask:#04x}");
    }
}

#[test]
fn avx2_tanh_oversized_result_leaves_tail_untouched() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let a = [0.0f32, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 0.25, 50.0];
    let mut got = [SENTINEL; 16];
    reset_fast();
    // SAFETY: AVX2 support verified above and result.len() >= a.len().
    unsafe { Avx2Backend::tanh(&a, &mut got) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(got[8].to_bits(), 1.0_f32.to_bits());
    assert_eq!(&got[9..], &[SENTINEL; 7], "oversized tail untouched");
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn avx2_tanh_panics_when_result_too_short() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let a = [0.5f32; 9];
    let mut out = [0.0f32; 8];
    // SAFETY: triggers length assertion before any pointer access.
    unsafe { Avx2Backend::tanh(&a, &mut out) };
}
