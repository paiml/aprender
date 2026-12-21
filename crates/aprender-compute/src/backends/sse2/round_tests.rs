use super::{Sse2Backend, ROUND_FAST_VECS};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

const SENTINEL: f32 = -999.0;

fn reset_fast() {
    ROUND_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    ROUND_FAST_VECS.with(core::cell::Cell::get)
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
fn sse2_round_bit_exact_across_lengths_and_tails() {
    let just_below_half = f32::from_bits(0x3EFF_FFFF); // 0.49999997 (largest f32 < 0.5)
    let base: [f32; 16] = [
        0.0,
        -0.0,
        just_below_half,
        -just_below_half,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
        -2.5,
        1.499_999_9,
        -1.499_999_9,
        1e-30,
        -1e-30,
        8_388_607.5,
        -8_388_607.5,
    ];
    for &len in &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 64] {
        let a: Vec<f32> = (0..len).map(|i| base[i % base.len()]).collect();
        let (mut got, mut exp) = (vec![SENTINEL; len], vec![0.0f32; len]);
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::round(&a, &mut got);
            ScalarBackend::round(&a, &mut exp);
        }
        assert_eq!(fast_vecs(), len / 4, "round len={len}");
        assert_bits_eq(&got, &exp, &format!("round len={len}"));
    }
}

#[test]
fn sse2_round_literals_halfway_signed_zero_and_sub_half_ulp() {
    // 0.49999997 -> 0.0 kills 0x3EFF_FFFF -> 0.5; 0.5 -> 1.0 kills 0x3EFF_FFFF -> 0x3EFF_FFFE;
    // -0.49999997 -> -0.0 kills dropping sign-bit preservation; ±8_388_607.5 -> ±8_388_608.0
    // kills shrinking limit below 2^23.
    let sub_half = f32::from_bits(0x3EFF_FFFF);
    let a = [
        -0.0f32,
        0.0,
        sub_half,
        -sub_half,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
        -2.5,
        4_194_304.0,
        4_194_304.5,
        4_194_305.0,
        -4_194_304.5,
        8_388_607.5,
        -8_388_607.5,
    ];
    let expected = [
        -0.0f32,
        0.0,
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        3.0,
        -3.0,
        4_194_304.0,
        4_194_305.0,
        4_194_305.0,
        -4_194_305.0,
        8_388_608.0,
        -8_388_608.0,
    ];
    let mut got = [SENTINEL; 16];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe {
        Sse2Backend::round(&a, &mut got);
    }
    assert_eq!(fast_vecs(), 4);
    assert_bits_eq(&got, &expected, "round_lit");
}

#[test]
fn sse2_round_fallback_specials_across_lanes() {
    // Every special / out-of-range value at every lane 0..4 must fall back (fast_vecs == 0).
    let edges =
        [8_388_608.0f32, -8_388_608.0, 1e20, -1e20, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    for &edge in &edges {
        for lane in 0..4usize {
            let mut v = [0.5f32, -0.5, 1.5, -1.5];
            v[lane] = edge;
            let (mut got, mut exp) = ([SENTINEL; 4], [0.0f32; 4]);
            reset_fast();
            // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
            unsafe {
                Sse2Backend::round(&v, &mut got);
                ScalarBackend::round(&v, &mut exp);
            }
            assert_eq!(fast_vecs(), 0, "edge={edge:?} lane={lane}");
            assert_bits_eq(&got, &exp, &format!("edge={edge:?} lane={lane}"));
        }
    }
}

#[test]
fn sse2_round_all_15_non_full_masks() {
    // Exhaustive 15-mask table (0x0..0xE) kills every movemask == 0xF mutation.
    for mask in 0u8..15u8 {
        let mut v = [0.0f32; 4];
        for lane in 0..4usize {
            let mag = if (mask >> lane) & 1 == 1 { 8_388_607.5 } else { 8_388_608.0 };
            v[lane] = if lane % 2 == 0 { mag } else { -mag };
        }
        let (mut got, mut exp) = ([SENTINEL; 4], [0.0f32; 4]);
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::round(&v, &mut got);
            ScalarBackend::round(&v, &mut exp);
        }
        assert_eq!(fast_vecs(), 0, "mask={mask:#04x}");
        assert_bits_eq(&got, &exp, &format!("mask={mask:#04x}"));
    }
}

#[test]
fn sse2_round_oversized_result_leaves_tail_untouched() {
    let a = [0.5f32, -0.5, 1.5, -1.5, 2.5];
    let mut got = [SENTINEL; 8];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and result.len() >= a.len().
    unsafe {
        Sse2Backend::round(&a, &mut got);
    }
    assert_eq!(fast_vecs(), 1);
    assert_bits_eq(&got[..5], &[1.0, -1.0, 2.0, -2.0, 3.0], "oversized_prefix");
    assert_bits_eq(&got[5..], &[SENTINEL; 3], "oversized_tail");
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_round_panics_when_result_too_short() {
    let a = [1.5f32; 5];
    let mut out = [0.0f32; 4];
    // SAFETY: triggers the length assertion before any pointer access.
    unsafe {
        Sse2Backend::round(&a, &mut out);
    }
}
