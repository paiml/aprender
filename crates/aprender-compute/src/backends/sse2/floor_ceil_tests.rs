use super::{Sse2Backend, FLOOR_CEIL_FAST_VECS};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

const SENTINEL: f32 = -999.0;

fn reset_fast() {
    FLOOR_CEIL_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    FLOOR_CEIL_FAST_VECS.with(core::cell::Cell::get)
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
fn sse2_floor_and_ceil_bit_exact_across_lengths_and_tails() {
    let base: [f32; 16] = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.0,
        -1.0,
        1.25,
        -1.25,
        2.999_999,
        -2.999_999,
        1e-30,
        -1e-30,
        8_388_607.5,
        -8_388_607.5,
        8_388_607.0,
        -8_388_607.0,
    ];
    for &len in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64] {
        let a: Vec<f32> = (0..len).map(|i| base[i % base.len()]).collect();

        let (mut fl_got, mut fl_exp) = (vec![SENTINEL; len], vec![0.0f32; len]);
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::floor(&a, &mut fl_got);
            ScalarBackend::floor(&a, &mut fl_exp);
        }
        assert_eq!(fast_vecs(), len / 4, "floor len={len}");
        assert_bits_eq(&fl_got, &fl_exp, &format!("floor len={len}"));

        let (mut cl_got, mut cl_exp) = (vec![SENTINEL; len], vec![0.0f32; len]);
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::ceil(&a, &mut cl_got);
            ScalarBackend::ceil(&a, &mut cl_exp);
        }
        assert_eq!(fast_vecs(), len / 4, "ceil len={len}");
        assert_bits_eq(&cl_got, &cl_exp, &format!("ceil len={len}"));
    }
}

#[test]
fn sse2_floor_and_ceil_literals_signed_zero_and_boundary() {
    let a = [-0.0f32, 0.0, -0.5, 0.5, -1.0, 1.0, -8_388_607.5, 8_388_607.5];
    let mut fl = [SENTINEL; 8];
    let mut cl = [SENTINEL; 8];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe {
        Sse2Backend::floor(&a, &mut fl);
    }
    assert_eq!(fast_vecs(), 2);
    assert_bits_eq(&fl, &[-0.0, 0.0, -1.0, 0.0, -1.0, 1.0, -8_388_608.0, 8_388_607.0], "fl_lit");

    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe {
        Sse2Backend::ceil(&a, &mut cl);
    }
    assert_eq!(fast_vecs(), 2);
    assert_bits_eq(&cl, &[-0.0, 0.0, -0.0, 1.0, -1.0, 1.0, -8_388_607.0, 8_388_608.0], "cl_lit");
}

#[test]
fn sse2_floor_and_ceil_isolated_fallback_vectors() {
    // Each vector places one out-of-range/special lane inside a 4-lane chunk so fast_vecs == 0.
    for &edge in
        &[8_388_608.0f32, -8_388_608.0, 1e20, -1e20, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]
    {
        let v = [edge, -0.5, 0.5, -0.0];
        let (mut fl_got, mut fl_exp) = ([SENTINEL; 4], [0.0f32; 4]);
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::floor(&v, &mut fl_got);
            ScalarBackend::floor(&v, &mut fl_exp);
        }
        assert_eq!(fast_vecs(), 0, "floor edge={edge}");
        assert_bits_eq(&fl_got, &fl_exp, &format!("floor edge={edge}"));

        let (mut cl_got, mut cl_exp) = ([SENTINEL; 4], [0.0f32; 4]);
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::ceil(&v, &mut cl_got);
            ScalarBackend::ceil(&v, &mut cl_exp);
        }
        assert_eq!(fast_vecs(), 0, "ceil edge={edge}");
        assert_bits_eq(&cl_got, &cl_exp, &format!("ceil edge={edge}"));
    }
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_floor_panics_when_result_too_short() {
    let a = [1.5f32; 4];
    let mut out = [0.0f32; 3];
    // SAFETY: SSE2 is baseline on x86_64.
    unsafe {
        Sse2Backend::floor(&a, &mut out);
    }
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_ceil_panics_when_result_too_short() {
    let a = [1.5f32; 4];
    let mut out = [0.0f32; 3];
    // SAFETY: SSE2 is baseline on x86_64.
    unsafe {
        Sse2Backend::ceil(&a, &mut out);
    }
}
