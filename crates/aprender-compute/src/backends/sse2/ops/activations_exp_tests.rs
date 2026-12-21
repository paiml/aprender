use super::{SSE2_EXP_FAST_VECS, SSE2_EXP_POLY};
use crate::backends::sse2::Sse2Backend;
use crate::backends::VectorBackend;

const SENTINEL: f32 = -999.0;

fn reset_fast() {
    SSE2_EXP_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    SSE2_EXP_FAST_VECS.with(core::cell::Cell::get)
}

#[test]
fn sse2_exp_poly_coefficients_match_exact_factorials() {
    let expected: [f32; 6] = [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 1.0 / 2.0, 1.0];
    for (i, (&got, &exp)) in SSE2_EXP_POLY.iter().zip(expected.iter()).enumerate() {
        assert_eq!(got.to_bits(), exp.to_bits(), "coeff[{i}]");
    }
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
    for &edge in &[
        88.01f32,
        88.40,
        100.0,
        -87.01,
        -87.75,
        -100.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        let v = [edge, 0.0, 1.0, -1.0];
        let mut got = [SENTINEL; 4];
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::exp(&v, &mut got);
        }
        assert_eq!(fast_vecs(), 0, "edge={edge}");
        for j in 0..4 {
            let e = v[j].exp();
            if e.is_nan() {
                assert!(got[j].is_nan(), "edge={edge} lane {j}: got={}", got[j]);
            } else {
                assert_eq!(
                    got[j].to_bits(),
                    e.to_bits(),
                    "edge={edge} lane {j}: got={} exp={e}",
                    got[j]
                );
            }
        }
    }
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
