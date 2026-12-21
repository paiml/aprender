use super::{Avx2Backend, SIGMOID_FAST_VECS};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

fn reset_fast() {
    SIGMOID_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    SIGMOID_FAST_VECS.with(core::cell::Cell::get)
}

#[test]
fn avx2_sigmoid_and_swish_match_scalar_across_closed_range_and_tails() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    // Empty slices are handled cleanly as a no-op by Avx2Backend (ScalarBackend::sigmoid asserts !is_empty).
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe {
        Avx2Backend::sigmoid(&[], &mut []);
        Avx2Backend::swish(&[], &mut []);
    }
    assert_eq!(fast_vecs(), 0);

    for &len in &[1usize, 7, 8, 9, 15, 16, 17, 64] {
        let a: Vec<f32> = (0..len)
            .map(|i| {
                (-50.0 + (i as f32) * (100.0 / (len.saturating_sub(1).max(1) as f32))).min(50.0)
            })
            .collect();

        let (mut sig_got, mut sig_exp) = (vec![f32::NAN; len], vec![0.0f32; len]);
        reset_fast();
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            Avx2Backend::sigmoid(&a, &mut sig_got);
            ScalarBackend::sigmoid(&a, &mut sig_exp);
        }
        assert_eq!(fast_vecs(), len / 8, "sigmoid len={len}");
        for i in 0..len {
            let (g, e) = (sig_got[i], sig_exp[i]);
            let rel = (g - e).abs() / e.abs().max(1e-30);
            assert!(
                rel <= 1e-6,
                "sigmoid len={len} i={i} x={}: got={g} exp={e} rel={rel:.2e}",
                a[i]
            );
        }

        let (mut sw_got, mut sw_exp) = (vec![f32::NAN; len], vec![0.0f32; len]);
        reset_fast();
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            Avx2Backend::swish(&a, &mut sw_got);
            ScalarBackend::swish(&a, &mut sw_exp);
        }
        assert_eq!(fast_vecs(), len / 8, "swish len={len}");
        for i in 0..len {
            let (g, e) = (sw_got[i], sw_exp[i]);
            let rel = (g - e).abs() / e.abs().max(1e-30);
            assert!(rel <= 1e-6, "swish len={len} i={i} x={}: got={g} exp={e} rel={rel:.2e}", a[i]);
        }
    }
}

fn ref_sig_or_swish(x: f32, swish: bool) -> f32 {
    if x < -50.0 {
        0.0
    } else if x > 50.0 {
        if swish {
            x
        } else {
            1.0
        }
    } else {
        let s = 1.0 / (1.0 + (-x).exp());
        if swish {
            x * s
        } else {
            s
        }
    }
}

fn assert_lane_eq(got: f32, exp: f32, label: &str, j: usize) {
    if exp.is_nan() {
        assert!(got.is_nan(), "{label} lane {j}");
    } else {
        assert_eq!(got, exp, "{label} lane {j}");
    }
}

#[test]
fn avx2_sigmoid_and_swish_literals_edges_and_fallback_lanes() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    // Lanes 0..8: all inside [-50, 50] (fast path, including exact boundaries -50.0 and 50.0).
    // Lanes 8..16: mixed special values (fallback chunk). Lane 16: scalar tail.
    let a = [
        0.0f32,
        1.0,
        -1.0,
        50.0,
        -50.0,
        2.0,
        -2.0,
        0.5,
        50.01,
        -50.01,
        100.0,
        -100.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -0.5,
        3.0,
    ];
    let mut sig_got = vec![f32::NAN; a.len()];
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe {
        Avx2Backend::sigmoid(&a, &mut sig_got);
    }
    assert_eq!(fast_vecs(), 1);
    assert_eq!(sig_got[0], 0.5);
    assert_eq!(sig_got[3], 1.0);
    for (j, &x) in a.iter().enumerate().skip(8) {
        assert_lane_eq(sig_got[j], ref_sig_or_swish(x, false), "sig", j);
    }

    let mut sw_got = vec![f32::NAN; a.len()];
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe {
        Avx2Backend::swish(&a, &mut sw_got);
    }
    assert_eq!(fast_vecs(), 1);
    assert_eq!(sw_got[0], 0.0);
    assert_eq!(sw_got[3], 50.0);
    for (j, &x) in a.iter().enumerate().skip(8) {
        assert_lane_eq(sw_got[j], ref_sig_or_swish(x, true), "swish", j);
    }
}

#[test]
fn avx2_sigmoid_and_swish_isolated_guard_boundaries() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    // Isolated all-finite 8-lane guard-boundary vectors just outside [-50.0, 50.0]
    // kill hi 50.0->50.1 and lo -50.0->-50.1 mutations; NaN-initialized output checks all 8 lanes.
    for &edge in &[50.01f32, -50.01f32] {
        let v = [edge, 0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0];
        let (mut os, mut es) = ([f32::NAN; 8], [0.0f32; 8]);
        reset_fast();
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            Avx2Backend::sigmoid(&v, &mut os);
            ScalarBackend::sigmoid(&v, &mut es);
        }
        assert_eq!(fast_vecs(), 0, "sig edge={edge}");
        assert_eq!(os, es, "sig edge={edge}");

        let (mut ow, mut ew) = ([f32::NAN; 8], [0.0f32; 8]);
        reset_fast();
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            Avx2Backend::swish(&v, &mut ow);
            ScalarBackend::swish(&v, &mut ew);
        }
        assert_eq!(fast_vecs(), 0, "swish edge={edge}");
        assert_eq!(ow, ew, "swish edge={edge}");
    }
}
