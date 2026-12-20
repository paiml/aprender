use super::{arg_extrema_with_limit, argmax, argmin, SSE2_ARG_VECS};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

fn reset_vecs() {
    SSE2_ARG_VECS.with(|c| c.set(0));
}

fn vecs() -> usize {
    SSE2_ARG_VECS.with(core::cell::Cell::get)
}

#[test]
fn sse2_argmax_argmin_cross_lane_ties_return_first_index() {
    // Tie at index 6 (lane 2) and index 9 (lane 1), plus tail index 12:
    // lane 1 is visited before lane 2 in the 4-lane reduction, so first-index tie-breaking
    // must return 6 (not 9 or 12).
    let mut a = [0.0f32; 13];
    a[6] = 7.5;
    a[9] = 7.5;
    a[12] = 7.5;
    reset_vecs();
    // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
    let got_max = unsafe { argmax(&a) };
    // SAFETY: slice is non-empty.
    let exp_max = unsafe { ScalarBackend::argmax(&a) };
    assert_eq!(vecs(), 3);
    assert_eq!(got_max, 6);
    assert_eq!(got_max, exp_max);

    let mut b = [0.0f32; 13];
    b[6] = -7.5;
    b[9] = -7.5;
    b[12] = -7.5;
    reset_vecs();
    // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
    let got_min = unsafe { argmin(&b) };
    // SAFETY: slice is non-empty.
    let exp_min = unsafe { ScalarBackend::argmin(&b) };
    assert_eq!(vecs(), 3);
    assert_eq!(got_min, 6);
    assert_eq!(got_min, exp_min);
}

#[test]
fn sse2_argmax_argmin_sweep_lengths_tails_and_nans() {
    for &len in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
        for peak in 0..len {
            let mut a: Vec<f32> = (0..len).map(|i| ((i * 7 + 3) % 11) as f32 - 5.0).collect();
            a[peak] = 100.0;
            reset_vecs();
            // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
            let got_max = unsafe { argmax(&a) };
            // SAFETY: slice is non-empty.
            let exp_max = unsafe { ScalarBackend::argmax(&a) };
            assert_eq!(vecs(), len / 4);
            assert_eq!(got_max, peak, "argmax len={len} peak={peak}");
            assert_eq!(got_max, exp_max);

            a[peak] = -100.0;
            reset_vecs();
            // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
            let got_min = unsafe { argmin(&a) };
            // SAFETY: slice is non-empty.
            let exp_min = unsafe { ScalarBackend::argmin(&a) };
            assert_eq!(vecs(), len / 4);
            assert_eq!(got_min, peak, "argmin len={len} peak={peak}");
            assert_eq!(got_min, exp_min);
        }
    }

    // NaNs in SIMD and tail lanes must not replace valid extrema.
    let with_nan = [1.0f32, f32::NAN, 3.0, 2.0, f32::NAN, -2.0, 4.0, f32::NAN, f32::NAN];
    // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
    assert_eq!(unsafe { argmax(&with_nan) }, 6);
    // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
    assert_eq!(unsafe { argmin(&with_nan) }, 5);

    // Leading NaN and all-NaN match ScalarBackend (index 0).
    for fixture in [&[f32::NAN, 1.0, 2.0, 3.0, 4.0][..], &[f32::NAN; 5][..]] {
        // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
        assert_eq!(unsafe { argmax(fixture) }, unsafe { ScalarBackend::argmax(fixture) });
        // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
        assert_eq!(unsafe { argmin(fixture) }, unsafe { ScalarBackend::argmin(fixture) });
    }
}

#[test]
fn sse2_same_lane_tie_and_limit_scalar_fallback() {
    // Same-lane ties at index 2 and index 6 (both lane 2): kills > to >= and < to <= mutants.
    let mut a = [0.0f32; 9];
    a[2] = 7.5;
    a[6] = 7.5;
    // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
    assert_eq!(unsafe { argmax(&a) }, 2);
    let mut b = [0.0f32; 9];
    b[2] = -7.5;
    b[6] = -7.5;
    // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
    assert_eq!(unsafe { argmin(&b) }, 2);

    // Ascending-lane tie: index 4 (lane 0) and index 9 (lane 1) kills `>`->`>=` / `<`->`<=`
    // in the horizontal lane reduction (lane 1 would overwrite lane 0 with >= / <=).
    let mut c = [0.0f32; 10];
    c[4] = 7.5;
    c[9] = 7.5;
    // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
    assert_eq!(unsafe { argmax(&c) }, 4);
    let mut d = [0.0f32; 10];
    d[4] = -7.5;
    d[9] = -7.5;
    // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
    assert_eq!(unsafe { argmin(&d) }, 4);

    // Exercise exact boundary limit==len (uses SIMD, vecs()==1) and limit<len (scalar fallback, vecs()==0).
    let four = [1.0f32, 9.0, -4.0, 3.0];
    reset_vecs();
    // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
    assert_eq!(unsafe { arg_extrema_with_limit::<true>(&four, 4) }, 1);
    assert_eq!(vecs(), 1);

    reset_vecs();
    // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
    let max_fb = unsafe { arg_extrema_with_limit::<true>(&four, 3) };
    assert_eq!(vecs(), 0);
    assert_eq!(max_fb, 1);

    reset_vecs();
    // SAFETY: x86_64 always supports SSE2 and slice is non-empty.
    let min_fb = unsafe { arg_extrema_with_limit::<false>(&four, 3) };
    assert_eq!(vecs(), 0);
    assert_eq!(min_fb, 2);
}
