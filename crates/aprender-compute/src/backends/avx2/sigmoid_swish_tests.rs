use super::{Avx2Backend, SIGMOID_FAST_VECS};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

const SENTINEL: f32 = -999.0;

fn reset_fast() {
    SIGMOID_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    SIGMOID_FAST_VECS.with(core::cell::Cell::get)
}

#[test]
fn avx2_sigmoid_and_swish_match_scalar_across_closed_range_and_tails() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // Empty swish is a no-op matching ScalarBackend::swish(&[], &mut []).
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe {
        Avx2Backend::swish(&[], &mut []);
    }
    assert_eq!(fast_vecs(), 0);

    for &len in &[1usize, 7, 8, 9, 15, 16, 17, 64] {
        let a: Vec<f32> = (0..len)
            .map(|i| {
                (-50.0 + (i as f32) * (100.0 / (len.saturating_sub(1).max(1) as f32))).min(50.0)
            })
            .collect();

        let (mut sig_got, mut sig_exp) = (vec![SENTINEL; len], vec![0.0f32; len]);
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
                rel <= 3e-7,
                "sigmoid len={len} i={i} x={}: got={g} exp={e} rel={rel:.2e}",
                a[i]
            );
        }

        let (mut sw_got, mut sw_exp) = (vec![SENTINEL; len], vec![0.0f32; len]);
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
            assert!(rel <= 3e-7, "swish len={len} i={i} x={}: got={g} exp={e} rel={rel:.2e}", a[i]);
        }
    }
}

#[test]
fn avx2_sigmoid_and_swish_literals_edges_and_fallback_lanes() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // Lanes 0..8: all inside [-50, 50] (fast path, including exact boundaries -50.0, 50.0, and -ln(2)/2).
    // Lanes 8..16: finite out-of-range values triggering fallback chunk. Lane 16: scalar tail.
    let a = [
        0.0f32,
        1.0,
        -1.0,
        50.0,
        -50.0,
        -0.346_573_6,
        -2.0,
        0.5,
        50.01,
        -50.01,
        100.0,
        -100.0,
        1e20,
        -1e20,
        75.0,
        -0.5,
        3.0,
    ];
    let (mut sig_got, mut sig_exp) = (vec![SENTINEL; a.len()], vec![0.0f32; a.len()]);
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe {
        Avx2Backend::sigmoid(&a, &mut sig_got);
        ScalarBackend::sigmoid(&a, &mut sig_exp);
    }
    assert_eq!(fast_vecs(), 1);
    assert_eq!(sig_got[0], 0.5);
    assert_eq!(sig_got[3], 1.0);
    // Lane 5 (x = -ln(2)/2) reference check (abs <= 6e-8).
    let sig_half_ln2_exp = 1.0_f64 / (1.0 + (0.346_573_6_f64).exp());
    assert!(
        (f64::from(sig_got[5]) - sig_half_ln2_exp).abs() <= 6e-8,
        "sig(-ln2/2): got={} exp={sig_half_ln2_exp}",
        sig_got[5]
    );
    // Pin EXP_POLY_COEFFS[0] == 1/720 bit-exact and verify live sigmoid at x = -9.5*ln(2)
    // (where k=10, r=-ln(2)/2, exp(r)=1/sqrt(2), so 1/720->1/700 shifts output by >1 ULP).
    assert_eq!(super::EXP_POLY_COEFFS[0].to_bits(), (1.0_f32 / 720.0).to_bits());
    let x_half_ln2 = [-6.584_898_f32; 8];
    let mut sig_half_ln2 = [SENTINEL; 8];
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe {
        Avx2Backend::sigmoid(&x_half_ln2, &mut sig_half_ln2);
    }
    let sig_exact_f32 = (1.0_f64 / (1.0 + (6.584_898_f64).exp())) as f32;
    assert_eq!(sig_half_ln2[0].to_bits(), 0x3ab4_c50b, "sig(-9.5*ln2) exact bits");
    assert!(
        sig_half_ln2[0].to_bits().abs_diff(sig_exact_f32.to_bits()) <= 1,
        "sig(-9.5*ln2): got={} ({:#010x}) exp={sig_exact_f32} ({:#010x})",
        sig_half_ln2[0],
        sig_half_ln2[0].to_bits(),
        sig_exact_f32.to_bits()
    );
    assert_eq!(&sig_got[8..], &sig_exp[8..]);

    let (mut sw_got, mut sw_exp) = (vec![SENTINEL; a.len()], vec![0.0f32; a.len()]);
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe {
        Avx2Backend::swish(&a, &mut sw_got);
        ScalarBackend::swish(&a, &mut sw_exp);
    }
    assert_eq!(fast_vecs(), 1);
    assert_eq!(sw_got[0], 0.0);
    assert_eq!(sw_got[3], 50.0);
    assert_eq!(&sw_got[8..], &sw_exp[8..]);
}

#[test]
fn avx2_sigmoid_and_swish_isolated_guard_boundaries() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // Isolated all-finite 8-lane guard-boundary vectors 1 ULP outside [-50.0, 50.0] placed at
    // EVERY lane 0..8 kill any f32 hi/lo bound drift and single-bit movemask mutations.
    let hi_next = f32::from_bits(50.0_f32.to_bits() + 1);
    let lo_next = f32::from_bits((-50.0_f32).to_bits() + 1);
    for &edge in &[hi_next, lo_next] {
        for lane in 0..8usize {
            let mut v = [0.0f32, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.25];
            v[lane] = edge;
            let (mut os, mut es) = ([SENTINEL; 8], [0.0f32; 8]);
            reset_fast();
            // SAFETY: AVX2 support verified above and slice lengths match.
            unsafe {
                Avx2Backend::sigmoid(&v, &mut os);
                ScalarBackend::sigmoid(&v, &mut es);
            }
            assert_eq!(fast_vecs(), 0, "sig edge={edge} lane={lane}");
            assert_eq!(os, es, "sig edge={edge} lane={lane}");

            let (mut ow, mut ew) = ([SENTINEL; 8], [0.0f32; 8]);
            reset_fast();
            // SAFETY: AVX2 support verified above and slice lengths match.
            unsafe {
                Avx2Backend::swish(&v, &mut ow);
                ScalarBackend::swish(&v, &mut ew);
            }
            assert_eq!(fast_vecs(), 0, "swish edge={edge} lane={lane}");
            assert_eq!(ow, ew, "swish edge={edge} lane={lane}");
        }
    }
}

#[test]
fn avx2_sigmoid_all_255_masks_and_nan_ordered_guard() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let hi_next = f32::from_bits(50.0_f32.to_bits() + 1);
    let lo_next = f32::from_bits((-50.0_f32).to_bits() + 1);
    // Exhaustive 255-mask table (all masks 0x00..0xFE): kills every movemask != 0xFF mutation.
    for mask in 0u8..255u8 {
        let mut v = [0.0f32; 8];
        for lane in 0..8usize {
            v[lane] = if (mask >> lane) & 1 == 1 {
                if lane % 2 == 0 {
                    50.0
                } else {
                    -50.0
                }
            } else if lane % 2 == 0 {
                hi_next
            } else {
                lo_next
            };
        }
        let (mut os, mut es) = ([SENTINEL; 8], [0.0f32; 8]);
        reset_fast();
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            Avx2Backend::sigmoid(&v, &mut os);
            ScalarBackend::sigmoid(&v, &mut es);
        }
        assert_eq!(fast_vecs(), 0, "mask={mask:#04x}");
        assert_eq!(os, es, "mask={mask:#04x}");
    }
    // NaN lane in swish (no pre-contract panic): ordered comparator rejects NaN so fast_vecs == 0
    // even in debug builds before contract_post_silu! panics (kills _CMP_*_OQ -> _CMP_*_UQ).
    let mut nan_out = [SENTINEL; 8];
    let nan_in = [f32::NAN, 0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0];
    reset_fast();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            Avx2Backend::swish(&nan_in, &mut nan_out);
        }
    }));
    assert_eq!(fast_vecs(), 0, "NaN must not take AVX2 fast path");
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "Contract sigmoid: precondition violated")]
fn avx2_sigmoid_empty_violates_contract_like_scalar() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // SAFETY: AVX2 support verified above.
    unsafe {
        Avx2Backend::sigmoid(&[], &mut []);
    }
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "Contract silu: postcondition violated")]
fn avx2_swish_infinity_violates_postcontract_like_scalar() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    let mut out = [SENTINEL; 8];
    let inp = [f32::INFINITY, 0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0];
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe {
        Avx2Backend::swish(&inp, &mut out);
    }
}

#[test]
fn avx2_sigmoid_and_swish_short_result_respects_min_len() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // Kills dropping `.min(result.len())` in `sigmoid_or_swish` safely: 16-float sentinel backing
    // buffer with `&mut buf[..8]` passed in, asserting `buf[8..]` stays sentinel.
    let a =
        [0.0f32, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, 4.0, -4.0, 5.0, -5.0, 6.0, -6.0, 7.0, -7.0];
    let (mut sig_buf, mut sig_exp) = ([SENTINEL; 16], [0.0f32; 8]);
    reset_fast();
    // SAFETY: AVX2 support verified above; kernel clamps to `a.len().min(result.len()) == 8`.
    unsafe {
        Avx2Backend::sigmoid(&a, &mut sig_buf[..8]);
        ScalarBackend::sigmoid(&a[..8], &mut sig_exp);
    }
    assert_eq!(fast_vecs(), 1);
    assert_eq!(&sig_buf[8..], &[SENTINEL; 8], "sigmoid overwrote past result.len()");
    for i in 0..8 {
        assert!((sig_buf[i] - sig_exp[i]).abs() <= 3e-7);
    }

    let (mut sw_buf, mut sw_exp) = ([SENTINEL; 16], [0.0f32; 8]);
    reset_fast();
    // SAFETY: AVX2 support verified above; kernel clamps to `a.len().min(result.len()) == 8`.
    unsafe {
        Avx2Backend::swish(&a, &mut sw_buf[..8]);
        ScalarBackend::swish(&a[..8], &mut sw_exp);
    }
    assert_eq!(fast_vecs(), 1);
    assert_eq!(&sw_buf[8..], &[SENTINEL; 8], "swish overwrote past result.len()");
    for i in 0..8 {
        assert!((sw_buf[i] - sw_exp[i]).abs() <= 3e-7 * sw_exp[i].abs().max(1.0));
    }
}

#[test]
fn avx2_sigmoid_and_swish_long_result_leaves_tail_untouched() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // Kills mutating `a.len().min(result.len())` to `result.len()`: input has 9 elements while
    // result has 16; lanes 9..16 must remain SENTINEL (and no OOB read past `a`).
    let a = [0.0f32, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0];
    let (mut sig_out, mut sig_exp) = ([SENTINEL; 16], [0.0f32; 9]);
    reset_fast();
    // SAFETY: AVX2 support verified above; kernel clamps to `a.len().min(result.len()) == 9`.
    unsafe {
        Avx2Backend::sigmoid(&a, &mut sig_out);
        ScalarBackend::sigmoid(&a, &mut sig_exp);
    }
    assert_eq!(fast_vecs(), 1);
    assert_eq!(&sig_out[9..], &[SENTINEL; 7], "sigmoid overwrote past a.len()");
    for i in 0..9 {
        assert!((sig_out[i] - sig_exp[i]).abs() <= 3e-7);
    }

    let (mut sw_out, mut sw_exp) = ([SENTINEL; 16], [0.0f32; 9]);
    reset_fast();
    // SAFETY: AVX2 support verified above; kernel clamps to `a.len().min(result.len()) == 9`.
    unsafe {
        Avx2Backend::swish(&a, &mut sw_out);
        ScalarBackend::swish(&a, &mut sw_exp);
    }
    assert_eq!(fast_vecs(), 1);
    assert_eq!(&sw_out[9..], &[SENTINEL; 7], "swish overwrote past a.len()");
    for i in 0..9 {
        assert!((sw_out[i] - sw_exp[i]).abs() <= 3e-7 * sw_exp[i].abs().max(1.0));
    }
}
