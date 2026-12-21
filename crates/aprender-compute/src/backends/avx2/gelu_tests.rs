use super::{
    gelu_avx2_unchecked, Avx2Backend, AVX2_GELU_COEFF, AVX2_GELU_GUARD, AVX2_GELU_SQRT_2_PI,
    GELU_FAST_VECS,
};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

const SENTINEL: f32 = -999.0;

fn reset_fast() {
    GELU_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    GELU_FAST_VECS.with(core::cell::Cell::get)
}

#[test]
fn avx2_gelu_constants_pinned_exact() {
    assert_eq!(AVX2_GELU_SQRT_2_PI.to_bits(), 0.797_884_6_f32.to_bits());
    assert_eq!(AVX2_GELU_COEFF.to_bits(), 0.044_715_f32.to_bits());
    assert_eq!(AVX2_GELU_GUARD.to_bits(), 7.3_f32.to_bits());
}

#[test]
fn avx2_gelu_matches_scalar_across_closed_range_and_tails() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    for &len in &[1usize, 7, 8, 9, 15, 16, 17, 64] {
        let a: Vec<f32> = (0..len)
            .map(|i| (-7.3 + (i as f32) * (14.6 / (len.saturating_sub(1).max(1) as f32))).min(7.3))
            .collect();
        let (mut got, mut exp) = (vec![SENTINEL; len], vec![0.0f32; len]);
        reset_fast();
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            Avx2Backend::gelu(&a, &mut got);
            ScalarBackend::gelu(&a, &mut exp);
        }
        assert_eq!(fast_vecs(), len / 8, "gelu len={len}");
        for j in 0..len {
            assert!(
                (got[j] - exp[j]).abs() <= 2e-7 * exp[j].abs().max(1.0),
                "gelu len={len} j={j} x={}: got={} exp={}",
                a[j],
                got[j],
                exp[j]
            );
        }
    }
}

#[test]
fn avx2_gelu_bit_exact_interior_and_overwrite_witnesses() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    // 0-ULP bit-exact interior pins kill SQRT_2_PI/COEFF/half/one drift; lane 5 (-2.0 -> 0xbd39f7b0
    // vs scalar 0xbd39f7c0) kills tail i..len -> 0..len and fallback i..i+8 -> 0..i+8 overwrite.
    let inp = [0.0f32, 0.5, 1.0, -1.0, 2.0, -2.0, -4.125_229_84, -3.676_060_91, 50.0];
    let mut got = [SENTINEL; 9];
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe { Avx2Backend::gelu(&inp, &mut got) };
    assert_eq!(fast_vecs(), 1);
    let got8: [u32; 8] = core::array::from_fn(|j| got[j].to_bits());
    assert_eq!(
        got8,
        [
            0x0000_0000,
            0x3eb1_016e,
            0x3f57_585c,
            0xbe22_9e90,
            0x3ffa_3042,
            0xbd39_f7b0,
            0xb820_5e4a,
            0xb99d_ab26,
        ]
    );
    assert_eq!(got[8].to_bits(), 50.0_f32.to_bits(), "tail lane 8");

    // SIMD chunk followed by fallback chunk kills fallback prefix i..i+8 -> 0..i+8 overwrite.
    let mut mixed = [-2.0f32; 16];
    mixed[8..].fill(50.0);
    let mut mout = [SENTINEL; 16];
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe { Avx2Backend::gelu(&mixed, &mut mout) };
    assert_eq!(fast_vecs(), 1);
    assert!(mout[..8].iter().all(|v| v.to_bits() == 0xbd39_f7b0));
    assert_eq!(mout[8..], [50.0f32; 8]);

    // 0-ULP witnesses killing every +-1 ULP mutant on exp_f32x8 constants
    // (EXP_POLY_COEFFS[0..=5], LOG2_E, ln2_lo) verified on x86_64 AVX2:
    let exp_w_in: [f32; 8] = [
        f32::from_bits(0xbe27_419a), // kills poly[0]+1, poly[1]-1, poly[2]+1, poly[3]-1, poly[4]+1, poly[5]-1
        f32::from_bits(0xbe41_a0c9), // kills poly[0]-1, poly[1]+1, poly[2]-1, poly[3]+1, poly[4]-1, poly[5]+1
        f32::from_bits(0xbf23_cc45), // kills LOG2_E - 1 ULP
        f32::from_bits(0xbfb2_f46d), // kills LOG2_E + 1 ULP
        f32::from_bits(0xbedc_8baf), // kills ln2_lo + 1 ULP
        f32::from_bits(0xbf9c_3ae5), // kills ln2_lo - 1 ULP
        0.0,
        0.0,
    ];
    let exp_w_bits: [u32; 8] = [
        0xbd91_8e4c,
        0xbda4_96cb,
        0xbe2b_237a,
        0xbde8_8716,
        0xbe13_0954,
        0xbe0b_1dd1,
        0x0000_0000,
        0x0000_0000,
    ];
    let mut exp_w_out = [SENTINEL; 8];
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe { Avx2Backend::gelu(&exp_w_in, &mut exp_w_out) };
    assert_eq!(fast_vecs(), 1);
    for (j, (&got, &want)) in exp_w_out.iter().zip(&exp_w_bits).enumerate() {
        assert_eq!(got.to_bits(), want, "exp_f32x8 witness lane {j}");
    }
}

#[test]
fn avx2_gelu_isolated_1ulp_guard_edges_and_all_255_masks() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    // Exact +-7.3 threshold takes fast path (kills <= -> < and >= -> >).
    let mut edge_out = [SENTINEL; 8];
    reset_fast();
    // SAFETY: AVX2 support verified above and slice lengths match.
    unsafe { Avx2Backend::gelu(&[7.3, -7.3, 7.3, -7.3, 7.3, -7.3, 7.3, -7.3], &mut edge_out) };
    assert_eq!(fast_vecs(), 1, "exact +-7.3 must take fast path");

    // NaN lane driven directly through gelu_avx2_unchecked (bypasses debug contract_pre_gelu!)
    // so _CMP_*_OQ -> _CMP_*_UQ is killed in BOTH debug and release profiles.
    // Note: fallback ScalarBackend::gelu has contract_pre_gelu! in debug builds, so catch_unwind
    // catches the fallback's debug panic after confirming fast_vecs() == 0.
    let mut nan_out = [SENTINEL; 8];
    let nan_in = [f32::NAN, 7.3, -7.3, 0.0, 1.0, -1.0, 0.5, -0.5];
    reset_fast();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe { gelu_avx2_unchecked(&nan_in, &mut nan_out) };
    }));
    assert_eq!(fast_vecs(), 0, "NaN must not take AVX2 fast path");

    let hi_next = f32::from_bits(7.3_f32.to_bits() + 1);
    let lo_next = f32::from_bits((-7.3_f32).to_bits() + 1);
    for &edge in &[hi_next, lo_next, 50.0, -50.0] {
        for lane in 0..8usize {
            let mut v = [0.0f32, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 0.25];
            v[lane] = edge;
            let (mut got, mut exp) = ([SENTINEL; 8], [0.0f32; 8]);
            reset_fast();
            // SAFETY: AVX2 support verified above and slice lengths match.
            unsafe {
                Avx2Backend::gelu(&v, &mut got);
                ScalarBackend::gelu(&v, &mut exp);
            }
            assert_eq!(fast_vecs(), 0, "edge={edge} lane={lane}");
            assert_eq!(got.map(f32::to_bits), exp.map(f32::to_bits));
        }
    }
}

#[test]
fn avx2_gelu_all_255_non_full_masks() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    let hi_next = f32::from_bits(7.3_f32.to_bits() + 1);
    let lo_next = f32::from_bits((-7.3_f32).to_bits() + 1);
    for mask in 0u8..255u8 {
        let mut v = [0.0f32; 8];
        for lane in 0..8usize {
            let mag_in = if lane % 2 == 0 { 7.3 } else { -7.3 };
            let mag_out = if lane % 2 == 0 { hi_next } else { lo_next };
            v[lane] = if (mask >> lane) & 1 == 1 { mag_in } else { mag_out };
        }
        let (mut got, mut exp) = ([SENTINEL; 8], [0.0f32; 8]);
        reset_fast();
        // SAFETY: AVX2 support verified above and slice lengths match.
        unsafe {
            Avx2Backend::gelu(&v, &mut got);
            ScalarBackend::gelu(&v, &mut exp);
        }
        assert_eq!(fast_vecs(), 0, "mask={mask:#04x}");
        assert_eq!(got.map(f32::to_bits), exp.map(f32::to_bits));
    }
}

#[test]
fn avx2_gelu_oversized_result_leaves_tail_untouched() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    let a = [0.0f32, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 0.25, 50.0];
    let mut got = [SENTINEL; 16];
    reset_fast();
    // SAFETY: AVX2 support verified above and result.len() >= a.len().
    unsafe { Avx2Backend::gelu(&a, &mut got) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(got[8].to_bits(), 50.0_f32.to_bits());
    assert_eq!(&got[9..], &[SENTINEL; 7]);
}

fn assert_panics_with(expected: &str, f: impl FnOnce() + std::panic::UnwindSafe) {
    let err = std::panic::catch_unwind(f).expect_err("expected panic");
    let msg = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(msg.contains(expected), "expected panic containing {expected:?}, got {msg:?}");
}

#[test]
fn avx2_gelu_panics_when_result_too_short() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    assert_panics_with("result slice shorter than input", || {
        let a = [0.5f32; 9];
        let mut out = [0.0f32; 8];
        // SAFETY: triggers length assertion before any pointer access.
        unsafe { Avx2Backend::gelu(&a, &mut out) };
    });
}

#[cfg(debug_assertions)]
#[test]
fn avx2_gelu_empty_violates_contract_like_scalar() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    assert_panics_with("Contract gelu: precondition violated", || {
        // SAFETY: AVX2 support verified above.
        unsafe { Avx2Backend::gelu(&[], &mut []) };
    });
}

#[cfg(debug_assertions)]
#[test]
fn avx2_gelu_postcontract_detects_non_finite_result_tail() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    // Finite input passes contract_pre_gelu!(a) and AVX2 fast path; untouched NaN tail in
    // oversized result triggers contract_post_gelu!(result) (kills deleting post-contract).
    assert_panics_with("Contract gelu: postcondition violated", || {
        let a = [0.5f32; 8];
        let mut out = [f32::NAN; 16];
        // SAFETY: AVX2 support verified above and out.len() >= a.len().
        unsafe { Avx2Backend::gelu(&a, &mut out) };
    });
}
