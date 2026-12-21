use super::{sum_kahan, KAHAN_FAST_VECS};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

fn reset_fast() {
    KAHAN_FAST_VECS.with(|v| v.set(0));
}

fn fast_vecs() -> usize {
    KAHAN_FAST_VECS.with(core::cell::Cell::get)
}

#[test]
fn avx2_sum_kahan_matches_scalar_across_lengths_and_tails() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    for len in (0..=25).chain([32, 64]) {
        let a: Vec<f32> = (0..len).map(|i| ((i as f32) - 9.5) * 0.375).collect();
        reset_fast();
        // SAFETY: AVX2 support verified above.
        let got = unsafe { sum_kahan(&a) };
        let exp = unsafe { ScalarBackend::sum_kahan(&a) };
        assert_eq!(fast_vecs(), len / 8, "len={len}");
        let diff = (got - exp).abs();
        let tol = 1e-5_f32 * exp.abs().max(1.0);
        assert!(diff <= tol, "len={len}: got={got} exp={exp} diff={diff}");
    }
    reset_fast();
    // SAFETY: AVX2 support verified above.
    assert_eq!(unsafe { sum_kahan(&[]) }.to_bits(), 0.0_f32.to_bits());
    assert_eq!(fast_vecs(), 0);
}

#[test]
fn avx2_sum_kahan_preserves_low_order_bits_in_all_8_simd_lanes() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // 16_777_216.0 (2^24) has ULP 2.0 in f32, so naive f32 addition drops every 0.25/0.5/0.75.
    // 8-lane AVX2 Kahan must preserve all 8 lanes' compensated sums accurately.
    let mut a = vec![16_777_216.0_f32; 8];
    let step = [0.25_f32, 0.5, 0.75, 0.25, 0.5, 0.75, 0.25, 0.5];
    for _ in 0..1000 {
        a.extend_from_slice(&step);
    }
    reset_fast();
    // SAFETY: AVX2 support verified above.
    let got = unsafe { sum_kahan(&a) };
    assert_eq!(fast_vecs(), 1001);
    let expected: f32 = 8.0 * 16_777_216.0 + 1000.0 * step.iter().sum::<f32>();
    assert_eq!(got.to_bits(), expected.to_bits());
}

#[test]
fn avx2_sum_kahan_merges_lane_compensations_with_correct_sign() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // Each lane accumulates (2^24, 0.25) -> sum = 2^24, c = -0.25.
    // Cancelling +2^24 and -2^24 across lanes isolates -comps[lane]:
    // dropping -comps gives 0.0; flipping to +comps gives -2.0; exact is +2.0.
    let a = [
        16_777_216.0_f32,
        -16_777_216.0,
        16_777_216.0,
        -16_777_216.0,
        16_777_216.0,
        -16_777_216.0,
        16_777_216.0,
        -16_777_216.0,
        0.25,
        0.25,
        0.25,
        0.25,
        0.25,
        0.25,
        0.25,
        0.25,
    ];
    reset_fast();
    // SAFETY: AVX2 support verified above.
    let got = unsafe { sum_kahan(&a) };
    assert_eq!(fast_vecs(), 2);
    assert_eq!(got.to_bits(), 2.0_f32.to_bits());

    // Isolate each of the 8 lanes' residual compensation individually.
    for lane in 0..8usize {
        let mut v = [0.0_f32; 16];
        v[lane] = 16_777_216.0;
        v[(lane + 1) % 8] = -16_777_216.0;
        v[8 + lane] = 0.25;
        reset_fast();
        // SAFETY: AVX2 support verified above.
        let got_lane = unsafe { sum_kahan(&v) };
        assert_eq!(fast_vecs(), 2);
        assert_eq!(got_lane.to_bits(), 0.25_f32.to_bits(), "lane={lane}");
    }
}

#[test]
fn avx2_sum_kahan_tail_uses_kahan_compensation() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // 8 zeros (1 SIMD chunk) + 3-element tail [2^24, 0.75, 0.75].
    // Naive tail sum stays 2^24 (16_777_216.0); Kahan tail advances to 16_777_218.0.
    let a = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 16_777_216.0, 0.75, 0.75];
    reset_fast();
    // SAFETY: AVX2 support verified above.
    let got = unsafe { sum_kahan(&a) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(got.to_bits(), 16_777_218.0_f32.to_bits());

    // Final-return mutant killer: [0; 8, 1.0, 16_777_218.0] ends with sum=16_777_220.0
    // (0x4b80_0002) and c=+2.0 (since |y|>|sum|), so sum-c=16_777_218.0 and sum+c=16_777_222.0
    // both fail this exact bit-pin (matching ScalarBackend::sum_kahan).
    let final_c = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 16_777_218.0];
    reset_fast();
    // SAFETY: AVX2 support verified above.
    let got_fc = unsafe { sum_kahan(&final_c) };
    let exp_fc = unsafe { ScalarBackend::sum_kahan(&final_c) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(got_fc.to_bits(), 16_777_220.0_f32.to_bits());
    assert_eq!(got_fc.to_bits(), exp_fc.to_bits());

    // Horizontal merge order killer: forward merge of [1.0, 16_777_218.0, 0..0] gives
    // 16_777_218.0 (0x4b80_0001), whereas reversed merge gives 16_777_220.0 (0x4b80_0002).
    let order = [1.0_f32, 16_777_218.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    // SAFETY: AVX2 support verified above.
    assert_eq!(unsafe { sum_kahan(&order) }.to_bits(), 16_777_218.0_f32.to_bits());

    // Swapping sums-merge and comps-merge loops killer:
    // sums-before-comps gives 0x4b7f_ffff (16_777_214.0), comps-before-sums gives 0x4b80_0000.
    let comps_order = [
        16_777_216.0_f32,
        0.25,
        -16_777_216.0,
        16_777_214.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.75,
        0.25,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    // SAFETY: AVX2 support verified above.
    assert_eq!(unsafe { sum_kahan(&comps_order) }.to_bits(), 0x4b7f_ffff);

    // Finite SIMD-vs-scalar reassociation pin: SIMD=16_777_226.0 vs Scalar=16_777_224.0.
    let finite_reassoc = [
        16_777_216.0_f32,
        -16_777_216.0,
        16_777_216.0,
        -16_777_216.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        7.0,
        16_777_216.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    // SAFETY: AVX2 support verified above.
    assert_eq!(unsafe { sum_kahan(&finite_reassoc) }.to_bits(), 16_777_226.0_f32.to_bits());
    assert_eq!(
        unsafe { ScalarBackend::sum_kahan(&finite_reassoc) }.to_bits(),
        16_777_224.0_f32.to_bits()
    );
}

#[test]
fn avx2_sum_kahan_non_finite_falls_back_to_scalar_bit_exact() {
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required on x86_64 test runner");
    // Without the !sum.is_finite() fallback, comps[7] = (Inf - 0) - Inf = NaN poisons
    // the horizontal merge and returns NaN instead of ScalarBackend's +Inf/-Inf.
    let pos_inf = [1.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, f32::INFINITY];
    let neg_inf = [1.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, f32::NEG_INFINITY];
    let nan_in = [f32::NAN, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let overflow = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, f32::MAX, f32::MAX];
    // SIMD cancels lane 0 (MAX - MAX) and overflows to +Inf only on tail a[16]=MAX;
    // Scalar overflows at index 1 then poisons c -> NaN. Kills !sum.is_finite() -> sum.is_nan().
    let inf_vs_scalar_nan = [
        f32::MAX,
        f32::MAX,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -f32::MAX,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        f32::MAX,
    ];

    // SAFETY: AVX2 support verified above.
    unsafe {
        assert_eq!(sum_kahan(&pos_inf).to_bits(), ScalarBackend::sum_kahan(&pos_inf).to_bits());
        assert_eq!(sum_kahan(&pos_inf).to_bits(), f32::INFINITY.to_bits());
        assert_eq!(sum_kahan(&neg_inf).to_bits(), ScalarBackend::sum_kahan(&neg_inf).to_bits());
        assert_eq!(sum_kahan(&neg_inf).to_bits(), f32::NEG_INFINITY.to_bits());
        assert!(sum_kahan(&nan_in).is_nan());
        assert_eq!(sum_kahan(&overflow).to_bits(), ScalarBackend::sum_kahan(&overflow).to_bits());
        assert_eq!(sum_kahan(&overflow).to_bits(), f32::INFINITY.to_bits());
        assert!(ScalarBackend::sum_kahan(&inf_vs_scalar_nan).is_nan());
        assert!(sum_kahan(&inf_vs_scalar_nan).is_nan());
    }

    // Kills both unconditional-scalar fallback and `!sum.is_finite() -> !sum.is_normal()`:
    // SIMD cancels +1e20/-1e20 in lane 0, preserves +1.0 in lane 1, and adds tail -1.0 -> 0.0
    // (0.0_f32.is_normal() == false), whereas Scalar loses +1.0 to 1e20 and returns -1.0.
    let zero_vs_scalar_neg1 = [
        1e20_f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1e20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0,
    ];
    reset_fast();
    // SAFETY: AVX2 support verified above.
    let got_z = unsafe { sum_kahan(&zero_vs_scalar_neg1) };
    let exp_z = unsafe { ScalarBackend::sum_kahan(&zero_vs_scalar_neg1) };
    assert_eq!(fast_vecs(), 2);
    assert_eq!(got_z.to_bits(), 0.0_f32.to_bits());
    assert_eq!(exp_z.to_bits(), (-1.0_f32).to_bits());
}
