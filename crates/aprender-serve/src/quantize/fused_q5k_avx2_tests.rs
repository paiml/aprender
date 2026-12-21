use super::{fused_q5k_dot, fused_q5k_dot_simd, Q5K_AVX2_CALLS};
use crate::quantize::types::QK_K;

const SB: usize = 176;

fn reset_calls() {
    Q5K_AVX2_CALLS.with(|c| c.set(0));
}

fn avx2_calls() -> usize {
    Q5K_AVX2_CALLS.with(core::cell::Cell::get)
}

#[test]
fn q5k_avx2_matches_scalar_across_superblock_counts() {
    assert!(
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
        "AVX2+FMA required on x86_64 test runner"
    );
    for nsb in [0usize, 1, 2, 3, 4] {
        let mut data = vec![0u8; nsb * SB];
        for s in 0..nsb {
            let b = s * SB;
            data[b] = 0x00;
            data[b + 1] = 0x38; // d = 0.5
            data[b + 2] = 0x00;
            data[b + 3] = 0x34; // dmin = 0.25
            for j in 4..SB {
                data[b + j] = ((s * 53 + j * 37 + 19) & 0xFF) as u8;
            }
        }
        let act: Vec<f32> = (0..nsb * QK_K)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.125)
            .collect();
        reset_calls();
        let got = fused_q5k_dot_simd(&data, &act).unwrap();
        assert_eq!(avx2_calls(), 1, "nsb={nsb}");
        let want = fused_q5k_dot(&data, &act).unwrap();
        let tol = 1e-5_f32 * want.abs().max(1.0);
        assert!(
            (got - want).abs() <= tol,
            "nsb={nsb}: got={got} want={want}"
        );
    }
}

#[test]
fn q5k_avx2_hand_computed_literal_and_isolated_qh_bits_0_to_7() {
    assert!(
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
        "AVX2+FMA required on x86_64 test runner"
    );
    // Single superblock: d = 1.0 (0x3C00), dmin = 0.5 (0x3800).
    // scales[0..4] = [0x41, 0x82, 0xC3, 0x44] -> sc[0..4] = [1, 2, 3, 4],
    //   high bits (>>6)<<4 for sc[4..8] = [16, 32, 48, 16].
    // scales[4..8] = [0x01, 0x02, 0x03, 0x04] -> min[0..4] = [1, 2, 3, 4],
    //   high bits for min[4..8] = [0, 0, 0, 0].
    // scales[8..12] = [0x11, 0x22, 0x33, 0x44] -> sc[4..8] = [17, 34, 51, 20],
    //   min[4..8] = [1, 2, 3, 4].
    let mut sb = [0u8; SB];
    sb[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
    sb[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin = 0.5
    sb[4..16].copy_from_slice(&[
        0x41, 0x82, 0xC3, 0x44, 0x01, 0x02, 0x03, 0x04, 0x11, 0x22, 0x33, 0x44,
    ]);
    // Pure dmin test (qs = 0, qh = 0, act = 1.0):
    // sum_{sub=0..8} (-0.5 * min[sub] * 32) = -16 * (1+2+3+4+1+2+3+4) = -320.0.
    let ones = [1.0f32; QK_K];
    reset_calls();
    let dmin_only = fused_q5k_dot_simd(&sb, &ones).unwrap();
    assert_eq!(avx2_calls(), 1);
    assert_eq!(dmin_only.to_bits(), (-320.0_f32).to_bits());

    // Isolate each of the 8 qh bit positions (sub = 0..8) on lane l = sub * 3 + 1:
    // toggling bit `sub` in qh[l] adds +16.0 * d * sc[sub] * 1.0 to the dot product.
    let sc_expected = [1.0f32, 2.0, 3.0, 4.0, 17.0, 34.0, 51.0, 20.0];
    for sub in 0..8usize {
        let mut sb_bit = sb;
        let l = sub * 3 + 1;
        sb_bit[16 + l] = 1u8 << sub;
        let got = fused_q5k_dot_simd(&sb_bit, &ones).unwrap();
        let expected = -320.0 + 16.0 * sc_expected[sub];
        assert_eq!(got.to_bits(), expected.to_bits(), "qh bit sub={sub}");
    }
}

#[test]
fn q5k_avx2_rejects_invalid_shapes() {
    assert!(
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
        "AVX2+FMA required on x86_64 test runner"
    );
    let act = [1.0f32; QK_K];
    assert!(fused_q5k_dot_simd(&[0u8; SB + 1], &act).is_err());
    assert!(fused_q5k_dot_simd(&[0u8; SB], &act[..QK_K - 1]).is_err());
    assert!(fused_q5k_dot_simd(&[0u8; SB], &[1.0f32; QK_K + 1]).is_err());
}
