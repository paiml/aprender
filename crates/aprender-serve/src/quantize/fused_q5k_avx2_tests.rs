use super::{fused_q5k_dot, fused_q5k_dot_simd, Q5K_AVX2_CALLS};
use crate::quantize::types::QK_K;

const SB: usize = 176;

fn reset_calls() {
    Q5K_AVX2_CALLS.with(|c| c.set(0));
}

fn avx2_calls() -> usize {
    Q5K_AVX2_CALLS.with(core::cell::Cell::get)
}

fn has_avx2_fma() -> bool {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        true
    } else {
        eprintln!("skipping AVX2+FMA Q5_K test: CPU lacks avx2/fma");
        false
    }
}

#[test]
fn q5k_avx2_matches_scalar_across_superblock_counts() {
    if !has_avx2_fma() {
        return;
    }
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
    if !has_avx2_fma() {
        return;
    }
    // Single superblock: d = 1.0 (0x3C00), dmin = 0.5 (0x3800).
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
fn q5k_avx2_fma_rounding_hsum_order_and_special_inputs() {
    if !has_avx2_fma() {
        return;
    }
    // 1. 0-ULP FMA-vs-mul+add killer: FMA gives 0xc774_75ca, unfused mul+add gives 0xc774_75cc.
    let mut sb_fma = [0u8; SB];
    sb_fma[0..2].copy_from_slice(&0x34CDu16.to_le_bytes()); // d = 0.30004883
    sb_fma[2..4].copy_from_slice(&0x3266u16.to_le_bytes()); // dmin = 0.19995117
    for j in 4..SB {
        sb_fma[j] = ((j * 41 + 7) & 0xFF) as u8;
    }
    let mut act_fma = [0.0f32; QK_K];
    for (i, slot) in act_fma.iter_mut().enumerate() {
        *slot = ((i as f32) * 0.137_123 - 17.3) * if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    assert_eq!(
        fused_q5k_dot_simd(&sb_fma, &act_fma).unwrap().to_bits(),
        0xc774_75ca
    );

    // 2. Horizontal-sum order killer: tree (s0+s2)+(s1+s3) cancels +1e8/-1e8 -> 2.0,
    //    whereas sequential ((s0+s1)+s2)+s3 drops 1.0 into 1e8 -> 1.0.
    let mut sb_ord = [0u8; SB];
    sb_ord[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0, dmin = 0.0
    sb_ord[4] = 1; // sc[0] = 1
    sb_ord[48..52].copy_from_slice(&[1, 1, 1, 1]); // q5[0..4] = 1
    let mut act_ord = [0.0f32; QK_K];
    act_ord[0..4].copy_from_slice(&[1e8, 1.0, -1e8, 1.0]);
    assert_eq!(
        fused_q5k_dot_simd(&sb_ord, &act_ord).unwrap().to_bits(),
        2.0_f32.to_bits()
    );

    // 3. Special inputs: NaN, +Inf, and subnormal activations.
    let mut act_nan = [0.0f32; QK_K];
    act_nan[0] = f32::NAN;
    assert!(fused_q5k_dot_simd(&sb_ord, &act_nan).unwrap().is_nan());

    let mut act_inf = [0.0f32; QK_K];
    act_inf[0] = f32::INFINITY;
    assert_eq!(
        fused_q5k_dot_simd(&sb_ord, &act_inf).unwrap(),
        f32::INFINITY
    );

    let mut act_sub = [0.0f32; QK_K];
    act_sub[0] = f32::from_bits(1);
    assert_eq!(
        fused_q5k_dot_simd(&sb_ord, &act_sub).unwrap().to_bits(),
        fused_q5k_dot(&sb_ord, &act_sub).unwrap().to_bits()
    );
}

#[test]
fn q5k_avx2_rejects_invalid_shapes() {
    if !has_avx2_fma() {
        return;
    }
    let act = [1.0f32; QK_K];
    assert!(fused_q5k_dot_simd(&[0u8; SB + 1], &act).is_err());
    assert!(fused_q5k_dot_simd(&[0u8; SB], &act[..QK_K - 1]).is_err());
    assert!(fused_q5k_dot_simd(&[0u8; SB], &[1.0f32; QK_K + 1]).is_err());
}
