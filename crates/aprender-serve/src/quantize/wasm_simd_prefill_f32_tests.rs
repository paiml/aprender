use super::*;
use crate::quantize::{fused_q4k_dot_simd, fused_q6k_dot_simd};

fn make_q6k_blocks(num_sb: usize) -> Vec<u8> {
    let mut data = vec![0u8; num_sb * Q6K_SB_BYTES];
    for sb in 0..num_sb {
        let base = sb * Q6K_SB_BYTES;
        for i in 0..192 {
            data[base + i] = ((sb * 37 + i * 13 + 7) & 0xFF) as u8;
        }
        for i in 0..16 {
            let s = ((sb * 5 + i * 3) as i8).wrapping_sub(20);
            data[base + 192 + i] = s as u8;
        }
        // f16 0.25 = 0x3400
        let d_bits: u16 = 0x3400;
        data[base + 208..base + 210].copy_from_slice(&d_bits.to_le_bytes());
    }
    data
}

fn make_q4k_blocks(num_sb: usize) -> Vec<u8> {
    let mut data = vec![0u8; num_sb * Q4K_SB_BYTES];
    for sb in 0..num_sb {
        let base = sb * Q4K_SB_BYTES;
        // f16 d = 0.5 (0x3800), dmin = 0.125 (0x3000)
        data[base..base + 2].copy_from_slice(&0x3800u16.to_le_bytes());
        data[base + 2..base + 4].copy_from_slice(&0x3000u16.to_le_bytes());
        for i in 0..12 {
            data[base + 4 + i] = ((sb * 19 + i * 11 + 5) & 0x3F) as u8;
        }
        for i in 0..128 {
            data[base + 16 + i] = ((sb * 29 + i * 17 + 3) & 0xFF) as u8;
        }
    }
    data
}

fn make_acts(num_sb: usize, seed: usize) -> Vec<f32> {
    (0..num_sb * QK_K)
        .map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) * 0.03125)
        .collect()
}

#[test]
fn validate_kquant_f32_dot4_accepts_empty_and_multi_sb() {
    let empty: [f32; 0] = [];
    assert_eq!(
        validate_kquant_f32_dot4(0, Q6K_SB_BYTES, [&empty; 4], "Q6_K").expect("empty ok"),
        0
    );
    let a = vec![0.0f32; 3 * QK_K];
    assert_eq!(
        validate_kquant_f32_dot4(3 * Q4K_SB_BYTES, Q4K_SB_BYTES, [&a, &a, &a, &a], "Q4_K")
            .expect("3 sb ok"),
        3
    );
}

#[test]
fn validate_kquant_f32_dot4_rejects_bad_shapes() {
    let a = vec![0.0f32; QK_K];
    let short = vec![0.0f32; QK_K - 1];
    assert!(validate_kquant_f32_dot4(Q6K_SB_BYTES, 0, [&a; 4], "Q6_K").is_err());
    assert!(validate_kquant_f32_dot4(Q6K_SB_BYTES - 1, Q6K_SB_BYTES, [&a; 4], "Q6_K").is_err());
    assert!(validate_kquant_f32_dot4(Q4K_SB_BYTES + 1, Q4K_SB_BYTES, [&a; 4], "Q4_K").is_err());
    // Reject each of the 4 token slots independently
    assert!(
        validate_kquant_f32_dot4(Q6K_SB_BYTES, Q6K_SB_BYTES, [&short, &a, &a, &a], "Q6_K").is_err()
    );
    assert!(
        validate_kquant_f32_dot4(Q6K_SB_BYTES, Q6K_SB_BYTES, [&a, &short, &a, &a], "Q6_K").is_err()
    );
    assert!(
        validate_kquant_f32_dot4(Q6K_SB_BYTES, Q6K_SB_BYTES, [&a, &a, &short, &a], "Q6_K").is_err()
    );
    assert!(
        validate_kquant_f32_dot4(Q6K_SB_BYTES, Q6K_SB_BYTES, [&a, &a, &a, &short], "Q6_K").is_err()
    );
}

#[test]
fn fused_q6k_f32_dot4_matches_single_token_dot() {
    let q6k = make_q6k_blocks(4);
    let a0 = make_acts(4, 1);
    let a1 = make_acts(4, 2);
    let a2 = make_acts(4, 3);
    let a3 = make_acts(4, 4);
    let got = fused_q6k_f32_dot4(&q6k, [&a0, &a1, &a2, &a3]).expect("q6k dot4 ok");
    let refs = [
        fused_q6k_dot_simd(&q6k, &a0).expect("ref0"),
        fused_q6k_dot_simd(&q6k, &a1).expect("ref1"),
        fused_q6k_dot_simd(&q6k, &a2).expect("ref2"),
        fused_q6k_dot_simd(&q6k, &a3).expect("ref3"),
    ];
    for t in 0..4 {
        let diff = (got[t] - refs[t]).abs();
        assert!(
            diff < 1e-4,
            "Q6_K token {t}: got={} ref={} diff={diff}",
            got[t],
            refs[t]
        );
    }
    // Empty input returns exact zeros
    let empty: [f32; 0] = [];
    assert_eq!(
        fused_q6k_f32_dot4(&[], [&empty; 4]).expect("empty"),
        [0.0; 4]
    );
}

#[test]
fn fused_q4k_f32_dot4_matches_single_token_dot() {
    let q4k = make_q4k_blocks(4);
    let a0 = make_acts(4, 5);
    let a1 = make_acts(4, 6);
    let a2 = make_acts(4, 7);
    let a3 = make_acts(4, 8);
    let got = fused_q4k_f32_dot4(&q4k, [&a0, &a1, &a2, &a3]).expect("q4k dot4 ok");
    let refs = [
        fused_q4k_dot_simd(&q4k, &a0).expect("ref0"),
        fused_q4k_dot_simd(&q4k, &a1).expect("ref1"),
        fused_q4k_dot_simd(&q4k, &a2).expect("ref2"),
        fused_q4k_dot_simd(&q4k, &a3).expect("ref3"),
    ];
    for t in 0..4 {
        let diff = (got[t] - refs[t]).abs();
        assert!(
            diff < 1e-4,
            "Q4_K token {t}: got={} ref={} diff={diff}",
            got[t],
            refs[t]
        );
    }
    let empty: [f32; 0] = [];
    assert_eq!(
        fused_q4k_f32_dot4(&[], [&empty; 4]).expect("empty"),
        [0.0; 4]
    );
}
