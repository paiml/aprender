use super::*;
use crate::quantize::fused_q5k_dot_simd;

fn make_q5k_blocks(num_sb: usize) -> Vec<u8> {
    let mut data = vec![0u8; num_sb * Q5K_SB_BYTES];
    for sb in 0..num_sb {
        let off = sb * Q5K_SB_BYTES;
        data[off..off + 2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        data[off + 2..off + 4].copy_from_slice(&0x3000u16.to_le_bytes()); // dmin = 0.125
        for i in 0..12 {
            data[off + 4 + i] = ((sb * 19 + i * 11 + 5) & 0x3F) as u8;
        }
        for i in 16..Q5K_SB_BYTES {
            data[off + i] = ((sb * 29 + i * 17 + 3) & 0xFF) as u8;
        }
    }
    data
}

fn make_q8_0_blocks(num_blk: usize) -> Vec<u8> {
    let mut data = vec![0u8; num_blk * Q8_0_BLK_BYTES];
    for blk in 0..num_blk {
        let off = blk * Q8_0_BLK_BYTES;
        data[off..off + 2].copy_from_slice(&0x3400u16.to_le_bytes()); // d = 0.25
        for i in 0..Q8_0_BLK_ELEMS {
            data[off + 2 + i] = (((blk * 13 + i * 7) as i8).wrapping_sub(64)) as u8;
        }
    }
    data
}

fn make_acts(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) * 0.03125)
        .collect()
}

#[test]
fn validate_batched_f32_inputs_accepts_empty_and_valid() {
    let empty: [f32; 0] = [];
    assert_eq!(
        validate_batched_f32_inputs(0, Q5K_SB_BYTES, QK_K, [&empty; 4], "Q5_K").expect("empty"),
        0
    );
    let a = vec![0.0f32; 4 * Q8_0_BLK_ELEMS];
    assert_eq!(
        validate_batched_f32_inputs(
            4 * Q8_0_BLK_BYTES,
            Q8_0_BLK_BYTES,
            Q8_0_BLK_ELEMS,
            [&a; 4],
            "Q8_0"
        )
        .expect("valid"),
        4
    );
}

#[test]
fn validate_batched_f32_inputs_rejects_bad_shapes() {
    let empty: [f32; 0] = [];
    let a = vec![0.0f32; QK_K];
    let short = vec![0.0f32; QK_K - 1];
    let unaligned_act = vec![0.0f32; QK_K + 10];
    let longer_act = vec![0.0f32; 2 * QK_K];
    assert!(validate_batched_f32_inputs(0, 0, QK_K, [&empty; 4], "Q5_K").is_err());
    assert!(validate_batched_f32_inputs(0, Q5K_SB_BYTES, 0, [&empty; 4], "Q5_K").is_err());
    assert!(validate_batched_f32_inputs(Q5K_SB_BYTES, 0, QK_K, [&a; 4], "Q5_K").is_err());
    assert!(validate_batched_f32_inputs(Q5K_SB_BYTES, Q5K_SB_BYTES, 0, [&a; 4], "Q5_K").is_err());
    assert!(
        validate_batched_f32_inputs(Q5K_SB_BYTES - 1, Q5K_SB_BYTES, QK_K, [&a; 4], "Q5_K").is_err()
    );
    assert!(
        validate_batched_f32_inputs(Q5K_SB_BYTES + 1, Q5K_SB_BYTES, QK_K, [&a; 4], "Q5_K").is_err()
    );
    assert!(validate_batched_f32_inputs(
        Q5K_SB_BYTES,
        Q5K_SB_BYTES,
        QK_K,
        [&unaligned_act, &a, &a, &a],
        "Q5_K"
    )
    .is_err());
    assert!(validate_batched_f32_inputs(
        Q5K_SB_BYTES,
        Q5K_SB_BYTES,
        QK_K,
        [&longer_act, &a, &a, &a],
        "Q5_K"
    )
    .is_err());
    // Shorter aligned multiples (num_blk=2, act=1 block) kill `!=` -> `>` mutant for both kernels
    assert!(
        validate_batched_f32_inputs(2 * Q5K_SB_BYTES, Q5K_SB_BYTES, QK_K, [&a; 4], "Q5_K").is_err()
    );
    assert!(fused_q5k_f32_dot4(&vec![0u8; 2 * Q5K_SB_BYTES], [&a; 4]).is_err());
    let q8_one = vec![0.0f32; Q8_0_BLK_ELEMS];
    assert!(validate_batched_f32_inputs(
        2 * Q8_0_BLK_BYTES,
        Q8_0_BLK_BYTES,
        Q8_0_BLK_ELEMS,
        [&q8_one; 4],
        "Q8_0"
    )
    .is_err());
    assert!(fused_q8_0_f32_dot4(&vec![0u8; 2 * Q8_0_BLK_BYTES], [&q8_one; 4]).is_err());
    assert!(validate_batched_f32_inputs(
        Q5K_SB_BYTES,
        Q5K_SB_BYTES,
        QK_K,
        [&short, &a, &a, &a],
        "Q5_K"
    )
    .is_err());
    assert!(validate_batched_f32_inputs(
        Q5K_SB_BYTES,
        Q5K_SB_BYTES,
        QK_K,
        [&a, &short, &a, &a],
        "Q5_K"
    )
    .is_err());
    assert!(validate_batched_f32_inputs(
        Q5K_SB_BYTES,
        Q5K_SB_BYTES,
        QK_K,
        [&a, &a, &short, &a],
        "Q5_K"
    )
    .is_err());
    assert!(validate_batched_f32_inputs(
        Q5K_SB_BYTES,
        Q5K_SB_BYTES,
        QK_K,
        [&a, &a, &a, &short],
        "Q5_K"
    )
    .is_err());
}

#[test]
fn fused_q5k_f32_dot4_matches_single_token_dot() {
    let q5k = make_q5k_blocks(4);
    let a0 = make_acts(4 * QK_K, 1);
    let a1 = make_acts(4 * QK_K, 2);
    let a2 = make_acts(4 * QK_K, 3);
    let a3 = make_acts(4 * QK_K, 4);
    let got = fused_q5k_f32_dot4(&q5k, [&a0, &a1, &a2, &a3]).expect("q5k dot4");
    for (t, act) in [&a0, &a1, &a2, &a3].iter().enumerate() {
        let r = fused_q5k_dot_simd(&q5k, act).expect("ref");
        assert!(
            (got[t] - r).abs() < 1e-4,
            "Q5_K token {t}: got={} ref={r}",
            got[t]
        );
    }
    let empty: [f32; 0] = [];
    assert_eq!(
        fused_q5k_f32_dot4(&[], [&empty; 4]).expect("empty"),
        [0.0; 4]
    );
}

#[test]
fn fused_q8_0_f32_dot4_matches_scalar_reference() {
    let q8 = make_q8_0_blocks(16);
    let a0 = make_acts(16 * Q8_0_BLK_ELEMS, 5);
    let a1 = make_acts(16 * Q8_0_BLK_ELEMS, 6);
    let a2 = make_acts(16 * Q8_0_BLK_ELEMS, 7);
    let a3 = make_acts(16 * Q8_0_BLK_ELEMS, 8);
    let got = fused_q8_0_f32_dot4(&q8, [&a0, &a1, &a2, &a3]).expect("q8_0 dot4");
    for (t, act) in [&a0, &a1, &a2, &a3].iter().enumerate() {
        let mut r = 0.0f32;
        for blk in 0..16 {
            let off = blk * Q8_0_BLK_BYTES;
            let sc = crate::quantize::simd::read_f16(&q8[off..off + 2]);
            let mut s = 0.0f32;
            for i in 0..Q8_0_BLK_ELEMS {
                s += (q8[off + 2 + i] as i8) as f32 * act[blk * Q8_0_BLK_ELEMS + i];
            }
            r += sc * s;
        }
        assert!(
            (got[t] - r).abs() < 1e-4,
            "Q8_0 token {t}: got={} ref={r}",
            got[t]
        );
    }
    let empty: [f32; 0] = [];
    assert_eq!(
        fused_q8_0_f32_dot4(&[], [&empty; 4]).expect("empty"),
        [0.0; 4]
    );
}
