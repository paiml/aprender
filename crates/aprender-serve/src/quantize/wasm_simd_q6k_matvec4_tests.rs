use super::*;
use crate::quantize::dequant::dequantize_q6_k;

#[test]
fn validate_q6k_matvec4_accepts_valid_and_rejects_all_bad_shapes() {
    assert_eq!(validate_q6k_matvec4([210, 256, 1], 256, 1).expect("ok"), 1);
    assert_eq!(
        validate_q6k_matvec4([5 * 2 * 210, 512, 5], 512, 5).expect("ok"),
        2
    );
    // Zero / unaligned dims (128 and 384 kill mutating QK_K 256 -> 128/64/32/16)
    assert!(validate_q6k_matvec4([0, 0, 1], 0, 1).is_err());
    assert!(validate_q6k_matvec4([0, 128, 1], 128, 1).is_err());
    assert!(validate_q6k_matvec4([210, 384, 1], 384, 1).is_err());
    assert!(validate_q6k_matvec4([210, 255, 1], 255, 1).is_err());
    assert!(validate_q6k_matvec4([210, 257, 1], 257, 1).is_err());
    assert!(validate_q6k_matvec4([0, 256, 0], 256, 0).is_err());
    // Shorter and longer w, act, out
    assert!(validate_q6k_matvec4([419, 512, 1], 512, 1).is_err());
    assert!(validate_q6k_matvec4([421, 512, 1], 512, 1).is_err());
    assert!(validate_q6k_matvec4([420, 256, 1], 512, 1).is_err());
    assert!(validate_q6k_matvec4([420, 768, 1], 512, 1).is_err());
    assert!(validate_q6k_matvec4([840, 512, 1], 512, 2).is_err());
    assert!(validate_q6k_matvec4([840, 512, 3], 512, 2).is_err());
    // Overflow checks killing checked_mul -> wrapping_mul on both multiplications
    let big_out = 1usize << (usize::BITS - 4);
    assert!(validate_q6k_matvec4([0, 256, big_out], 256, big_out).is_err());
    let half = 1usize << (usize::BITS / 2);
    assert!(validate_q6k_matvec4([0, half * 256, half], half * 256, half).is_err());
}

fn build_q6k_fixture(out_d: usize, nsb: usize) -> Vec<u8> {
    let mut w = vec![0u8; out_d * nsb * Q6K_SB_BYTES];
    let f16s: [[u8; 2]; 5] = [
        [0x00, 0x3C], // 1.0
        [0x00, 0xB8], // -0.5
        [0x00, 0x34], // 0.25
        [0x00, 0x40], // 2.0
        [0x00, 0xBC], // -1.0
    ];
    for r in 0..out_d {
        for sb in 0..nsb {
            let o = (r * nsb + sb) * Q6K_SB_BYTES;
            for i in 0..128 {
                w[o + i] = ((r * 13 + sb * 7 + i * 5) & 0xFF) as u8;
            }
            for i in 0..64 {
                w[o + 128 + i] = ((r * 17 + sb * 11 + i * 9) & 0xFF) as u8;
            }
            for s in 0..16 {
                let sc_val = (((r * 5 + sb * 9 + s * 7) % 31) as i32 - 15) as i8;
                w[o + 192 + s] = sc_val as u8;
            }
            let fd = f16s[(r + sb) % 5];
            w[o + 208] = fd[0];
            w[o + 209] = fd[1];
        }
    }
    w
}

#[test]
fn fused_q6k_matvec4_overwrites_nonzero_out_and_matches_dequantize_q6_k() {
    let (in_d, out_d, nsb) = (512, 5, 2);
    let rb = nsb * Q6K_SB_BYTES;
    let w = build_q6k_fixture(out_d, nsb);
    let act: Vec<f32> = (0..in_d)
        .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.03125)
        .collect();
    let mut out = vec![1234.5f32; out_d];
    fused_q6k_matvec4_into(&w, &act, in_d, out_d, &mut out).expect("ok");

    for r in 0..out_d {
        let deq = dequantize_q6_k(&w[r * rb..(r + 1) * rb]).expect("dequant ok");
        let expected: f32 = deq.iter().zip(&act).map(|(x, y)| x * y).sum();
        let diff = (out[r] - expected).abs();
        assert!(
            diff < 1e-3,
            "row {r}: got {}, expected {expected}, diff {diff}",
            out[r]
        );
    }
    // Public entry point rejects mismatched out_d and short/long out with valid w/act
    assert!(fused_q6k_matvec4_into(&w, &act, in_d, out_d + 1, &mut out).is_err());
    let mut short_out = vec![0.0f32; out_d - 1];
    assert!(fused_q6k_matvec4_into(&w, &act, in_d, out_d, &mut short_out).is_err());
    let mut long_out = vec![0.0f32; out_d + 1];
    assert!(fused_q6k_matvec4_into(&w, &act, in_d, out_d, &mut long_out).is_err());
}
