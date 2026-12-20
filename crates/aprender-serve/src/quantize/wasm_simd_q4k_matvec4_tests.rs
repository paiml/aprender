use super::*;
use crate::quantize::bsum_precompute::precompute_q8k_bsums;

#[test]
fn validate_q4k_matvec4_accepts_valid_and_rejects_all_bad_shapes() {
    assert_eq!(
        validate_q4k_matvec4([144, 1, 256, 1, 1], 256, 1).expect("ok"),
        1
    );
    assert_eq!(
        validate_q4k_matvec4([5 * 2 * 144, 2, 512, 2, 5], 512, 5).expect("ok"),
        2
    );
    // Zero / unaligned dims (128 and 384 kill mutating QK_K 256 -> 128/64/32/16)
    assert!(validate_q4k_matvec4([0, 0, 0, 0, 1], 0, 1).is_err());
    assert!(validate_q4k_matvec4([0, 0, 128, 0, 1], 128, 1).is_err());
    assert!(validate_q4k_matvec4([144, 1, 384, 1, 1], 384, 1).is_err());
    assert!(validate_q4k_matvec4([144, 1, 255, 1, 1], 255, 1).is_err());
    assert!(validate_q4k_matvec4([144, 1, 257, 1, 1], 257, 1).is_err());
    assert!(validate_q4k_matvec4([0, 1, 256, 1, 0], 256, 0).is_err());
    // Shorter and longer w, sc, q, bsums, out
    assert!(validate_q4k_matvec4([287, 2, 512, 2, 1], 512, 1).is_err());
    assert!(validate_q4k_matvec4([289, 2, 512, 2, 1], 512, 1).is_err());
    assert!(validate_q4k_matvec4([288, 1, 512, 2, 1], 512, 1).is_err());
    assert!(validate_q4k_matvec4([288, 3, 512, 2, 1], 512, 1).is_err());
    assert!(validate_q4k_matvec4([288, 2, 256, 2, 1], 512, 1).is_err());
    assert!(validate_q4k_matvec4([288, 2, 768, 2, 1], 512, 1).is_err());
    assert!(validate_q4k_matvec4([288, 2, 512, 1, 1], 512, 1).is_err());
    assert!(validate_q4k_matvec4([288, 2, 512, 3, 1], 512, 1).is_err());
    assert!(validate_q4k_matvec4([576, 2, 512, 2, 1], 512, 2).is_err());
    assert!(validate_q4k_matvec4([576, 2, 512, 2, 3], 512, 2).is_err());
    // Overflow checks killing checked_mul -> wrapping_mul on both multiplications
    let big_out = 1usize << (usize::BITS - 4);
    assert!(validate_q4k_matvec4([0, 1, 256, 1, big_out], 256, big_out).is_err());
    let half = 1usize << (usize::BITS / 2);
    assert!(validate_q4k_matvec4([0, half, half * 256, half, half], half * 256, half).is_err());
}

#[test]
fn fused_q4k_q8k_matvec4_with_bsums_overwrites_nonzero_out_bit_exact() {
    let (in_d, out_d, nsb) = (512, 5, 2);
    let mut w = vec![0u8; out_d * nsb * Q4K_SB_BYTES];
    let f16s: [[u8; 2]; 5] = [
        [0x00, 0x3C],
        [0x00, 0xB8],
        [0x00, 0x34],
        [0x00, 0x40],
        [0x00, 0xBC],
    ];
    for r in 0..out_d {
        for sb in 0..nsb {
            let o = (r * nsb + sb) * Q4K_SB_BYTES;
            let (fd, fm) = (f16s[(r + sb) % 5], f16s[(r + sb + 2) % 5]);
            w[o] = fd[0];
            w[o + 1] = fd[1];
            w[o + 2] = fm[0];
            w[o + 3] = fm[1];
            for s in 0..12 {
                w[o + 4 + s] = (((r * 5 + sb * 11 + s * 7) % 63) + 1) as u8;
            }
            for q in 0..128 {
                let lo = ((r * 3 + sb * 5 + q) & 0x0F) as u8;
                let hi = ((r * 7 + sb * 11 + q * 3) & 0x0F) as u8;
                w[o + 16 + q] = lo | (hi << 4);
            }
        }
    }
    let sc = vec![0.5f32, -0.25f32];
    let q: Vec<i8> = (0..in_d)
        .map(|i| (((i * 29 + 13) % 251) as i32 - 125) as i8)
        .collect();
    let bsums = precompute_q8k_bsums(&q, nsb).expect("bsums ok");
    let mut out = vec![1234.5f32; out_d];
    fused_q4k_q8k_matvec4_with_bsums_into(&w, &sc, &q, &bsums, in_d, out_d, &mut out).expect("ok");

    for r in 0..out_d {
        let mut expected = 0.0f32;
        for sb in 0..nsb {
            let so = (r * nsb + sb) * Q4K_SB_BYTES;
            let d_q8 = read_f16(&w[so..so + 2]) * sc[sb];
            let dmin_q8 = read_f16(&w[so + 2..so + 4]) * sc[sb];
            let mut sc_b = [0u8; 12];
            sc_b.copy_from_slice(&w[so + 4..so + 16]);
            for chunk in 0..4 {
                let (j, q_off, is) = (chunk * 64, chunk * 32, chunk * 2);
                let (sc1, m1) = extract_scale_min(&sc_b, is);
                let (sc2, m2) = extract_scale_min(&sc_b, is + 1);
                let (mut s_lo, mut s_hi) = (0i32, 0i32);
                for l in 0..32 {
                    let byte = w[so + 16 + q_off + l];
                    s_lo += i32::from(byte & 0x0F) * i32::from(q[sb * QK_K + j + l]);
                    s_hi += i32::from(byte >> 4) * i32::from(q[sb * QK_K + j + 32 + l]);
                }
                expected += d_q8 * (sc1 * s_lo as f32 + sc2 * s_hi as f32)
                    - dmin_q8 * (m1 * bsums[sb][is] as f32 + m2 * bsums[sb][is + 1] as f32);
            }
        }
        assert_eq!(out[r].to_bits(), expected.to_bits());
    }
    assert!(
        fused_q4k_q8k_matvec4_with_bsums_into(&w, &sc, &q, &bsums, in_d, out_d + 1, &mut out)
            .is_err()
    );
    let mut short_out = vec![0.0f32; out_d - 1];
    assert!(fused_q4k_q8k_matvec4_with_bsums_into(
        &w,
        &sc,
        &q,
        &bsums,
        in_d,
        out_d,
        &mut short_out
    )
    .is_err());
    let mut long_out = vec![0.0f32; out_d + 1];
    assert!(
        fused_q4k_q8k_matvec4_with_bsums_into(&w, &sc, &q, &bsums, in_d, out_d, &mut long_out)
            .is_err()
    );
}
