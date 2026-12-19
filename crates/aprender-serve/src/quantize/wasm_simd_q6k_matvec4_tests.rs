use super::*;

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

fn ref_q6k_sb(sb_bytes: &[u8], act: &[f32]) -> f32 {
    let d = read_f16(&sb_bytes[208..210]);
    let mut sb_sum = 0.0f32;
    for idx in 0..2 {
        let (ql, qh, sc, a) = (
            &sb_bytes[64 * idx..],
            &sb_bytes[128 + 32 * idx..],
            &sb_bytes[192 + 8 * idx..],
            &act[128 * idx..],
        );
        for is in 0..2 {
            let (off, mut s) = (is * 16, [0.0f32; 4]);
            for l in 0..16 {
                let (l0, l1, h0) = (ql[off + l], ql[off + 32 + l], qh[off + l]);
                s[0] += f32::from(((l0 & 0x0F) | ((h0 & 3) << 4)) as i8 - 32) * a[off + l];
                s[1] +=
                    f32::from(((l1 & 0x0F) | (((h0 >> 2) & 3) << 4)) as i8 - 32) * a[off + 32 + l];
                s[2] +=
                    f32::from(((l0 >> 4) | (((h0 >> 4) & 3) << 4)) as i8 - 32) * a[off + 64 + l];
                s[3] += f32::from(((l1 >> 4) | ((h0 >> 6) << 4)) as i8 - 32) * a[off + 96 + l];
            }
            for j in 0..4 {
                sb_sum += f32::from(sc[is + 2 * j] as i8) * s[j];
            }
        }
    }
    d * sb_sum
}

#[test]
fn fused_q6k_matvec4_overwrites_nonzero_out_and_matches_reference() {
    let (in_d, out_d, nsb) = (512, 5, 2);
    let w = build_q6k_fixture(out_d, nsb);
    let act: Vec<f32> = (0..in_d)
        .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.03125)
        .collect();
    let mut out = vec![1234.5f32; out_d];
    fused_q6k_matvec4_into(&w, &act, in_d, out_d, &mut out).expect("ok");

    for r in 0..out_d {
        let mut expected = 0.0f32;
        for sb in 0..nsb {
            let so = (r * nsb + sb) * Q6K_SB_BYTES;
            expected += ref_q6k_sb(&w[so..so + Q6K_SB_BYTES], &act[sb * QK_K..]);
        }
        assert_eq!(out[r].to_bits(), expected.to_bits());
    }
    // Public entry point rejects mismatched out_d and short/long out with valid w/act
    assert!(fused_q6k_matvec4_into(&w, &act, in_d, out_d + 1, &mut out).is_err());
    let mut short_out = vec![0.0f32; out_d - 1];
    assert!(fused_q6k_matvec4_into(&w, &act, in_d, out_d, &mut short_out).is_err());
    let mut long_out = vec![0.0f32; out_d + 1];
    assert!(fused_q6k_matvec4_into(&w, &act, in_d, out_d, &mut long_out).is_err());
}
