use super::*;

#[test]
fn validate_matvec4_accepts_valid_and_rejects_all_bad_shapes() {
    assert_eq!(
        validate_matvec4([34, 1, 32, 1], 32, 1, Q8_0_BYTES).expect("ok"),
        1
    );
    assert_eq!(
        validate_matvec4([5 * 2 * 18, 2, 64, 5], 64, 5, Q4_0_BYTES).expect("ok"),
        2
    );
    // Zero / unaligned dims and blk_bytes (w=0 with blk=0 specifically kills deleting `blk == 0`)
    assert!(validate_matvec4([34, 1, 32, 1], 32, 1, 0).is_err());
    assert!(validate_matvec4([0, 1, 32, 1], 32, 1, 0).is_err());
    assert!(validate_matvec4([0, 0, 0, 1], 0, 1, Q8_0_BYTES).is_err());
    assert!(validate_matvec4([34, 1, 31, 1], 31, 1, Q8_0_BYTES).is_err());
    assert!(validate_matvec4([34, 1, 33, 1], 33, 1, Q8_0_BYTES).is_err());
    // 16 mod 32 kills mutating Q8_0_ELEMS (32) -> 16/8/4/2
    assert!(validate_matvec4([0, 0, 16, 1], 16, 1, Q8_0_BYTES).is_err());
    assert!(validate_matvec4([34, 1, 48, 1], 48, 1, Q8_0_BYTES).is_err());
    assert!(validate_matvec4([0, 1, 32, 0], 32, 0, Q8_0_BYTES).is_err());
    // Shorter and longer w, sc, q, out (kills != -> < and != -> >)
    assert!(validate_matvec4([67, 2, 64, 1], 64, 1, Q8_0_BYTES).is_err());
    assert!(validate_matvec4([69, 2, 64, 1], 64, 1, Q8_0_BYTES).is_err());
    assert!(validate_matvec4([68, 1, 64, 1], 64, 1, Q8_0_BYTES).is_err());
    assert!(validate_matvec4([68, 3, 64, 1], 64, 1, Q8_0_BYTES).is_err());
    assert!(validate_matvec4([68, 2, 32, 1], 64, 1, Q8_0_BYTES).is_err());
    assert!(validate_matvec4([68, 2, 96, 1], 64, 1, Q8_0_BYTES).is_err());
    assert!(validate_matvec4([136, 2, 64, 1], 64, 2, Q8_0_BYTES).is_err());
    assert!(validate_matvec4([136, 2, 64, 3], 64, 2, Q8_0_BYTES).is_err());
}

#[test]
fn fused_q8_0_matvec4_matches_reference_bit_exact_including_tail_row() {
    let (in_dim, out_dim, nb) = (64, 5, 2);
    let mut w = vec![0u8; out_dim * nb * Q8_0_BYTES];
    // f16 1.0 = 0x3C00, -0.5 = 0xB800, 0.25 = 0x3400
    let f16s: [[u8; 2]; 5] = [
        [0x00, 0x3C],
        [0x00, 0xB8],
        [0x00, 0x34],
        [0x00, 0x40], // 2.0
        [0x00, 0xBC], // -1.0
    ];
    for r in 0..out_dim {
        for b in 0..nb {
            let o = (r * nb + b) * Q8_0_BYTES;
            let f = f16s[(r + b) % 5];
            w[o] = f[0];
            w[o + 1] = f[1];
            for j in 0..32 {
                let qv = (((r * 17 + b * 11 + j * 7) % 251) as i32 - 125) as i8;
                w[o + 2 + j] = qv as u8;
            }
        }
    }
    let sc = vec![0.5f32, -0.25f32];
    let q: Vec<i8> = (0..in_dim)
        .map(|i| (((i * 13 + 5) % 200) as i32 - 100) as i8)
        .collect();
    let mut out = vec![0.0f32; out_dim];
    fused_q8_0_q8_0_matvec4_into(&w, &sc, &q, in_dim, out_dim, &mut out).expect("q8_0 ok");

    for r in 0..out_dim {
        let mut expected = 0.0f32;
        for b in 0..nb {
            let o = (r * nb + b) * Q8_0_BYTES;
            let scale = read_f16(&w[o..o + 2]) * sc[b];
            let dot: i32 = (0..32)
                .map(|j| i32::from(w[o + 2 + j] as i8) * i32::from(q[b * 32 + j]))
                .sum();
            expected += scale * dot as f32;
        }
        assert_eq!(out[r].to_bits(), expected.to_bits());
    }
    assert!(fused_q8_0_q8_0_matvec4_into(&w, &sc, &q, in_dim, out_dim + 1, &mut out).is_err());
}

#[test]
fn fused_q4_0_matvec4_matches_reference_bit_exact_including_tail_row() {
    let (in_dim, out_dim, nb) = (64, 5, 2);
    let mut w = vec![0u8; out_dim * nb * Q4_0_BYTES];
    let f16s: [[u8; 2]; 5] = [
        [0x00, 0x3C],
        [0x00, 0xB8],
        [0x00, 0x34],
        [0x00, 0x40],
        [0x00, 0xBC],
    ];
    for r in 0..out_dim {
        for b in 0..nb {
            let o = (r * nb + b) * Q4_0_BYTES;
            let f = f16s[(r + b) % 5];
            w[o] = f[0];
            w[o + 1] = f[1];
            for j in 0..16 {
                let lo = ((r * 3 + b * 5 + j) & 0x0F) as u8;
                let hi = ((r * 7 + b * 2 + j * 3) & 0x0F) as u8;
                w[o + 2 + j] = lo | (hi << 4);
            }
        }
    }
    let sc = vec![0.5f32, -0.25f32];
    let q: Vec<i8> = (0..in_dim)
        .map(|i| (((i * 19 + 3) % 200) as i32 - 100) as i8)
        .collect();
    let mut out = vec![0.0f32; out_dim];
    fused_q4_0_q8_0_matvec4_into(&w, &sc, &q, in_dim, out_dim, &mut out).expect("q4_0 ok");

    for r in 0..out_dim {
        let mut expected = 0.0f32;
        for b in 0..nb {
            let o = (r * nb + b) * Q4_0_BYTES;
            let scale = read_f16(&w[o..o + 2]) * sc[b];
            let mut dot = 0i32;
            for j in 0..16 {
                let byte = w[o + 2 + j];
                dot += ((byte & 0x0F) as i32 - 8) * i32::from(q[b * 32 + j]);
                dot += ((byte >> 4) as i32 - 8) * i32::from(q[b * 32 + 16 + j]);
            }
            expected += scale * dot as f32;
        }
        assert_eq!(out[r].to_bits(), expected.to_bits());
    }
    assert!(fused_q4_0_q8_0_matvec4_into(&w, &sc, &q, in_dim, out_dim + 1, &mut out).is_err());
}
