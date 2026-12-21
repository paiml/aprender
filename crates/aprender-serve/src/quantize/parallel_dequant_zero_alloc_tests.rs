use super::{
    dequantize_q4_k_parallel, dequantize_q4_k_superblock, dequantize_q4_k_superblock_into,
    dequantize_q8_0_block, dequantize_q8_0_block_into, dequantize_q8_0_parallel, QK_K,
};

const SENTINEL: f32 = f32::from_bits(0xDEADBEEF);

fn make_q4k_sb(d_bits: u16, dmin_bits: u16, seed: usize) -> [u8; 144] {
    let mut sb = [0u8; 144];
    sb[0..2].copy_from_slice(&d_bits.to_le_bytes());
    sb[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    for i in 0..12usize {
        sb[4 + i] = ((0xC0 + i * 17 + seed * 7) & 0xFF) as u8;
    }
    for i in 0..128usize {
        let lo = ((i + seed) & 0x0F) as u8;
        let hi = ((15 - (i & 0x0F) + seed) & 0x0F) as u8;
        sb[16 + i] = lo | (hi << 4);
    }
    sb
}

fn make_q8_0_blk(scale_bits: u16, seed: usize) -> [u8; 34] {
    let mut blk = [0u8; 34];
    blk[0..2].copy_from_slice(&scale_bits.to_le_bytes());
    for i in 0..32usize {
        let v = match (i + seed) % 5 {
            0 => -128i8,
            1 => -1i8,
            2 => 0i8,
            3 => 1i8,
            _ => 127i8,
        };
        blk[2 + i] = v.to_le_bytes()[0];
    }
    blk
}

#[test]
fn q4_k_superblock_into_hand_computed_literal_oracle_all_8_subblocks() {
    // Independent hand-computed literal oracle (d = 2.0 = 0x4000, dmin = 0.5 = 0x3800):
    // sc[0..8] = [1, 2, 3, 4, 17, 35, 53, 23], m[0..8] = [5, 6, 7, 8, 18, 36, 54, 24].
    // qs[chunk*32 + 0] = 0x21 (lo=1, hi=2), qs[chunk*32 + 1] = 0xEF (lo=15, hi=14).
    let mut sb = [0u8; 144];
    sb[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
    sb[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
    sb[4..16].copy_from_slice(&[
        1 | (1 << 6),
        2 | (2 << 6),
        3 | (3 << 6),
        4 | (1 << 6),
        5 | (1 << 6),
        6 | (2 << 6),
        7 | (3 << 6),
        8 | (1 << 6),
        0x21,
        0x43,
        0x65,
        0x87,
    ]);
    for chunk in 0..4usize {
        sb[16 + chunk * 32] = 0x21;
        sb[16 + chunk * 32 + 1] = 0xEF;
    }

    let mut out = [SENTINEL; QK_K];
    dequantize_q4_k_superblock_into(&sb, &mut out);
    let expected: [(usize, f32); 16] = [
        (0, -0.5),
        (1, 27.5),
        (32, 5.0),
        (33, 53.0),
        (64, 2.5),
        (65, 86.5),
        (96, 12.0),
        (97, 108.0),
        (128, 25.0),
        (129, 501.0),
        (160, 122.0),
        (161, 962.0),
        (192, 79.0),
        (193, 1563.0),
        (224, 80.0),
        (225, 632.0),
    ];
    for &(idx, want) in &expected {
        assert_eq!(
            out[idx].to_bits(),
            want.to_bits(),
            "q4k literal idx={idx} got={} want={want}",
            out[idx]
        );
    }

    let par = dequantize_q4_k_parallel(&sb).unwrap();
    for &(idx, want) in &expected {
        assert_eq!(par[idx].to_bits(), want.to_bits(), "q4k par idx={idx}");
    }
}

#[test]
fn q4_k_superblock_into_matches_reference_and_guards_bounds() {
    let sb = make_q4k_sb(0x3800, 0x3400, 2);
    let want = dequantize_q4_k_superblock(&sb);
    assert_eq!(want.len(), QK_K);

    // Oversized input (145) + sentinel tail (QK_K + 16) proves exact 256 writes and >= check.
    let mut sb_plus = Vec::with_capacity(145);
    sb_plus.extend_from_slice(&sb);
    sb_plus.push(0xFF);
    let mut buf = vec![SENTINEL; QK_K + 16];
    dequantize_q4_k_superblock_into(&sb_plus, &mut buf);
    for i in 0..QK_K {
        assert_eq!(buf[i].to_bits(), want[i].to_bits(), "lane {i}");
    }
    for (j, &s) in buf[QK_K..].iter().enumerate() {
        assert_eq!(s.to_bits(), SENTINEL.to_bits(), "OOB +{j}");
    }

    // Short input (143 bytes) must zero out buffer without panicking.
    let mut short_in_out = vec![SENTINEL; QK_K];
    dequantize_q4_k_superblock_into(&sb[..143], &mut short_in_out);
    assert!(short_in_out
        .iter()
        .all(|&v| v.to_bits() == 0.0f32.to_bits()));

    // Short output (QK_K - 1 floats) must zero out buffer without panicking.
    let mut short_out = vec![SENTINEL; QK_K - 1];
    dequantize_q4_k_superblock_into(&sb, &mut short_out);
    assert!(short_out.iter().all(|&v| v.to_bits() == 0.0f32.to_bits()));
}

#[test]
fn q8_0_block_into_matches_reference_and_guards_bounds() {
    // scale = 0.5 (f16 0x3800), exercises -128, -1, 0, +1, +127.
    let blk = make_q8_0_blk(0x3800, 0);
    let want = dequantize_q8_0_block(&blk);
    assert_eq!(want.len(), 32);
    assert_eq!(want[0].to_bits(), (-64.0f32).to_bits());
    assert_eq!(want[1].to_bits(), (-0.5f32).to_bits());
    assert_eq!(want[2].to_bits(), (0.0f32).to_bits());
    assert_eq!(want[3].to_bits(), (0.5f32).to_bits());
    assert_eq!(want[4].to_bits(), (63.5f32).to_bits());

    // Oversized input (35) + sentinel tail (32 + 16) proves exact 32 writes and >= check.
    let mut blk_plus = Vec::with_capacity(35);
    blk_plus.extend_from_slice(&blk);
    blk_plus.push(0xFF);
    let mut buf = vec![SENTINEL; 32 + 16];
    dequantize_q8_0_block_into(&blk_plus, &mut buf);
    for i in 0..32 {
        assert_eq!(buf[i].to_bits(), want[i].to_bits(), "lane {i}");
    }
    for (j, &s) in buf[32..].iter().enumerate() {
        assert_eq!(s.to_bits(), SENTINEL.to_bits(), "OOB +{j}");
    }

    // Short input (33 bytes) must zero out buffer without panicking.
    let mut short_in_out = vec![SENTINEL; 32];
    dequantize_q8_0_block_into(&blk[..33], &mut short_in_out);
    assert!(short_in_out
        .iter()
        .all(|&v| v.to_bits() == 0.0f32.to_bits()));

    // Short output (31 floats) must zero out buffer without panicking.
    let mut short_out = vec![SENTINEL; 31];
    dequantize_q8_0_block_into(&blk, &mut short_out);
    assert!(short_out.iter().all(|&v| v.to_bits() == 0.0f32.to_bits()));
}

#[test]
fn parallel_q4_k_and_q8_0_multi_block_parity_and_errors() {
    let mut q4k_data = Vec::with_capacity(8 * 144);
    let mut q4k_want = Vec::with_capacity(8 * QK_K);
    for b in 0..8usize {
        let sb = make_q4k_sb(0x3800, 0x3400, b);
        q4k_data.extend_from_slice(&sb);
        q4k_want.extend(dequantize_q4_k_superblock(&sb));
    }
    let q4k_got = dequantize_q4_k_parallel(&q4k_data).unwrap();
    assert_eq!(q4k_got.len(), q4k_want.len());
    for (i, (&g, &w)) in q4k_got.iter().zip(q4k_want.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "q4k idx {i}");
    }
    let err = dequantize_q4_k_parallel(&[0u8; 145]).expect_err("145 bytes must fail");
    assert!(format!("{err}").contains("not a multiple of super-block size"));

    let mut q8_data = Vec::with_capacity(34 * 34);
    let mut q8_want = Vec::with_capacity(34 * 32);
    for b in 0..34usize {
        let blk = make_q8_0_blk(if b % 2 == 0 { 0x3800 } else { 0xBC00 }, b);
        q8_data.extend_from_slice(&blk);
        q8_want.extend(dequantize_q8_0_block(&blk));
    }
    let q8_got = dequantize_q8_0_parallel(&q8_data).unwrap();
    assert_eq!(q8_got.len(), q8_want.len());
    for (i, (&g, &w)) in q8_got.iter().zip(q8_want.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "q8 idx {i}");
    }
    let err = dequantize_q8_0_parallel(&[0u8; 35]).expect_err("35 bytes must fail");
    assert!(format!("{err}").contains("not a multiple of block size"));
}
