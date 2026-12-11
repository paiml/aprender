//! #8025 QM-02 Slice 1: CPU proof of the 32-lane warp index map for `Q3_K`
//! before emitting the CUDA GEMV PTX kernel in Slice 2.
//!
//! Each warp (32 lanes) evaluates one 110-byte `Q3_K` super-block (256 weights):
//! lane `L` in `0..32` owns the 8 contiguous outputs `8*L..8*L+8`. Because
//! `110 % 4 == 2`, odd super-blocks are not 4-byte aligned, so all loads use
//! byte-wise `block[offset]` indexing (matching PTX `ld.global.u8`).

const Q3K_BLOCK_BYTES: usize = 110;
const KMASK1: u32 = 0x0303_0303;
const KMASK2: u32 = 0x0f0f_0f0f;

fn unpack_q3k_scales_bytewise(block: &[u8]) -> [u8; 16] {
    let mut aux = [
        u32::from_le_bytes([block[96], block[97], block[98], block[99]]),
        u32::from_le_bytes([block[100], block[101], block[102], block[103]]),
        u32::from_le_bytes([block[104], block[105], block[106], block[107]]),
        0u32,
    ];
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let mut scales = [0u8; 16];
    for (w, word) in aux.iter().enumerate() {
        scales[w * 4..w * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    scales
}

fn q3k_lane_eval(block: &[u8], lane: usize) -> [f32; 8] {
    let d_all = half::f16::from_le_bytes([block[108], block[109]]).to_f32();
    let scales = unpack_q3k_scales_bytewise(block);
    let (g, s, h) = (lane / 16, (lane % 16) / 4, (lane % 4) / 2);
    let dl = d_all * (f32::from(scales[8 * g + 2 * s + h]) - 32.0);
    let m: u8 = 1 << (4 * g + s);
    let shift = 2 * s;
    let idx_base = 16 * h + 8 * (lane % 2);
    let qs_base = 32 + 32 * g + idx_base;
    let mut vals = [0.0f32; 8];
    for j in 0..8 {
        let low = i8::try_from((block[qs_base + j] >> shift) & 3).expect("2-bit");
        let high = if (block[idx_base + j] & m) == 0 {
            4i8
        } else {
            0i8
        };
        vals[j] = dl * f32::from(low - high);
    }
    vals
}

fn q3k_block_by_lanes(block: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    for lane in 0..32 {
        out[8 * lane..8 * lane + 8].copy_from_slice(&q3k_lane_eval(block, lane));
    }
    out
}

fn assert_q3k_bitwise_parity(data: &[u8], label: &str) {
    let want = super::dequantize_q3_k(data).expect("dequantize_q3_k");
    for (sb, blk) in data.chunks_exact(Q3K_BLOCK_BYTES).enumerate() {
        let got = q3k_block_by_lanes(blk);
        for (i, (g, w)) in got.iter().zip(&want[sb * 256..(sb + 1) * 256]).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{label} sb={sb} idx={i}: {g} != {w}"
            );
        }
    }
}

#[test]
fn q3k_lane_geometry_and_full_coverage_8025() {
    assert_eq!(
        Q3K_BLOCK_BYTES % 4,
        2,
        "odd super-blocks require ld.global.u8"
    );
    let (mut out_hits, mut scale_hits, mut hbit_hits) = ([0u8; 256], [0u8; 16], [0u8; 256]);
    for lane in 0..32 {
        let (g, s, h) = (lane / 16, (lane % 16) / 4, (lane % 4) / 2);
        scale_hits[8 * g + 2 * s + h] += 1;
        let idx_base = 16 * h + 8 * (lane % 2);
        for j in 0..8 {
            out_hits[8 * lane + j] += 1;
            hbit_hits[(idx_base + j) * 8 + (4 * g + s)] += 1;
        }
    }
    assert!(out_hits.iter().all(|&c| c == 1) && hbit_hits.iter().all(|&c| c == 1));
    assert!(scale_hits.iter().all(|&c| c == 2));
}

#[test]
fn q3k_lane_parity_edge_patterns_8025() {
    let d15 = half::f16::from_f32(1.5).to_le_bytes();
    let with_d = |fill: u8, sc_fill: u8| {
        let mut b = [fill; Q3K_BLOCK_BYTES];
        b[96..108].fill(sc_fill);
        b[108..110].copy_from_slice(&d15);
        b
    };
    assert_q3k_bitwise_parity(&[0u8; Q3K_BLOCK_BYTES], "all_zero");
    assert_q3k_bitwise_parity(&[0xFFu8; Q3K_BLOCK_BYTES], "all_ff");
    assert_q3k_bitwise_parity(&with_d(0x55, 0x55), "alt_55");
    assert_q3k_bitwise_parity(&with_d(0xAA, 0xAA), "alt_aa");
    assert_q3k_bitwise_parity(&with_d(0x5A, 0x00), "neg_scale");
    assert_q3k_bitwise_parity(&with_d(0x5A, 0xFF), "pos_scale");
}

#[test]
fn q3k_lane_parity_5120_odd_superblocks_and_gemv_dot_8025() {
    const NUM_SB: usize = 20; // k = 5120 = 20 * 256 (Qwen3.8-27B ffn_up/gate)
    let mut buf = vec![0u8; NUM_SB * Q3K_BLOCK_BYTES];
    let mut rng: u64 = 0x8025_9302_CAFE_BEEF;
    let mut next_u8 = || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (rng >> 56) as u8
    };
    for (sb, blk) in buf.chunks_exact_mut(Q3K_BLOCK_BYTES).enumerate() {
        for byte in &mut blk[..108] {
            *byte = next_u8();
        }
        let d = half::f16::from_f32(0.03 * ((sb % 7) as f32 - 3.0) + 0.015).to_le_bytes();
        blk[108..110].copy_from_slice(&d);
        assert_eq!((sb * Q3K_BLOCK_BYTES) % 4, if sb % 2 == 1 { 2 } else { 0 });
    }
    assert_q3k_bitwise_parity(&buf, "prng_5120");

    let x: Vec<f32> = (0..NUM_SB * 256)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let ref_w = super::dequantize_q3_k(&buf).expect("dequantize_q3_k");
    let ref_dot: f32 = ref_w.iter().zip(&x).map(|(w, a)| w * a).sum();
    let mut lane_acc = [0.0f32; 32];
    for (sb, blk) in buf.chunks_exact(Q3K_BLOCK_BYTES).enumerate() {
        for lane in 0..32 {
            let vals = q3k_lane_eval(blk, lane);
            let act = &x[sb * 256 + 8 * lane..sb * 256 + 8 * lane + 8];
            for j in 0..8 {
                lane_acc[lane] += vals[j] * act[j];
            }
        }
    }
    for offset in [16usize, 8, 4, 2, 1] {
        for lane in 0..offset {
            lane_acc[lane] += lane_acc[lane + offset];
        }
    }
    let diff = (lane_acc[0] - ref_dot).abs();
    assert!(
        diff <= 1e-4 * ref_dot.abs().max(1.0),
        "warp_dot={} ref_dot={ref_dot} diff={diff}",
        lane_acc[0]
    );
}

#[test]
fn q3k_lane_falsifier_corrupted_hmask_or_scales_changes_output_8025() {
    let mut base = [0x3Cu8; Q3K_BLOCK_BYTES];
    base[108..110].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
    let orig = q3k_block_by_lanes(&base);

    let mut bad_hmask = base;
    bad_hmask[7] ^= 0x04; // flips bit 2 (blk=2) of idx=7 -> output 64 + 7 = 71
    let got_hmask = q3k_block_by_lanes(&bad_hmask);
    assert_ne!(got_hmask[71].to_bits(), orig[71].to_bits());
    assert_q3k_bitwise_parity(&bad_hmask, "corrupt_hmask");

    let mut bad_scale = base;
    bad_scale[100] ^= 0x08; // alters scale[4] -> outputs 64..80
    let got_scale = q3k_block_by_lanes(&bad_scale);
    assert!(orig[64..80]
        .iter()
        .zip(&got_scale[64..80])
        .any(|(a, b)| a.to_bits() != b.to_bits()));
    assert_q3k_bitwise_parity(&bad_scale, "corrupt_scale");
}
