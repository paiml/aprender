use super::{
    dequantize_iq4_nl, dequantize_iq4_nl_block, IQ4NL_AVX2_CALLS, IQ4_NL_BLOCK_BYTES,
    IQ4_NL_BLOCK_ELEMS,
};
use crate::quantize::iq_grids::KVALUES_IQ4NL;

const SENTINEL: f32 = -999.0;

fn reset_calls() {
    IQ4NL_AVX2_CALLS.with(|c| c.set(0));
}

fn avx2_calls() -> usize {
    IQ4NL_AVX2_CALLS.with(core::cell::Cell::get)
}

#[test]
fn iq4_nl_avx2_bit_exact_all_16_lut_entries_both_halves_and_oversized_out() {
    assert!(
        is_x86_feature_detected!("avx2"),
        "AVX2 required on x86_64 test runner"
    );
    // d = -0.5 (f16 0xB800); low nibbles = 0..16, high nibbles = 15..=0 (asymmetric).
    let mut block = [0u8; IQ4_NL_BLOCK_BYTES];
    block[0..2].copy_from_slice(&0xB800u16.to_le_bytes());
    for j in 0..16u8 {
        block[2 + usize::from(j)] = j | ((15 - j) << 4);
    }
    let mut out = [SENTINEL; IQ4_NL_BLOCK_ELEMS + 8];
    reset_calls();
    dequantize_iq4_nl_block(&block, &mut out);
    assert_eq!(avx2_calls(), 1);

    let d = -0.5f32;
    for j in 0..16usize {
        let want_lo = d * f32::from(KVALUES_IQ4NL[j]);
        let want_hi = d * f32::from(KVALUES_IQ4NL[15 - j]);
        assert_eq!(out[j].to_bits(), want_lo.to_bits(), "lo lane {j}");
        assert_eq!(out[j + 16].to_bits(), want_hi.to_bits(), "hi lane {j}");
    }
    assert_eq!(&out[IQ4_NL_BLOCK_ELEMS..], &[SENTINEL; 8]);
}

#[test]
fn iq4_nl_avx2_multi_block_dequantize_counts_every_block() {
    assert!(
        is_x86_feature_detected!("avx2"),
        "AVX2 required on x86_64 test runner"
    );
    let mut data = vec![0u8; 4 * IQ4_NL_BLOCK_BYTES];
    let scales: [(u16, f32); 4] = [(0x3800, 0.5), (0x3C00, 1.0), (0x4000, 2.0), (0x0000, 0.0)];
    for (b, &(bits, _)) in scales.iter().enumerate() {
        let off = b * IQ4_NL_BLOCK_BYTES;
        data[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        for j in 0..16u8 {
            let lo = (j + b as u8 * 3) & 0x0F;
            let hi = (15 - j + b as u8 * 5) & 0x0F;
            data[off + 2 + usize::from(j)] = lo | (hi << 4);
        }
    }
    reset_calls();
    let got = dequantize_iq4_nl(&data).unwrap();
    assert_eq!(avx2_calls(), 4);
    assert_eq!(got.len(), 4 * IQ4_NL_BLOCK_ELEMS);
    for (b, &(_, d)) in scales.iter().enumerate() {
        let base = b * IQ4_NL_BLOCK_ELEMS;
        for j in 0..16usize {
            let lo = (j + b * 3) & 0x0F;
            let hi = (15 - j + b * 5) & 0x0F;
            assert_eq!(
                got[base + j].to_bits(),
                (d * f32::from(KVALUES_IQ4NL[lo])).to_bits()
            );
            assert_eq!(
                got[base + j + 16].to_bits(),
                (d * f32::from(KVALUES_IQ4NL[hi])).to_bits()
            );
        }
    }
}
