use super::{
    dequantize_iq4_nl, dequantize_iq4_nl_block, dequantize_iq4_nl_block_scalar, IQ4NL_AVX2_CALLS,
    IQ4NL_SCALAR_CALLS, IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_ELEMS,
};
use crate::quantize::f16_to_f32_lut;
use crate::quantize::iq_grids::KVALUES_IQ4NL;

const SENTINEL: f32 = -999.0;

fn reset_calls() {
    IQ4NL_AVX2_CALLS.with(|c| c.set(0));
    IQ4NL_SCALAR_CALLS.with(|c| c.set(0));
}

fn avx2_calls() -> usize {
    IQ4NL_AVX2_CALLS.with(core::cell::Cell::get)
}

fn scalar_calls() -> usize {
    IQ4NL_SCALAR_CALLS.with(core::cell::Cell::get)
}

#[test]
fn iq4_nl_avx2_bit_exact_all_16_lut_entries_both_halves_and_oversized_out() {
    // Runs all value/parity assertions on every x86_64 host (AVX2 or scalar fallback).
    // d = -0.5 (f16 0xB800); low nibbles = 0..16, high nibbles = 15..=0 (asymmetric).
    let mut block = [0u8; IQ4_NL_BLOCK_BYTES];
    block[0..2].copy_from_slice(&0xB800u16.to_le_bytes());
    for j in 0..16u8 {
        block[2 + usize::from(j)] = j | ((15 - j) << 4);
    }
    let mut out = [SENTINEL; IQ4_NL_BLOCK_ELEMS + 8];
    reset_calls();
    dequantize_iq4_nl_block(&block, &mut out);
    if is_x86_feature_detected!("avx2") {
        assert_eq!(avx2_calls(), 1);
        assert_eq!(
            scalar_calls(),
            0,
            "AVX2 path must not also execute scalar loop"
        );
    } else {
        assert_eq!(avx2_calls(), 0);
        assert_eq!(scalar_calls(), 1);
    }

    let d = -0.5f32;
    let mut scalar_out = [SENTINEL; IQ4_NL_BLOCK_ELEMS];
    reset_calls();
    dequantize_iq4_nl_block_scalar(d, &block[2..IQ4_NL_BLOCK_BYTES], &mut scalar_out);
    assert_eq!(scalar_calls(), 1);
    for j in 0..16usize {
        let want_lo = d * f32::from(KVALUES_IQ4NL[j]);
        let want_hi = d * f32::from(KVALUES_IQ4NL[15 - j]);
        assert_eq!(out[j].to_bits(), want_lo.to_bits(), "lo lane {j}");
        assert_eq!(out[j + 16].to_bits(), want_hi.to_bits(), "hi lane {j}");
        assert_eq!(
            out[j].to_bits(),
            scalar_out[j].to_bits(),
            "scalar parity lo {j}"
        );
        assert_eq!(
            out[j + 16].to_bits(),
            scalar_out[j + 16].to_bits(),
            "scalar parity hi {j}"
        );
    }
    assert_eq!(&out[IQ4_NL_BLOCK_ELEMS..], &[SENTINEL; 8]);
}

#[test]
fn iq4_nl_avx2_multi_block_and_special_f16_scales() {
    // Runs on every x86_64 host (AVX2 or scalar fallback); covers normal, zero,
    // subnormal (0x0001), +Inf (0x7C00), and NaN (0x7E00) f16 scales.
    let scale_bits: [u16; 6] = [0x3800, 0x3C00, 0x4000, 0x0000, 0x0001, 0x7C00];
    let mut data = vec![0u8; scale_bits.len() * IQ4_NL_BLOCK_BYTES];
    for (b, &bits) in scale_bits.iter().enumerate() {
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
    if is_x86_feature_detected!("avx2") {
        assert_eq!(avx2_calls(), scale_bits.len());
        assert_eq!(scalar_calls(), 0);
    } else {
        assert_eq!(avx2_calls(), 0);
        assert_eq!(scalar_calls(), scale_bits.len());
    }
    for (b, &bits) in scale_bits.iter().enumerate() {
        let d = f16_to_f32_lut(bits);
        let base = b * IQ4_NL_BLOCK_ELEMS;
        for j in 0..16usize {
            let lo = (j + b * 3) & 0x0F;
            let hi = (15 - j + b * 5) & 0x0F;
            let wlo = d * f32::from(KVALUES_IQ4NL[lo]);
            let whi = d * f32::from(KVALUES_IQ4NL[hi]);
            assert_eq!(got[base + j].to_bits(), wlo.to_bits());
            assert_eq!(got[base + j + 16].to_bits(), whi.to_bits());
        }
    }

    let mut nan_blk = [0u8; IQ4_NL_BLOCK_BYTES];
    nan_blk[0..2].copy_from_slice(&0x7E00u16.to_le_bytes());
    let nan_out = dequantize_iq4_nl(&nan_blk).unwrap();
    assert!(nan_out.iter().all(|v| v.is_nan()));
}
