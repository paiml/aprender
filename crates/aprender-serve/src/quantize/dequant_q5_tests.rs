//! `Q5_0` and `Q5_1` blocks decode to the same bits with and without AVX2.
//!
//! Reference: a copy of the decoder as it was before it had an AVX2 path.

use super::{f16_to_f32, q5_0_block, q5_1_block};
use crate::isa::DenyFeatureGuard;

fn old_codes(high: &[u8], nibbles: &[u8]) -> [u8; 32] {
    let mut codes = [0u8; 32];
    for i in 0..16 {
        codes[i] = nibbles[i] & 0x0F;
        codes[i + 16] = nibbles[i] >> 4;
    }
    for i in 0..32 {
        let bit = 1u8 << (i % 8);
        codes[i] |= if high[i / 8] & bit == 0 { 0 } else { 0x10 };
    }
    codes
}

fn old_q5_0(block: &[u8; 22]) -> [f32; 32] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    old_codes(&block[2..6], &block[6..]).map(|q| d * f32::from(i16::from(q) - 16))
}

fn old_q5_1(block: &[u8; 24]) -> [f32; 32] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let min = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    old_codes(&block[4..8], &block[8..]).map(|q| d * f32::from(q) + min)
}

/// Bits of the values; every NaN counts as the same one, because Rust does not say which
/// NaN a multiplication gives.
fn bits(values: [f32; 32]) -> [u32; 32] {
    values.map(|v| if v.is_nan() { f32::NAN } else { v }.to_bits())
}

fn check(q5_0: &[u8; 22], q5_1: &[u8; 24]) {
    let decode = || {
        // Every value has to be written: none of them can be this one.
        let (mut a, mut b) = ([12_345.678; 32], [12_345.678; 32]);
        q5_0_block(q5_0, &mut a);
        q5_1_block(q5_1, &mut b);
        (bits(a), bits(b))
    };
    let want = (bits(old_q5_0(q5_0)), bits(old_q5_1(q5_1)));
    assert_eq!(decode(), want, "{q5_0:?} {q5_1:?}");
    let _guard = DenyFeatureGuard::new("avx2");
    assert_eq!(decode(), want, "without AVX2: {q5_0:?} {q5_1:?}");
}

#[test]
fn falsify_qo_006_q5_blocks_decode_to_the_same_bits_with_avx2() {
    // 1.0, 0.0, -0.0, the smallest subnormal, the largest number, both infinities, a NaN.
    let floats = [
        0x3C00u16, 0, 0x8000, 0x0001, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x9234,
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut byte = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state.to_le_bytes()[3]
    };
    for d in floats {
        for min in floats {
            for round in 0..64 {
                let packed: [u8; 20] = std::array::from_fn(|i| match round {
                    0 => 0,
                    1 => 0xFF,
                    // One bit alone in one byte.
                    2..32 => u8::from(i == (round - 2) % 20) << (round % 8),
                    _ => byte(),
                });
                let (mut q5_0, mut q5_1) = ([0u8; 22], [0u8; 24]);
                q5_0[..2].copy_from_slice(&d.to_le_bytes());
                q5_0[2..].copy_from_slice(&packed);
                q5_1[..2].copy_from_slice(&d.to_le_bytes());
                q5_1[2..4].copy_from_slice(&min.to_le_bytes());
                q5_1[4..].copy_from_slice(&packed);
                check(&q5_0, &q5_1);
            }
        }
    }
}

#[test]
fn every_packed_bit_of_a_q5_block_counts_for_one_value() {
    for bit in 0..160 {
        let (mut q5_0, mut q5_1) = ([0u8; 22], [0u8; 24]);
        q5_0[1] = 0x3C; // 1.0
        q5_1[1] = 0x3C;
        q5_0[2 + bit / 8] = 1 << (bit % 8);
        q5_1[4 + bit / 8] = 1 << (bit % 8);
        check(&q5_0, &q5_1);
        let mut values = [0.0f32; 32];
        q5_1_block(&q5_1, &mut values);
        assert_eq!(values.iter().filter(|v| **v != 0.0).count(), 1, "bit {bit}");
    }
}
