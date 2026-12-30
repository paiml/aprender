//! Bulk float-to-little-endian conversions for tensor payloads.
//!
//! The writers and the converter in `aprender-core` turn every tensor into bytes.
//! These functions fill a buffer of known size in one pass; `flat_map(to_le_bytes)`
//! goes through a nested iterator for each byte. They are not generic, so they are
//! compiled in this crate and a debug build of a caller uses this crate's opt-level.

use crate::f16::f32_to_f16;

/// The bytes of `data` as consecutive little-endian `f32` values.
///
/// NaN payloads and the sign of zero are kept: the bits are copied as they are.
#[must_use]
pub fn f32s_to_le_bytes(data: &[f32]) -> Vec<u8> {
    let mut bytes = vec![0u8; data.len() * 4];
    let (slots, _) = bytes.as_chunks_mut::<4>();
    for (slot, value) in slots.iter_mut().zip(data) {
        *slot = value.to_le_bytes();
    }
    bytes
}

/// `data` converted with [`f32_to_f16`], as consecutive little-endian `f16` values.
#[must_use]
pub fn f32s_to_f16_le_bytes(data: &[f32]) -> Vec<u8> {
    let mut bytes = vec![0u8; data.len() * 2];
    let (slots, _) = bytes.as_chunks_mut::<2>();
    for (slot, &value) in slots.iter_mut().zip(data) {
        *slot = f32_to_f16(value).to_le_bytes();
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::{f32s_to_f16_le_bytes, f32s_to_le_bytes};
    use crate::f16::f32_to_f16;

    /// Every length from 0 to 40, over values whose bits a lossy path would change.
    #[test]
    fn test_bulk_conversions_equal_per_byte_iteration() {
        let special = [
            0.0,
            -0.0,
            1.5,
            -2.25e-7,
            65_520.0,
            f32::MIN_POSITIVE / 4.0,
            f32::INFINITY,
            f32::from_bits(0x7FC1_2345),
            f32::from_bits(0xFF81_0001),
        ];
        for len in 0..=40 {
            let data: Vec<f32> = special.iter().copied().cycle().take(len).collect();
            let f32_bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
            assert_eq!(f32s_to_le_bytes(&data), f32_bytes, "f32, len {len}");
            let f16_bytes: Vec<u8> = data
                .iter()
                .flat_map(|&f| f32_to_f16(f).to_le_bytes())
                .collect();
            assert_eq!(f32s_to_f16_le_bytes(&data), f16_bytes, "f16, len {len}");
        }
    }
}
