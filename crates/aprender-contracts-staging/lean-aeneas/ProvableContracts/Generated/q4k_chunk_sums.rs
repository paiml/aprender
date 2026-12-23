//! One whole-number step of the scalar `Q4_K × Q8_K` dot product.
//!
//! This file stands alone (no imports) because Aeneas translates exactly this text into Lean:
//! `crates/aprender-contracts-staging/lean-aeneas/README.md`, contract `q4k-q8k-chunk-sums-v1`.

/// Whole-number sums of one 64-value chunk: 32 packed bytes against 64 activations.
///
/// The low nibble of byte `b` goes with `q8[b]`, the high nibble with `q8[32 + b]`. Returns
/// `(Σ lo·q8, Σ hi·q8, Σ q8 of the low half, Σ q8 of the high half)`.
///
/// Proved for every input with `q4.len() >= 32` and `q8.len() >= 64`: no panic, no overflow, the
/// exact sums, and sizes (61,440 and 4,096) that an `f32` holds without rounding.
///
/// # Panics
///
/// When `q4` is shorter than 32 or `q8` shorter than 64.
#[must_use]
pub(crate) fn q4k_q8k_chunk_sums(q4: &[u8], q8: &[i8]) -> (i32, i32, i32, i32) {
    let mut sum_lo: i32 = 0;
    let mut sum_hi: i32 = 0;
    let mut q8_sum_lo: i32 = 0;
    let mut q8_sum_hi: i32 = 0;
    for b in 0..32 {
        let q4_byte = q4[b];

        // Low nibble × activation[b] (first 32 positions in dequant order)
        let q4_lo = (q4_byte & 0x0F) as i32;
        let q8_lo = q8[b] as i32;
        sum_lo += q4_lo * q8_lo;
        q8_sum_lo += q8_lo;

        // High nibble × activation[32 + b] (second 32 positions in dequant order)
        let q4_hi = ((q4_byte >> 4) & 0x0F) as i32;
        let q8_hi = q8[32 + b] as i32;
        sum_hi += q4_hi * q8_hi;
        q8_sum_hi += q8_hi;
    }
    (sum_lo, sum_hi, q8_sum_lo, q8_sum_hi)
}
