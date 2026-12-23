//! The second, independent check of `q4k_chunk_sums`: Kani reads rustc's own output, not Aeneas'.
//!
//! `cargo kani -p aprender-serve --harness verify_chunk_sums_never_overflows`

use super::q4k_chunk_sums::q4k_q8k_chunk_sums;

/// All `2^768` inputs of the smallest allowed size: no panic, no overflow, and the proved bounds.
#[kani::proof]
#[kani::unwind(33)]
fn verify_chunk_sums_never_overflows() {
    let q4: [u8; 32] = kani::any();
    let q8: [i8; 64] = kani::any();
    let (lo, hi, q8_lo, q8_hi) = q4k_q8k_chunk_sums(&q4, &q8);
    assert!(lo.abs() <= 61_440 && hi.abs() <= 61_440);
    assert!(q8_lo.abs() <= 4_096 && q8_hi.abs() <= 4_096);
}
