//! Tests of the step that contract `q4k-q8k-chunk-sums-v1` proves in Lean.

use super::q4k_chunk_sums::q4k_q8k_chunk_sums;

/// The statement of the Lean theorem, in i64 and one value at a time.
fn plain(q4: &[u8], q8: &[i8]) -> (i64, i64, i64, i64) {
    let half = |from: usize, nib: &dyn Fn(u8) -> u8| -> (i64, i64) {
        (0..32).fold((0, 0), |(s, t), i| {
            let v = i64::from(q8[from + i]);
            (s + i64::from(nib(q4[i])) * v, t + v)
        })
    };
    let (lo, lo_q8) = half(0, &|b| b % 16);
    let (hi, hi_q8) = half(32, &|b| b / 16);
    (lo, hi, lo_q8, hi_q8)
}

#[test]
fn chunk_sums_are_the_exact_sums() {
    let mut x: u32 = 0x9E37_79B9;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x.to_le_bytes()[1]
    };
    for extra in 0..200 {
        // Longer slices than needed are allowed; what lies behind the chunk must not count.
        let q4: Vec<u8> = (0..32 + extra).map(|_| next()).collect();
        let q8: Vec<i8> = (0..64 + extra).map(|_| next().cast_signed()).collect();
        let (a, b, c, d) = q4k_q8k_chunk_sums(&q4, &q8);
        let got = (i64::from(a), i64::from(b), i64::from(c), i64::from(d));
        assert_eq!(got, plain(&q4, &q8));
    }
}

#[test]
fn chunk_sums_reach_the_proved_bounds() {
    assert_eq!(
        q4k_q8k_chunk_sums(&[0xFF; 32], &[-128; 64]),
        (-61_440, -61_440, -4_096, -4_096)
    );
    assert_eq!(
        q4k_q8k_chunk_sums(&[0x00; 32], &[127; 64]),
        (0, 0, 4_064, 4_064)
    );
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn chunk_sums_refuse_a_short_chunk() {
    let _ = q4k_q8k_chunk_sums(&[0; 31], &[0; 64]);
}

/// The Lean theorem is about the translation of a copy of the source: the copy must be this source.
#[test]
fn chunk_sums_source_is_the_translated_one() {
    let copy = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../aprender-contracts-staging/lean-aeneas/ProvableContracts/Generated/q4k_chunk_sums.rs"
    );
    let copy = std::fs::read_to_string(copy).expect("the source that Aeneas translated");
    assert_eq!(
        copy,
        include_str!("q4k_chunk_sums.rs"),
        "run lean-aeneas/regen.sh --write"
    );
}
