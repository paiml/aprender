//! Tests for per-region summing (#7653). Each test names the mutation that turns it red.

use super::*;
use proptest::prelude::*;
use std::collections::BTreeSet;

/// Reference: for each region, walk every cell in order and add the present values.
fn naive_sums(values: &[Option<f64>], region: &[u32]) -> BTreeMap<u32, f64> {
    let regions: BTreeSet<u32> = region.iter().copied().collect();
    let mut out = BTreeMap::new();
    for r in regions {
        let mut sum = 0.0;
        let mut present = false;
        for (v, &g) in values.iter().zip(region) {
            if let (true, Some(x)) = (g == r, v) {
                sum += *x;
                present = true;
            }
        }
        if present {
            out.insert(r, sum);
        }
    }
    out
}

#[test]
fn sum_by_region_literal() {
    // Mutation: treating None as 0.0 adds an entry for region 3 (turns this red).
    // Mutation: summing into the wrong region (for example by cell index) changes 7 or 9.
    let values = [Some(1.0), None, Some(2.0), Some(4.0), None];
    let region = [7, 7, 9, 7, 3];
    let got = sum_by_region(&values, &region).expect("finite values, equal lengths");
    assert_eq!(got, BTreeMap::from([(7, 5.0), (9, 2.0)]));
}

#[test]
fn none_only_region_and_empty_input_have_no_entry() {
    // Mutation: inserting `or_insert(0.0)` before checking for Some creates a key for region 5.
    let only_none = sum_by_region(&[None, None], &[5, 5]).expect("no values to refuse");
    assert!(only_none.is_empty());
    let empty = sum_by_region(&[], &[]).expect("empty slices are equal length");
    assert!(empty.is_empty());
}

#[test]
fn refuses_nan_value() {
    // Mutation: dropping the finite check lets NaN into the sum (turns this red).
    let err = sum_by_region(&[Some(1.0), Some(f64::NAN)], &[0, 0]);
    assert_eq!(err, Err(MapError::NonFinite("value")));
}

#[test]
fn refuses_infinite_value_both_signs() {
    // Mutation: checking only `is_nan()` lets +inf and -inf through (turns this red).
    let pos = sum_by_region(&[Some(f64::INFINITY)], &[1]);
    assert_eq!(pos, Err(MapError::NonFinite("value")));
    let neg = sum_by_region(&[Some(f64::NEG_INFINITY)], &[1]);
    assert_eq!(neg, Err(MapError::NonFinite("value")));
}

#[test]
fn refuses_unequal_lengths_in_either_direction() {
    // Mutation: zipping without a length check silently drops the surplus cell (turns this red).
    let short_region = sum_by_region(&[Some(1.0), Some(2.0), Some(3.0)], &[0, 0]);
    assert_eq!(short_region, Err(MapError::LengthMismatch));
    let long_region = sum_by_region(&[Some(1.0)], &[0, 0]);
    assert_eq!(long_region, Err(MapError::LengthMismatch));
}

proptest! {
    // Mutation: any change to the per-region fold, such as summing a prefix or a different
    // region's cells, breaks the bit-equality with the naive loop (turns this red).
    #[test]
    fn sum_matches_naive_per_region_loop(
        cells in proptest::collection::vec(
            (proptest::option::of(-1.0e6f64..1.0e6), 0u32..6),
            0..64,
        ),
    ) {
        let values: Vec<Option<f64>> = cells.iter().map(|c| c.0).collect();
        let region: Vec<u32> = cells.iter().map(|c| c.1).collect();
        prop_assert_eq!(sum_by_region(&values, &region), Ok(naive_sums(&values, &region)));
    }
}
