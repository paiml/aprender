//! Tests for the delta wire codec (#7551 item 1). Each test names the mutation that turns it red.

use super::*;
use crate::map::{Camera2D, Layers, LiveColumns, Renders};
use proptest::prelude::*;

const ACTIVE: LensId = 1;

/// Byte offset of the cell count field in the layout table.
const CELL_COUNT_AT: usize = 14;
/// Byte offset of the value count field in the layout table.
const VALUE_COUNT_AT: usize = 18;

fn sample() -> Delta {
    Delta {
        lens: ACTIVE,
        seq: 7,
        cells: vec![0, 3, 1],
        values: vec![2.5, -0.0, f32::MIN_POSITIVE],
    }
}

/// Overwrites `bytes[at..at + field.len()]`, leaving the length unchanged.
fn patch(mut bytes: Vec<u8>, at: usize, field: &[u8]) -> Vec<u8> {
    if let Some(slot) = bytes.get_mut(at..at + field.len()) {
        slot.copy_from_slice(field);
    }
    bytes
}

fn refused_as(bytes: &[u8], reason: &'static str) -> bool {
    Delta::decode(bytes) == Err(MapError::Malformed(reason))
}

#[test]
fn layout_is_the_documented_bytes() {
    // Mutation: a different field order or width breaks these exact offsets.
    let bytes = sample().encode();
    assert_eq!(bytes.len(), 22 + 4 * 3 + 4 * 3);
    assert_eq!(bytes[0], 0xD1, "magic");
    assert_eq!(bytes[1], 1, "version");
    assert_eq!(&bytes[2..6], &1u32.to_le_bytes(), "lens");
    assert_eq!(&bytes[6..14], &7u64.to_le_bytes(), "seq");
    assert_eq!(&bytes[14..18], &3u32.to_le_bytes(), "cell count");
    assert_eq!(&bytes[18..22], &3u32.to_le_bytes(), "value count");
    assert_eq!(&bytes[22..26], &0u32.to_le_bytes(), "first cell");
}

#[test]
fn roundtrip_preserves_negative_zero_bits() {
    // Mutation: normalising -0.0 on encode or decode breaks the bit check.
    let d = sample();
    let back = Delta::decode(&d.encode()).expect("valid encoding");
    assert_eq!(back, d);
    assert_eq!(back.values[1].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn empty_delta_roundtrips() {
    let d = Delta {
        lens: 0,
        seq: 0,
        cells: Vec::new(),
        values: Vec::new(),
    };
    assert_eq!(Delta::decode(&d.encode()), Ok(d));
}

proptest! {
    #[test]
    fn decode_of_encode_is_identity(
        lens in any::<u32>(),
        seq in any::<u64>(),
        pairs in proptest::collection::vec(
            (
                any::<u32>(),
                proptest::num::f32::NORMAL
                    | proptest::num::f32::SUBNORMAL
                    | proptest::num::f32::ZERO,
            ),
            0..64,
        ),
    ) {
        let (cells, values): (Vec<u32>, Vec<f32>) = pairs.into_iter().unzip();
        let d = Delta { lens, seq, cells, values };
        let bytes = d.encode();
        prop_assert_eq!(Delta::decode(&bytes), Ok(d));
    }
}

#[test]
fn every_truncation_is_refused() {
    // Mutation: a decoder that reads past the end (or pads) accepts some prefix and fails here.
    let bytes = sample().encode();
    for len in 0..bytes.len() {
        let prefix = bytes.get(..len).unwrap_or_default();
        assert!(
            Delta::decode(prefix).is_err(),
            "prefix of length {len} was accepted"
        );
    }
}

#[test]
fn empty_input_is_refused_as_truncated() {
    // Mutation: an empty slice treated as an empty batch turns this red.
    assert_eq!(Delta::decode(&[]), Err(TRUNCATED));
}

#[test]
fn wrong_magic_is_refused() {
    // Mutation: skipping the magic check accepts a foreign byte string.
    let bytes = patch(sample().encode(), 0, &[0x00]);
    assert!(refused_as(&bytes, "delta magic"));
}

#[test]
fn wrong_version_is_refused() {
    // Mutation: ignoring the version byte reads a future layout as version 1.
    let bytes = patch(sample().encode(), 1, &[2]);
    assert!(refused_as(&bytes, "delta version"));
}

#[test]
fn count_far_beyond_the_body_is_refused_without_reading_past_end() {
    // Mutation: trusting the count to size the reads panics or reads out of bounds here.
    let header_only = patch(
        patch(sample().encode(), CELL_COUNT_AT, &u32::MAX.to_le_bytes()),
        VALUE_COUNT_AT,
        &u32::MAX.to_le_bytes(),
    );
    assert_eq!(
        Delta::decode(header_only.get(..HEADER_LEN).unwrap_or_default()),
        Err(TRUNCATED)
    );
    assert_eq!(Delta::decode(&header_only), Err(TRUNCATED));
}

#[test]
fn count_one_above_the_body_is_refused_as_truncated() {
    // Mutation: a count that is not checked against the length reads one cell too many.
    let bytes = patch(
        patch(sample().encode(), CELL_COUNT_AT, &4u32.to_le_bytes()),
        VALUE_COUNT_AT,
        &4u32.to_le_bytes(),
    );
    assert_eq!(Delta::decode(&bytes), Err(TRUNCATED));
}

#[test]
fn count_one_below_the_body_is_refused_as_trailing() {
    // Mutation: ignoring leftover bytes accepts a count that under-reads the body.
    let bytes = patch(
        patch(sample().encode(), CELL_COUNT_AT, &2u32.to_le_bytes()),
        VALUE_COUNT_AT,
        &2u32.to_le_bytes(),
    );
    assert!(refused_as(&bytes, "delta trailing bytes"));
}

#[test]
fn trailing_byte_is_refused() {
    // Mutation: returning after the last value without checking for leftovers accepts this.
    let mut bytes = sample().encode();
    bytes.push(0);
    assert!(refused_as(&bytes, "delta trailing bytes"));
}

#[test]
fn cell_and_value_count_mismatch_is_refused() {
    // Mutation: decoding only the cell count and reusing it for the values accepts this.
    let bytes = patch(sample().encode(), VALUE_COUNT_AT, &2u32.to_le_bytes());
    assert_eq!(Delta::decode(&bytes), Err(MapError::LengthMismatch));
}

#[test]
fn encoding_a_mismatched_delta_decodes_as_refused() {
    // Mutation: encode writing a shared count would hide the mismatch from decode.
    let d = Delta {
        lens: ACTIVE,
        seq: 1,
        cells: vec![0, 1],
        values: vec![1.0],
    };
    assert_eq!(Delta::decode(&d.encode()), Err(MapError::LengthMismatch));
}

#[test]
fn decoded_delta_applies_the_same_as_the_original() {
    // Mutation: a decoder that swaps cells and values, or drops a pair, changes the column.
    let cam = Camera2D::new((0.0, 0.0), 10.0, (800.0, 600.0)).expect("valid camera");
    let original = Delta {
        lens: ACTIVE,
        seq: 1,
        cells: vec![1, 3],
        values: vec![4.0, -0.0],
    };
    let decoded = Delta::decode(&original.encode()).expect("valid encoding");

    let mut live_a = LiveColumns::default();
    live_a.register(ACTIVE, 4).expect("fresh lens");
    let (mut cache_a, _) = Layers::new(cam, Some(ACTIVE));
    let changes_a: Vec<(u32, f32)> = original
        .cells
        .iter()
        .copied()
        .zip(original.values.iter().copied())
        .collect();
    let out_a = live_a
        .apply_batch(&mut cache_a, original.lens, original.seq, &changes_a)
        .expect("valid batch");

    let mut live_b = LiveColumns::default();
    live_b.register(ACTIVE, 4).expect("fresh lens");
    let (mut cache_b, _) = Layers::new(cam, Some(ACTIVE));
    let changes_b: Vec<(u32, f32)> = decoded
        .cells
        .iter()
        .copied()
        .zip(decoded.values.iter().copied())
        .collect();
    let out_b = live_b
        .apply_batch(&mut cache_b, decoded.lens, decoded.seq, &changes_b)
        .expect("valid batch");

    assert_eq!(out_a.renders, out_b.renders);
    assert_eq!(out_a.renders.lens, 1, "active lens renders once");
    assert_eq!(
        out_b.renders,
        Renders {
            base: 0,
            lens: 1,
            overlay: 0
        }
    );
    assert_eq!(live_a.values(ACTIVE), live_b.values(ACTIVE));
    assert_eq!(live_a.hash(ACTIVE), live_b.hash(ACTIVE));
}

#[test]
fn is_delta_frame_and_decode_capped_enforce_limits() {
    let d = sample();
    let bytes = d.encode();
    assert!(Delta::is_delta_frame(&bytes));
    assert!(!Delta::is_delta_frame(&[]));
    assert!(!Delta::is_delta_frame(b"{\"type\":\"data\"}"));

    assert_eq!(Delta::decode_capped(&bytes, bytes.len(), 3), Ok(d));
    assert_eq!(
        Delta::decode_capped(&bytes, bytes.len() - 1, 3),
        Err(MapError::OutOfRange("delta frame bytes"))
    );
    assert_eq!(
        Delta::decode_capped(&bytes, 1024, 2),
        Err(MapError::OutOfRange("delta cell count"))
    );
}
