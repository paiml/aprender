//! MAP-8 codec property tests (PMAT-7551 item 1): bit-exact batch round trips over arbitrary
//! input, and decoding never panics on arbitrary bytes or on any truncated prefix of a frame.

use super::codec::{decode_hello, decode_server_frame, encode_batch, encode_snapshot, ServerFrame};
use super::Batch;
use proptest::prelude::*;

/// Any `f32` bit pattern, so NaN payloads, infinities and -0.0 are all generated.
fn any_f32() -> impl Strategy<Value = f32> {
    any::<u32>().prop_map(f32::from_bits)
}

fn arb_batch() -> impl Strategy<Value = Batch> {
    (
        any::<u64>(),
        prop::collection::vec((any::<u32>(), any_f32()), 0..64),
    )
        .prop_map(|(seq, changes)| Batch { seq, changes })
}

/// Cells and values as exact bit patterns, so NaN compares equal to the same NaN.
fn bits(changes: &[(u32, f32)]) -> Vec<(u32, u32)> {
    changes.iter().map(|&(c, v)| (c, v.to_bits())).collect()
}

proptest! {
    #[test]
    fn batch_round_trips_bit_exactly(batch in arb_batch()) {
        let decoded = decode_server_frame(&encode_batch(&batch));
        match decoded {
            Ok(ServerFrame::Batch(got)) => {
                prop_assert_eq!(got.seq, batch.seq);
                prop_assert_eq!(bits(&got.changes), bits(&batch.changes));
            }
            other => prop_assert!(false, "batch did not decode as a batch: {other:?}"),
        }
    }

    #[test]
    fn every_truncated_prefix_of_a_batch_is_refused(batch in arb_batch()) {
        let frame = encode_batch(&batch);
        for len in 0..frame.len() {
            prop_assert!(
                decode_server_frame(&frame[..len]).is_err(),
                "prefix of length {len} of {} decoded",
                frame.len()
            );
        }
    }

    #[test]
    fn every_truncated_prefix_of_a_snapshot_is_refused(
        seq in any::<u64>(),
        hash in any::<u64>(),
        epoch in any::<u64>(),
        values in prop::collection::vec(any_f32(), 0..64),
    ) {
        let frame = encode_snapshot(seq, hash, epoch, &values);
        for len in 0..frame.len() {
            prop_assert!(
                decode_server_frame(&frame[..len]).is_err(),
                "prefix of length {len} of {} decoded",
                frame.len()
            );
        }
    }

    #[test]
    fn arbitrary_bytes_never_panic_in_server_decoder(
        bytes in prop::collection::vec(any::<u8>(), 0..256),
    ) {
        let _ = decode_server_frame(&bytes);
    }

    #[test]
    fn arbitrary_bytes_never_panic_in_hello_decoder(
        bytes in prop::collection::vec(any::<u8>(), 0..64),
    ) {
        let _ = decode_hello(&bytes);
    }
}
