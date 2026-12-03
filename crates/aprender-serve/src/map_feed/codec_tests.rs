//! MAP-8 codec tests (PMAT-7553): little-endian layouts, bit-exact round trips, and decode
//! errors (never a panic) for truncated, unknown-tag and trailing input.

use super::codec::{
    decode_hello, decode_server_frame, encode_batch, encode_hello, encode_snapshot, CodecError,
    Hello, ServerFrame,
};
use super::{hash_values, Batch};

fn batch(seq: u64, changes: &[(u32, f32)]) -> Batch {
    Batch {
        seq,
        changes: changes.to_vec(),
    }
}

/// Cells and values as exact bit patterns, so NaN and -0.0 compare by bits.
fn bits(changes: &[(u32, f32)]) -> Vec<(u32, u32)> {
    changes.iter().map(|&(c, v)| (c, v.to_bits())).collect()
}

fn value_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn map_feed_codec_hello_round_trips() {
    let hello = Hello {
        last_seen_seq: 42,
        epoch: 7,
    };
    assert_eq!(decode_hello(&encode_hello(hello)), Ok(hello));
}

#[test]
fn map_feed_codec_hello_layout_is_little_endian() {
    let bytes = encode_hello(Hello {
        last_seen_seq: 0x0102_0304_0506_0708,
        epoch: 0x1112_1314_1516_1718,
    });
    assert_eq!(
        bytes,
        vec![
            0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, //
            0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11,
        ]
    );
}

#[test]
fn map_feed_codec_batch_round_trips_every_field() {
    let sent = batch(
        9,
        &[(0, 1.5), (7, -0.0), (3, f32::NAN), (2, f32::MIN_POSITIVE)],
    );
    match decode_server_frame(&encode_batch(&sent)) {
        Ok(ServerFrame::Batch(got)) => {
            assert_eq!(got.seq, 9);
            assert_eq!(bits(&got.changes), bits(&sent.changes));
        },
        other => panic!("expected a batch frame, got {other:?}"),
    }
}

#[test]
fn map_feed_codec_empty_batch_round_trips() {
    match decode_server_frame(&encode_batch(&batch(1, &[]))) {
        Ok(ServerFrame::Batch(got)) => assert_eq!(got, batch(1, &[])),
        other => panic!("expected an empty batch frame, got {other:?}"),
    }
}

#[test]
fn map_feed_codec_snapshot_round_trips_bit_exactly() {
    let values = vec![0.25, -0.0, f32::NAN, f32::from_bits(1)];
    let hash = hash_values(&values);
    match decode_server_frame(&encode_snapshot(12, hash, 99, &values)) {
        Ok(ServerFrame::Snapshot {
            seq,
            hash: got_hash,
            epoch,
            values: got,
        }) => {
            assert_eq!((seq, got_hash, epoch), (12, hash, 99));
            assert_eq!(value_bits(&got), value_bits(&values));
        },
        other => panic!("expected a snapshot frame, got {other:?}"),
    }
}

#[test]
fn map_feed_codec_batch_layout_is_little_endian() {
    // tag 0, seq 1 (u64 LE), n = 1 (u32 LE), cell 3 (u32 LE), 1.0f32 = 0x3f80_0000 (LE)
    let bytes = encode_batch(&batch(1, &[(3, 1.0)]));
    assert_eq!(
        bytes,
        vec![
            0x00, //
            0x01, 0, 0, 0, 0, 0, 0, 0, //
            0x01, 0, 0, 0, //
            0x03, 0, 0, 0, //
            0x00, 0x00, 0x80, 0x3f,
        ]
    );
}

#[test]
fn map_feed_codec_snapshot_layout_is_little_endian() {
    // tag 1, seq 2, hash 0x0102..08, epoch 0x1112..18, n = 1, 2.0f32 = 0x4000_0000
    let bytes = encode_snapshot(2, 0x0102_0304_0506_0708, 0x1112_1314_1516_1718, &[2.0]);
    assert_eq!(
        bytes,
        vec![
            0x01, //
            0x02, 0, 0, 0, 0, 0, 0, 0, //
            0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, //
            0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, //
            0x01, 0, 0, 0, //
            0x00, 0x00, 0x00, 0x40,
        ]
    );
}

#[test]
fn map_feed_codec_truncated_batch_is_err_at_every_prefix() {
    let full = encode_batch(&batch(5, &[(1, 0.5), (2, 0.75)]));
    for len in 0..full.len() {
        assert!(
            matches!(
                decode_server_frame(&full[..len]),
                Err(CodecError::Truncated { .. })
            ),
            "prefix of {len} bytes must be a truncation error"
        );
    }
}

#[test]
fn map_feed_codec_truncated_snapshot_is_err_at_every_prefix() {
    let full = encode_snapshot(5, 1, 2, &[0.5, 0.75]);
    for len in 0..full.len() {
        assert!(
            matches!(
                decode_server_frame(&full[..len]),
                Err(CodecError::Truncated { .. })
            ),
            "prefix of {len} bytes must be a truncation error"
        );
    }
}

#[test]
fn map_feed_codec_truncated_hello_is_err() {
    // 8 bytes is the old layout (no epoch): it must be refused, not read as epoch 0.
    assert!(matches!(
        decode_hello(&[0; 8]),
        Err(CodecError::Truncated { .. })
    ));
    assert!(matches!(
        decode_hello(&[0; 15]),
        Err(CodecError::Truncated { .. })
    ));
}

#[test]
fn map_feed_codec_unknown_tag_is_err() {
    let mut bytes = vec![0_u8; 20];
    bytes[0] = 2;
    assert_eq!(decode_server_frame(&bytes), Err(CodecError::UnknownTag(2)));
    bytes[0] = 0xff;
    assert_eq!(
        decode_server_frame(&bytes),
        Err(CodecError::UnknownTag(0xff))
    );
}

#[test]
fn map_feed_codec_trailing_bytes_are_err() {
    let mut batch_bytes = encode_batch(&batch(1, &[(0, 1.0)]));
    batch_bytes.push(0xaa);
    assert_eq!(
        decode_server_frame(&batch_bytes),
        Err(CodecError::TrailingBytes(1))
    );
    let mut hello_bytes = encode_hello(Hello {
        last_seen_seq: 1,
        epoch: 1,
    });
    hello_bytes.extend_from_slice(&[0, 0]);
    assert_eq!(
        decode_hello(&hello_bytes),
        Err(CodecError::TrailingBytes(2))
    );
}

#[test]
fn map_feed_codec_oversized_count_is_err_not_a_panic() {
    // A batch and a snapshot that claim u32::MAX elements and carry none of them.
    let mut batch_header = vec![0x00];
    batch_header.extend_from_slice(&1_u64.to_le_bytes());
    batch_header.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        decode_server_frame(&batch_header),
        Err(CodecError::Truncated { .. })
    ));

    let mut snapshot_header = vec![0x01];
    snapshot_header.extend_from_slice(&1_u64.to_le_bytes());
    snapshot_header.extend_from_slice(&2_u64.to_le_bytes());
    snapshot_header.extend_from_slice(&3_u64.to_le_bytes());
    snapshot_header.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        decode_server_frame(&snapshot_header),
        Err(CodecError::Truncated { .. })
    ));
}

#[test]
fn map_feed_codec_empty_input_is_err_not_a_panic() {
    assert!(matches!(
        decode_server_frame(&[]),
        Err(CodecError::Truncated { .. })
    ));
    assert!(matches!(
        decode_hello(&[]),
        Err(CodecError::Truncated { .. })
    ));
}

#[test]
fn map_feed_codec_error_display_names_each_cause() {
    assert_eq!(
        CodecError::Truncated { have: 5 }.to_string(),
        "truncated frame (5 bytes)"
    );
    assert_eq!(CodecError::UnknownTag(9).to_string(), "unknown frame tag 9");
    assert_eq!(
        CodecError::TrailingBytes(3).to_string(),
        "3 trailing bytes after frame"
    );
    let as_error: &dyn std::error::Error = &CodecError::UnknownTag(9);
    assert_eq!(as_error.to_string(), "unknown frame tag 9");
}
