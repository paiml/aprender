//! Falsification tests for CRUX Magnitude K-1 (#8150) write-region sentinel guard.

use aprender::verify::kernel_sentinel::{OutOfBoundsWrite, SentinelBuffer, WriteRegion};

#[test]
fn k1_negative_control_write_one_byte_past_range_names_kernel_and_offset() {
    let region = WriteRegion {
        offset: 16,
        len: 32,
    };
    let mut sb = SentinelBuffer::new(64, region).expect("valid region");
    // Kernel writes its declared range cleanly, then plants 1 rogue byte at offset 48 (1 past end).
    sb.as_mut_slice()[16..48].fill(0x11);
    sb.as_mut_slice()[48] = 0x22;

    let err = sb
        .verify_sentinels("q4k_gemv_row")
        .expect_err("out-of-bounds write must fail");
    assert_eq!(
        err,
        OutOfBoundsWrite {
            kernel: "q4k_gemv_row".to_string(),
            byte_offset: 48,
            expected: 0xA5,
            actual: 0x22,
        }
    );
    let msg = err.to_string();
    assert!(msg.contains("q4k_gemv_row"));
    assert!(msg.contains("48"));
}

#[test]
fn k1_write_inside_declared_region_passes_and_prefix_write_fails() {
    let region = WriteRegion { offset: 8, len: 16 };
    let mut sb = SentinelBuffer::new(32, region).expect("valid region");
    sb.as_mut_slice()[8..24].fill(0x7F);
    assert!(sb.verify_sentinels("rmsnorm_f32").is_ok());
    assert_eq!(sb.region_slice().len(), 16);

    // Plant a write before the region at offset 3.
    sb.as_mut_slice()[3] = 0x00;
    let err = sb
        .verify_sentinels("rmsnorm_f32")
        .expect_err("prefix overwrite must fail");
    assert_eq!(err.byte_offset, 3);
}

#[test]
fn k1_refuses_region_exceeding_buffer_or_overflow() {
    assert!(SentinelBuffer::new(16, WriteRegion { offset: 10, len: 8 }).is_none());
    assert!(SentinelBuffer::new(
        16,
        WriteRegion {
            offset: usize::MAX,
            len: 1
        }
    )
    .is_none());
}
