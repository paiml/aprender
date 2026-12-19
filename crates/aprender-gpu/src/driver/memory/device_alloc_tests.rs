use super::GpuBuffer;
use crate::driver::CudaContext;
use crate::GpuError;

#[test]
fn new_device_zero_len_returns_empty_buffer() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let buf = GpuBuffer::<u32>::new_device(&ctx, 0).expect("zero-len new_device");
    assert_eq!(buf.len(), 0);
    assert!(buf.is_empty());
    assert_eq!(buf.as_ptr(), 0);
}

#[test]
fn new_device_overflow_fails_closed() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let err = GpuBuffer::<u64>::new_device(&ctx, usize::MAX)
        .err()
        .expect("usize::MAX * 8 must fail closed");
    assert!(
        matches!(err, GpuError::MemoryAllocation(ref msg) if msg.contains("overflow")),
        "unexpected error: {err}"
    );
}

#[test]
fn from_host_device_roundtrips_byte_exact_and_handles_empty() {
    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let empty = GpuBuffer::<u8>::from_host_device(&ctx, &[]).expect("empty from_host_device");
    assert!(empty.is_empty());
    assert_eq!(empty.as_ptr(), 0);

    let payload: Vec<u32> = (0u32..1024)
        .map(|i| i.wrapping_mul(2_654_435_761) ^ 0xA5A5_5A5A)
        .collect();
    let buf = GpuBuffer::from_host_device(&ctx, &payload).expect("from_host_device");
    assert_eq!(buf.len(), payload.len());
    assert_eq!(buf.size_bytes(), payload.len() * std::mem::size_of::<u32>());
    assert_ne!(buf.as_ptr(), 0);

    let mut got = vec![0u32; payload.len()];
    buf.copy_to_host(&mut got).expect("d2h");
    assert_eq!(got, payload);
}
