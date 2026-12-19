//! MHW-METAL-01 unit tests: 16 KiB page alignment, unified-memory budget, exact-fit boundaries, and overflow checks.

use super::{MetalMmapPlan, MetalTensorSlice, APPLE_SILICON_PAGE_BYTES};

#[test]
fn mhw_metal_01_align_up_16k_boundaries_and_overflow() {
    assert_eq!(MetalMmapPlan::align_up_16k(0), Some(0));
    assert_eq!(
        MetalMmapPlan::align_up_16k(1),
        Some(APPLE_SILICON_PAGE_BYTES)
    );
    assert_eq!(
        MetalMmapPlan::align_up_16k(APPLE_SILICON_PAGE_BYTES),
        Some(APPLE_SILICON_PAGE_BYTES)
    );
    assert_eq!(
        MetalMmapPlan::align_up_16k(APPLE_SILICON_PAGE_BYTES + 1),
        Some(2 * APPLE_SILICON_PAGE_BYTES)
    );
    // Overflow must return None, never wrap to 0
    assert_eq!(MetalMmapPlan::align_up_16k(usize::MAX), None);
    assert_eq!(MetalMmapPlan::align_up_16k(usize::MAX - 1), None);
}

#[test]
fn mhw_metal_01_valid_and_exact_fit_boundaries() {
    let slices = vec![
        MetalTensorSlice {
            name: "blk.0.attn_q.weight".into(),
            byte_offset: 0,
            byte_len: APPLE_SILICON_PAGE_BYTES,
        },
        MetalTensorSlice {
            name: "blk.0.attn_k.weight".into(),
            byte_offset: APPLE_SILICON_PAGE_BYTES,
            byte_len: APPLE_SILICON_PAGE_BYTES,
        },
    ];
    let exact_bytes = 2 * APPLE_SILICON_PAGE_BYTES;
    // Exact fit: aligned_buffer_bytes == recommended_max_working_set_bytes AND slice end == file_bytes
    let plan = MetalMmapPlan::build(0x1_0000_0000, exact_bytes, exact_bytes, slices)
        .expect("exact-fit Metal mmap plan must succeed");
    assert_eq!(plan.aligned_buffer_bytes, exact_bytes);
    assert_eq!(plan.page_count(), 2);
    assert_eq!(plan.slices.len(), 2);

    // 1 byte over working set must fail closed
    assert!(MetalMmapPlan::build(0x1_0000_0000, exact_bytes + 1, exact_bytes, vec![]).is_err());
    // 1 byte over file_bytes on slice must fail closed
    let oob_by_one = vec![MetalTensorSlice {
        name: "oob".into(),
        byte_offset: exact_bytes,
        byte_len: 1,
    }];
    assert!(MetalMmapPlan::build(0x1_0000_0000, exact_bytes, exact_bytes, oob_by_one).is_err());
}

#[test]
fn mhw_metal_01_refuses_unaligned_overflow_and_oom() {
    assert!(MetalMmapPlan::build(0x1000, 65536, 1024 * 1024, vec![]).is_err());
    assert!(MetalMmapPlan::build(0x4000, 0, 1024 * 1024, vec![]).is_err());
    assert!(MetalMmapPlan::build(0x4000, usize::MAX - 1, 1024 * 1024, vec![]).is_err());
    assert!(MetalMmapPlan::build(0x4000, 20 * 1024 * 1024, 16 * 1024 * 1024, vec![]).is_err());
    // Slice offset + len overflow must fail closed (never wrap to 0)
    let ov_slice = vec![MetalTensorSlice {
        name: "ov".into(),
        byte_offset: usize::MAX - 1,
        byte_len: 2,
    }];
    assert!(MetalMmapPlan::build(0x4000, 65536, 1024 * 1024, ov_slice).is_err());
}
