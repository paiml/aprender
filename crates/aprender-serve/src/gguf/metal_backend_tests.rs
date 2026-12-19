//! MHW-METAL-01 unit tests: 16 KiB page alignment, unified-memory budget, and fail-closed checks.

use super::{MetalMmapPlan, MetalTensorSlice, APPLE_SILICON_PAGE_BYTES};

#[test]
fn mhw_metal_01_align_up_16k_boundaries() {
    assert_eq!(MetalMmapPlan::align_up_16k(0), 0);
    assert_eq!(MetalMmapPlan::align_up_16k(1), APPLE_SILICON_PAGE_BYTES);
    assert_eq!(
        MetalMmapPlan::align_up_16k(APPLE_SILICON_PAGE_BYTES),
        APPLE_SILICON_PAGE_BYTES
    );
    assert_eq!(
        MetalMmapPlan::align_up_16k(APPLE_SILICON_PAGE_BYTES + 1),
        2 * APPLE_SILICON_PAGE_BYTES
    );
}

#[test]
fn mhw_metal_01_valid_unified_memory_plan_succeeds() {
    let slices = vec![
        MetalTensorSlice {
            name: "blk.0.attn_q.weight".into(),
            byte_offset: 4096,
            byte_len: 1024 * 1024,
        },
        MetalTensorSlice {
            name: "blk.0.attn_k.weight".into(),
            byte_offset: 4096 + 1024 * 1024,
            byte_len: 256 * 1024,
        },
    ];
    let plan = MetalMmapPlan::build(
        0x1_0000_0000, // 16 KiB aligned
        2 * 1024 * 1024 + 7,
        12 * 1024 * 1024 * 1024, // 12 GiB M4 working set
        slices,
    )
    .expect("valid Metal mmap plan must succeed");
    assert_eq!(plan.aligned_buffer_bytes % APPLE_SILICON_PAGE_BYTES, 0);
    assert_eq!(plan.page_count(), 129);
    assert_eq!(plan.slices.len(), 2);
}

#[test]
fn mhw_metal_01_refuses_unaligned_oom_and_oob_slices() {
    // Unaligned base address
    assert!(MetalMmapPlan::build(0x1000, 65536, 1024 * 1024, vec![]).is_err());
    // Zero file bytes
    assert!(MetalMmapPlan::build(0x4000, 0, 1024 * 1024, vec![]).is_err());
    // Exceeds recommendedMaxWorkingSetSize
    assert!(MetalMmapPlan::build(0x4000, 20 * 1024 * 1024, 16 * 1024 * 1024, vec![]).is_err());
    // Tensor slice overflows file_bytes
    let oob = vec![MetalTensorSlice {
        name: "bad.weight".into(),
        byte_offset: 60_000,
        byte_len: 10_000,
    }];
    assert!(MetalMmapPlan::build(0x4000, 65536, 1024 * 1024, oob).is_err());
}
