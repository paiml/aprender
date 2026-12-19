//! MHW-METAL-02a unit tests: MSL `q4k_gemv_simd` shader invariants & non-multiple dispatch planner.

use super::{MetalQ4kDispatch, METAL_Q4K_GEMV_MSL, METAL_SIMDGROUP_WIDTH, Q4K_SUPERBLOCK_BYTES};

#[test]
fn mhw_metal_02a_msl_uses_simd_sum_and_144b_q4k_stride() {
    assert!(METAL_Q4K_GEMV_MSL.contains("simd_sum(acc)"));
    assert!(METAL_Q4K_GEMV_MSL.contains("144ul"));
    assert!(METAL_Q4K_GEMV_MSL.contains("weight_byte_offset"));
    assert_eq!(METAL_SIMDGROUP_WIDTH, 32);
    assert_eq!(Q4K_SUPERBLOCK_BYTES, 144);
}

#[test]
fn mhw_metal_02a_dispatch_plan_div_ceil_and_fail_closed() {
    let d = MetalQ4kDispatch::plan(3584, 18944).expect("valid Qwen2.5-7B dims");
    assert_eq!(d.threadgroups_x, 896);
    assert_eq!(d.threads_per_threadgroup, 128);
    assert_eq!(d.num_superblocks, 74);

    // Non-multiples pin div_ceil (kills n/4 and k/256 mutants)
    let tiny = MetalQ4kDispatch::plan(1, 1).expect("1x1");
    assert_eq!(tiny.threadgroups_x, 1);
    assert_eq!(tiny.num_superblocks, 1);

    let odd = MetalQ4kDispatch::plan(5, 257).expect("5x257");
    assert_eq!(odd.threadgroups_x, 2);
    assert_eq!(odd.num_superblocks, 2);

    assert!(MetalQ4kDispatch::plan(0, 256).is_err());
    assert!(MetalQ4kDispatch::plan(256, 0).is_err());
}
