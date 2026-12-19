//! MHW-METAL-02b unit tests: Apple Silicon MSL Q8_0 GEMV source & dispatch geometry.

use super::{MetalQ8_0Dispatch, METAL_Q8_0_GEMV_MSL};

#[test]
fn mhw_metal_02b_msl_source_uses_simd_sum_and_34b_q8_0_blocks() {
    assert!(METAL_Q8_0_GEMV_MSL.contains("kernel void q8_0_gemv_simd"));
    assert!(METAL_Q8_0_GEMV_MSL.contains("float sum = simd_sum(acc);"));
    assert!(METAL_Q8_0_GEMV_MSL.contains("34UL"));
    assert!(METAL_Q8_0_GEMV_MSL.contains("device const int8_t* qs"));
}

#[test]
fn mhw_metal_02b_dispatch_plan_div_ceil_and_fail_closed() {
    let exact = MetalQ8_0Dispatch::plan(4096, 2048).expect("4096x2048 Q8_0 plan");
    assert_eq!(exact.threadgroups_x, 1024);
    assert_eq!(exact.threads_per_threadgroup, 128);
    assert_eq!(exact.num_blocks, 64);

    // Non-multiples pin div_ceil
    let one = MetalQ8_0Dispatch::plan(1, 1).expect("1x1 plan");
    assert_eq!(one.threadgroups_x, 1);
    assert_eq!(one.num_blocks, 1);

    let odd = MetalQ8_0Dispatch::plan(5, 33).expect("5x33 plan");
    assert_eq!(odd.threadgroups_x, 2);
    assert_eq!(odd.num_blocks, 2);

    assert!(MetalQ8_0Dispatch::plan(0, 32).is_err());
    assert!(MetalQ8_0Dispatch::plan(32, 0).is_err());
}
