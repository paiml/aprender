//! MHW-ROCM-02b unit tests: Wave32/Wave64 HIP Q8_0 GEMV kernel invariants & launch planner.

use super::{RocmQ8_0LaunchPlan, ROCM_Q8_0_GEMV_HIP};

#[test]
fn mhw_rocm_02b_hip_source_has_ordered_wave_reduction_and_34b_blocks() {
    let expected_define = "\
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#define APR_WAVE_SIZE 64
#else
#define APR_WAVE_SIZE 32
#endif";
    assert!(ROCM_Q8_0_GEMV_HIP.contains(expected_define));
    assert!(ROCM_Q8_0_GEMV_HIP.contains("uint64_t active_mask = __ballot(row < n);"));
    assert!(ROCM_Q8_0_GEMV_HIP.contains("if ((active_mask & (1ULL << lane)) == 0ULL) { return; }"));
    assert!(ROCM_Q8_0_GEMV_HIP.contains("34ULL"));
    let expected_reduce = "\
#if APR_WAVE_SIZE == 64
    v += __shfl_down(v, 32);
#endif
    v += __shfl_down(v, 16);
    v += __shfl_down(v, 8);
    v += __shfl_down(v, 4);
    v += __shfl_down(v, 2);
    v += __shfl_down(v, 1);
    return v;";
    assert!(ROCM_Q8_0_GEMV_HIP.contains(expected_reduce));
    for delta in [32, 16, 8, 4, 2, 1] {
        assert_eq!(
            ROCM_Q8_0_GEMV_HIP
                .matches(&format!("__shfl_down(v, {delta})"))
                .count(),
            1
        );
    }
}

#[test]
fn mhw_rocm_02b_launch_plan_wave32_vs_wave64_and_boundaries() {
    let rdna = RocmQ8_0LaunchPlan::plan(4096, 2048, 32).expect("RDNA Wave32 Q8_0 plan");
    assert_eq!(rdna.rows_per_block, 8);
    assert_eq!(rdna.block_x, 256);
    assert_eq!(rdna.grid_x, 512);
    assert_eq!(rdna.num_blocks, 64);

    let cdna = RocmQ8_0LaunchPlan::plan(4096, 2048, 64).expect("CDNA Wave64 Q8_0 plan");
    assert_eq!(cdna.rows_per_block, 4);
    assert_eq!(cdna.block_x, 256);
    assert_eq!(cdna.grid_x, 1024);
    assert_eq!(cdna.num_blocks, 64);

    // Non-multiples + unit boundaries (kills n==0->n<=1 and k==0->k<=1)
    let unit_n = RocmQ8_0LaunchPlan::plan(1, 32, 32).expect("1x32 Wave32");
    assert_eq!(unit_n.grid_x, 1);
    assert_eq!(unit_n.num_blocks, 1);
    let unit_k = RocmQ8_0LaunchPlan::plan(32, 1, 32).expect("32x1 Wave32");
    assert_eq!(unit_k.grid_x, 4);
    assert_eq!(unit_k.num_blocks, 1);

    let odd = RocmQ8_0LaunchPlan::plan(9, 33, 32).expect("9x33 Wave32");
    assert_eq!(odd.grid_x, 2);
    assert_eq!(odd.num_blocks, 2);

    // Pin exact error messages + reject 0, 16, 33, 48, 63, 128 wavefronts + double-fault ordering
    for bad_wf in [0u32, 16, 33, 48, 63, 128] {
        let err = RocmQ8_0LaunchPlan::plan(4096, 2048, bad_wf).expect_err("bad wavefront");
        assert_eq!(
            err,
            format!("rocm q8_0_gemv: invalid wavefront_size {bad_wf} (must be 32 or 64)")
        );
    }
    let err_n = RocmQ8_0LaunchPlan::plan(0, 32, 32).expect_err("n==0");
    assert_eq!(err_n, "rocm q8_0_gemv: n and k must be > 0");
    let err_k = RocmQ8_0LaunchPlan::plan(32, 0, 32).expect_err("k==0");
    assert_eq!(err_k, "rocm q8_0_gemv: n and k must be > 0");
    // Double-fault (n==0 or k==0 AND invalid wavefront): n/k guard runs first
    let err_both = RocmQ8_0LaunchPlan::plan(0, 32, 16).expect_err("n double fault");
    assert_eq!(err_both, "rocm q8_0_gemv: n and k must be > 0");
    let err_both_k = RocmQ8_0LaunchPlan::plan(32, 0, 16).expect_err("k double fault");
    assert_eq!(err_both_k, "rocm q8_0_gemv: n and k must be > 0");
}
