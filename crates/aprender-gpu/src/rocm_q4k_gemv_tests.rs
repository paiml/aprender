//! MHW-ROCM-02a unit tests: Wave32/Wave64 HIP Q4_K GEMV kernel invariants & launch planner.

use super::{RocmQ4kLaunchPlan, ROCM_Q4K_GEMV_HIP};

#[test]
fn mhw_rocm_02a_hip_source_handles_wave32_and_wave64_with_u64_ballot() {
    let expected_define = "\
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#define APR_WAVE_SIZE 64
#else
#define APR_WAVE_SIZE 32
#endif";
    assert!(
        ROCM_Q4K_GEMV_HIP.contains(expected_define),
        "wavefront define block must set APR_WAVE_SIZE 64 on Wave64 and 32 otherwise"
    );
    assert!(ROCM_Q4K_GEMV_HIP.contains("uint64_t active_mask = __ballot(row < n);"));
    assert!(ROCM_Q4K_GEMV_HIP.contains("if ((active_mask & (1ULL << lane)) == 0ULL) { return; }"));
    assert!(ROCM_Q4K_GEMV_HIP
        .contains("for (uint32_t sb = lane; sb < num_superblocks; sb += APR_WAVE_SIZE)"));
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
    assert!(
        ROCM_Q4K_GEMV_HIP.contains(expected_reduce),
        "wave reduction block must guard step 32 inside #if APR_WAVE_SIZE == 64..#endif and run 16..1 in order"
    );
    for delta in [32, 16, 8, 4, 2, 1] {
        let needle = format!("__shfl_down(v, {delta})");
        assert_eq!(
            ROCM_Q4K_GEMV_HIP.matches(&needle).count(),
            1,
            "expected exactly one occurrence of {needle}"
        );
    }
    assert!(ROCM_Q4K_GEMV_HIP.contains("144ULL"));
}

#[test]
fn mhw_rocm_02a_launch_plan_wave32_vs_wave64_and_boundaries() {
    let rdna = RocmQ4kLaunchPlan::plan(3584, 18944, 32).expect("RDNA Wave32 plan");
    assert_eq!(rdna.rows_per_block, 8);
    assert_eq!(rdna.block_x, 256);
    assert_eq!(rdna.grid_x, 448);
    assert_eq!(rdna.num_superblocks, 74);

    let cdna = RocmQ4kLaunchPlan::plan(3584, 18944, 64).expect("CDNA Wave64 plan");
    assert_eq!(cdna.rows_per_block, 4);
    assert_eq!(cdna.block_x, 256);
    assert_eq!(cdna.grid_x, 896);
    assert_eq!(cdna.num_superblocks, 74);

    // Non-multiples pin div_ceil
    let odd32 = RocmQ4kLaunchPlan::plan(9, 257, 32).expect("9x257 Wave32");
    assert_eq!(odd32.grid_x, 2);
    assert_eq!(odd32.num_superblocks, 2);

    // Fail-closed guards for n==0, k==0, invalid wavefront
    assert!(RocmQ4kLaunchPlan::plan(3584, 18944, 16).is_err());
    assert!(RocmQ4kLaunchPlan::plan(0, 256, 32).is_err());
    assert!(RocmQ4kLaunchPlan::plan(3584, 0, 32).is_err());
}
