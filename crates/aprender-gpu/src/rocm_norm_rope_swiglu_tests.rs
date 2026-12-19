//! MHW-ROCM-02c unit tests: Wave32/64 HIP RMSNorm/RoPE/SwiGLU invariants & launch planner.

use super::{RocmElementwiseLaunch, ROCM_NORM_ROPE_SWIGLU_HIP};

#[test]
fn mhw_rocm_02c_hip_source_has_all_kernels_and_ordered_wave_reduction() {
    assert!(ROCM_NORM_ROPE_SWIGLU_HIP.contains("__AMDGCN_WAVEFRONT_SIZE == 64"));
    assert!(ROCM_NORM_ROPE_SWIGLU_HIP.contains("apr_rms_norm_hip"));
    assert!(ROCM_NORM_ROPE_SWIGLU_HIP.contains("apr_rope_hip"));
    assert!(ROCM_NORM_ROPE_SWIGLU_HIP.contains("apr_swiglu_hip"));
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
    assert!(ROCM_NORM_ROPE_SWIGLU_HIP.contains(expected_reduce));
    for delta in [32, 16, 8, 4, 2, 1] {
        assert_eq!(
            ROCM_NORM_ROPE_SWIGLU_HIP
                .matches(&format!("__shfl_down(v, {delta})"))
                .count(),
            1
        );
    }
}

#[test]
fn mhw_rocm_02c_elementwise_launch_div_ceil_and_fail_closed() {
    assert_eq!(
        RocmElementwiseLaunch::plan(1).expect("1 item"),
        RocmElementwiseLaunch {
            grid_x: 1,
            block_x: 256
        }
    );
    assert_eq!(
        RocmElementwiseLaunch::plan(256).expect("256 items"),
        RocmElementwiseLaunch {
            grid_x: 1,
            block_x: 256
        }
    );
    assert_eq!(
        RocmElementwiseLaunch::plan(257).expect("257 items"),
        RocmElementwiseLaunch {
            grid_x: 2,
            block_x: 256
        }
    );
    assert_eq!(
        RocmElementwiseLaunch::plan(u32::MAX).expect("u32::MAX"),
        RocmElementwiseLaunch {
            grid_x: u32::MAX.div_ceil(256),
            block_x: 256
        }
    );
    assert!(RocmElementwiseLaunch::plan(0).is_err());
}
