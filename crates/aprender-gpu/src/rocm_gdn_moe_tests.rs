//! MHW-ROCM-02d unit tests: HIP GDN + MoE source invariants & launch geometry.

use super::{RocmGdnMoeLaunch, ROCM_GDN_MOE_HIP};

#[test]
fn mhw_rocm_02d_hip_contains_gdn_and_moe_kernels() {
    assert!(ROCM_GDN_MOE_HIP.contains("apr_gdn_recurrent_step_hip"));
    let decay_pos = ROCM_GDN_MOE_HIP
        .find("float s_dec = decay * state[idx];")
        .expect("decay");
    let pred_pos = ROCM_GDN_MOE_HIP
        .find("pred += s_dec * k[qk_base + i];")
        .expect("pred");
    let upd_pos = ROCM_GDN_MOE_HIP
        .find("float s_new = state[idx] + delta * k[qk_base + i];")
        .expect("upd");
    assert!(decay_pos < pred_pos && pred_pos < upd_pos);
    assert!(ROCM_GDN_MOE_HIP.contains("apr_moe_weighted_accum_hip"));
    assert!(ROCM_GDN_MOE_HIP.contains("acc += weights[e] * expert_outs[e * hidden_dim + d];"));
}

#[test]
fn mhw_rocm_02d_launch_plan_div_ceil_and_fail_closed() {
    let exact = RocmGdnMoeLaunch::plan(16, 128, 2048).expect("16x128x2048");
    assert_eq!(exact.gdn_grid_x, 2);
    assert_eq!(exact.gdn_grid_y, 16);
    assert_eq!(exact.gdn_block_x, 64);
    assert_eq!(exact.moe_grid_x, 8);
    assert_eq!(exact.moe_block_x, 256);

    let odd = RocmGdnMoeLaunch::plan(3, 65, 257).expect("odd dims");
    assert_eq!(odd.gdn_grid_x, 2);
    assert_eq!(odd.gdn_grid_y, 3);
    assert_eq!(odd.gdn_block_x, 64);
    assert_eq!(odd.moe_grid_x, 2);
    assert_eq!(odd.moe_block_x, 256);

    let unit = RocmGdnMoeLaunch::plan(1, 1, 1).expect("1x1x1");
    assert_eq!(unit.gdn_grid_x, 1);
    assert_eq!(unit.gdn_grid_y, 1);
    assert_eq!(unit.gdn_block_x, 64);
    assert_eq!(unit.moe_grid_x, 1);
    assert_eq!(unit.moe_block_x, 256);

    let max = RocmGdnMoeLaunch::plan(u32::MAX, u32::MAX, u32::MAX).expect("u32::MAX");
    assert_eq!(max.gdn_grid_x, u32::MAX.div_ceil(64));
    assert_eq!(max.gdn_grid_y, u32::MAX);
    assert_eq!(max.moe_grid_x, u32::MAX.div_ceil(256));

    assert!(RocmGdnMoeLaunch::plan(0, 64, 256).is_err());
    assert!(RocmGdnMoeLaunch::plan(4, 0, 256).is_err());
    assert!(RocmGdnMoeLaunch::plan(4, 64, 0).is_err());
}
