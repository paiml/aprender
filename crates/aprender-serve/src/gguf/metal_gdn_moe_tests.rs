//! MHW-METAL-02d unit tests: MSL GDN + MoE source invariants & dispatch geometry.

use super::{MetalGdnMoeDispatch, METAL_GDN_MOE_MSL};

#[test]
fn mhw_metal_02d_msl_contains_gdn_and_moe_kernels() {
    assert!(METAL_GDN_MOE_MSL.contains("kernel void gdn_recurrent_step"));
    assert!(
        METAL_GDN_MOE_MSL.contains("float s_new = decay * state[idx] + delta * k[qk_base + i];")
    );
    assert!(METAL_GDN_MOE_MSL.contains("kernel void moe_weighted_accum"));
    assert!(METAL_GDN_MOE_MSL.contains("acc += weights[e] * expert_outs[e * p.hidden_dim + d];"));
}

#[test]
fn mhw_metal_02d_dispatch_plan_div_ceil_and_fail_closed() {
    let exact = MetalGdnMoeDispatch::plan(16, 128, 2048).expect("16x128x2048");
    assert_eq!(exact.gdn_groups_x, 2);
    assert_eq!(exact.gdn_groups_y, 16);
    assert_eq!(exact.moe_groups_x, 8);

    let odd = MetalGdnMoeDispatch::plan(3, 65, 257).expect("odd dims");
    assert_eq!(odd.gdn_groups_x, 2);
    assert_eq!(odd.gdn_groups_y, 3);
    assert_eq!(odd.moe_groups_x, 2);

    let unit = MetalGdnMoeDispatch::plan(1, 1, 1).expect("1x1x1");
    assert_eq!(unit.gdn_groups_x, 1);
    assert_eq!(unit.gdn_groups_y, 1);
    assert_eq!(unit.moe_groups_x, 1);

    let max = MetalGdnMoeDispatch::plan(u32::MAX, u32::MAX, u32::MAX).expect("u32::MAX");
    assert_eq!(max.gdn_groups_x, u32::MAX.div_ceil(64));
    assert_eq!(max.gdn_groups_y, u32::MAX);
    assert_eq!(max.moe_groups_x, u32::MAX.div_ceil(256));

    assert!(MetalGdnMoeDispatch::plan(0, 64, 256).is_err());
    assert!(MetalGdnMoeDispatch::plan(4, 0, 256).is_err());
    assert!(MetalGdnMoeDispatch::plan(4, 64, 0).is_err());
}
