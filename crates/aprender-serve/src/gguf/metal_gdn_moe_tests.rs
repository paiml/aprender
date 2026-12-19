//! MHW-METAL-02d unit tests: MSL GDN + MoE source invariants & dispatch geometry.

use super::{gdn_step_f64_oracle, MetalGdnMoeDispatch, METAL_GDN_MOE_MSL};

#[test]
fn mhw_metal_02d_msl_contains_gdn_and_moe_kernels() {
    assert!(METAL_GDN_MOE_MSL.contains("kernel void gdn_recurrent_step"));
    // Pin decay-before-pred ordering matching aprender-gpu::kernels::gdn::delta_rule
    let decay_pos = METAL_GDN_MOE_MSL
        .find("float s_dec = decay * state[idx];")
        .expect("decay before pred");
    let pred_pos = METAL_GDN_MOE_MSL
        .find("pred += s_dec * k[qk_base + i];")
        .expect("pred dot");
    let upd_pos = METAL_GDN_MOE_MSL
        .find("float s_new = state[idx] + delta * k[qk_base + i];")
        .expect("state update");
    assert!(decay_pos < pred_pos && pred_pos < upd_pos);
    assert!(METAL_GDN_MOE_MSL.contains("kernel void moe_weighted_accum"));
    assert!(METAL_GDN_MOE_MSL.contains("acc += weights[e] * expert_outs[e * p.hidden_dim + d];"));
}

#[test]
fn mhw_metal_02d_gdn_oracle_enforces_decay_before_pred_convention() {
    // decay=0.5, beta=1, S=[1], k=[1], v=[0], q=[1] -> S_dec=0.5, pred=0.5, delta=-0.5, S_new=0, y=0
    let mut s1 = vec![1.0f64];
    let y1 = gdn_step_f64_oracle(&[1.0], &[1.0], &[0.0], 0.5, 1.0, &mut s1, 1, 1).expect("1x1");
    assert!((s1[0] - 0.0).abs() < 1e-12);
    assert!((y1[0] - 0.0).abs() < 1e-12);

    // Non-symmetric 2x2 state + two nonzero k/q entries (kills transpose/q<->k bugs)
    let mut s2 = vec![1.0, 2.0, 3.0, 4.0];
    let y2 = gdn_step_f64_oracle(
        &[0.5, -1.0],
        &[2.0, 1.0],
        &[1.0, 3.0],
        0.5,
        0.25,
        &mut s2,
        2,
        2,
    )
    .expect("2x2");
    // After decay 0.5: S = [[0.5, 1.0], [1.5, 2.0]]; pred = [0.5*2+1.5*1, 1.0*2+2.0*1] = [2.5, 4.0]
    // delta = 0.25 * ([1, 3] - [2.5, 4.0]) = [-0.375, -0.25]
    // S_new = [[-0.25, 0.5], [1.125, 1.75]]; y = [0.5*(-0.25) - 1.125, 0.5*0.5 - 1.75] = [-1.25, -1.5]
    assert!((y2[0] - (-1.25)).abs() < 1e-12);
    assert!((y2[1] - (-1.5)).abs() < 1e-12);
    assert!((s2[0] - (-0.25)).abs() < 1e-12);
    assert!((s2[1] - 0.5).abs() < 1e-12);
    assert!((s2[2] - 1.125).abs() < 1e-12);
    assert!((s2[3] - 1.75).abs() < 1e-12);

    // Fail-closed validation (matching empty slices isolate d_k==0 and d_v==0 guards)
    assert!(gdn_step_f64_oracle(&[], &[], &[1.0], 0.5, 1.0, &mut [], 0, 1).is_err());
    assert!(gdn_step_f64_oracle(&[1.0], &[1.0], &[], 0.5, 1.0, &mut [], 1, 0).is_err());
    assert!(gdn_step_f64_oracle(&[1.0], &[1.0], &[1.0], 0.5, 1.0, &mut [], 1, 1).is_err());
    assert!(gdn_step_f64_oracle(&[1.0], &[1.0], &[1.0], 0.5, 1.0, &mut [0.0, 0.0], 1, 1).is_err());
    assert!(gdn_step_f64_oracle(&[1.0, 2.0], &[1.0], &[1.0], 0.5, 1.0, &mut [0.0], 1, 1).is_err());
    assert!(gdn_step_f64_oracle(&[1.0], &[1.0, 2.0], &[1.0], 0.5, 1.0, &mut [0.0], 1, 1).is_err());
    assert!(gdn_step_f64_oracle(&[1.0], &[1.0], &[1.0, 2.0], 0.5, 1.0, &mut [0.0], 1, 1).is_err());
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
