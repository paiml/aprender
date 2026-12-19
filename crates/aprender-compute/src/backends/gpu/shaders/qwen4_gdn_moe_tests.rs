//! MHW-WGPU-03 unit tests: Qwen4 GDN + MoE WGSL shader structure & pure-Rust f64 oracle math.
//! Note: WGSL shaders are NOT executed here; live GPU WGSL execution runs in MHW-WGPU-04.

use super::{
    cosine_vs_f64_oracle, gdn_step_f64_oracle, moe_accum_f64_oracle, QWEN4_GDN_STEP_WGSL,
    QWEN4_MOE_ACCUM_WGSL,
};

#[test]
fn mhw_wgpu_03_shaders_carry_required_bindings_and_recurrence() {
    assert!(QWEN4_GDN_STEP_WGSL.contains("@compute @workgroup_size(64)"));
    assert!(QWEN4_GDN_STEP_WGSL.contains("struct GdnParams"));
    assert!(QWEN4_GDN_STEP_WGSL.contains("decay * state[idx] + delta * k[qk_base + i]"));
    assert!(QWEN4_MOE_ACCUM_WGSL.contains("@compute @workgroup_size(256)"));
    assert!(QWEN4_MOE_ACCUM_WGSL.contains("struct MoeParams"));
    assert!(QWEN4_MOE_ACCUM_WGSL.contains("weights[e] * expert_outs[e * params.hidden_dim + d]"));
}

#[test]
fn mhw_wgpu_03_gdn_and_moe_f64_oracles_match_closed_form_values() {
    // 2x2 GDN step with non-symmetric S_0, two nonzero k, and q != k
    // (kills transposed state[j*d_v+i], q[i]->k[i], and decay-drop mutants):
    // S_0 = [[1, 2], [3, 4]], k = [1, 2], v = [10, 20], q = [2, -1], decay = 0.5, beta = 0.5
    // pred = S_0^T k = [1*1 + 3*2, 2*1 + 4*2] = [7.0, 10.0] (transposed gives [5.0, 11.0])
    // delta = 0.5 * (v - pred) = [1.5, 5.0]
    // S_1 = 0.5 * S_0 + k outer delta = [[2.0, 6.0], [4.5, 12.0]]
    // y = S_1^T q = [2*2 + 4.5*(-1), 6*2 + 12*(-1)] = [-0.5, 0.0]
    let mut state = vec![1.0f64, 2.0, 3.0, 4.0];
    let y =
        gdn_step_f64_oracle(&[2.0, -1.0], &[1.0, 2.0], &[10.0, 20.0], 0.5, 0.5, &mut state, 2, 2);
    assert!((y[0] - (-0.5)).abs() < 1e-12, "y[0]={}", y[0]);
    assert!((y[1] - 0.0).abs() < 1e-12, "y[1]={}", y[1]);
    assert!((state[0] - 2.0).abs() < 1e-12, "s00={}", state[0]);
    assert!((state[1] - 6.0).abs() < 1e-12, "s01={}", state[1]);
    assert!((state[2] - 4.5).abs() < 1e-12, "s10={}", state[2]);
    assert!((state[3] - 12.0).abs() < 1e-12, "s11={}", state[3]);

    // Rectangular d_k=2, d_v=3 with distinct decay=0.25 != beta=0.5 (kills stride AND decay/beta swap):
    // S_0 = [[1,2,3],[4,5,6]], k=[1,2], q=[2,-1], v=[10,20,30], decay=0.25, beta=0.5
    // pred = [9, 12, 15], delta = [0.5, 4.0, 7.5]
    // S_1 = [[0.75, 4.5, 8.25], [2.0, 9.25, 16.5]], y = S_1^T q = [-0.5, -0.25, 0.0]
    let mut rect_state = vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let rect_y = gdn_step_f64_oracle(
        &[2.0, -1.0],
        &[1.0, 2.0],
        &[10.0, 20.0, 30.0],
        0.25,
        0.5,
        &mut rect_state,
        2,
        3,
    );
    assert!((rect_y[0] - (-0.5)).abs() < 1e-12, "rect_y[0]={}", rect_y[0]);
    assert!((rect_y[1] - (-0.25)).abs() < 1e-12, "rect_y[1]={}", rect_y[1]);
    assert!((rect_y[2] - 0.0).abs() < 1e-12, "rect_y[2]={}", rect_y[2]);
    assert!((rect_state[5] - 16.5).abs() < 1e-12, "s12={}", rect_state[5]);

    // MoE weighted accumulation checked elementwise (not scale-blind cosine)
    let experts = [1.0f32, -2.0, 0.5, 4.0, -1.0, 3.0, 2.0, -0.5];
    let weights = [0.7f32, 0.3f32];
    let moe_oracle = moe_accum_f64_oracle(&experts, &weights, 4);
    let expected = [0.4f64, -0.5, 0.95, 2.65];
    for (got, want) in moe_oracle.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-6, "moe mismatch: got={got} want={want}");
    }
    let expected_f32: Vec<f32> = expected.iter().map(|&v| v as f32).collect();
    assert!((cosine_vs_f64_oracle(&expected_f32, &moe_oracle) - 1.0).abs() < 1e-6);
    // Scaled copy must still have cosine == 1.0 (kills missing na.sqrt() / nb.sqrt() normalization)
    let scaled_f32: Vec<f32> = expected_f32.iter().map(|&v| v * 3.0).collect();
    assert!((cosine_vs_f64_oracle(&scaled_f32, &moe_oracle) - 1.0).abs() < 1e-6);
    // Orthogonal pair has cosine == 0.0; zero candidate or zero oracle returns 0.0 (not NaN; kills || -> &&)
    assert!(cosine_vs_f64_oracle(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-12);
    assert_eq!(cosine_vs_f64_oracle(&[0.0, 0.0], &[1.0, 2.0]), 0.0);
    assert_eq!(cosine_vs_f64_oracle(&[1.0, 2.0], &[0.0, 0.0]), 0.0);
}
