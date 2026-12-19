//! MHW-WGPU-03 unit tests: Qwen4 GDN + MoE WGSL shader structure & pure-Rust f64 oracle math.
//! (Live GPU WGSL execution parity runs in MHW-WGPU-04 on Vulkan/Metal silicon.)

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
fn mhw_wgpu_03_gdn_and_moe_f64_oracles_match_f32_math_above_0999() {
    let (d_k, d_v) = (4usize, 4usize);
    let q = [0.5f32, -0.25, 0.75, 0.1];
    let k = [0.2f32, 0.4, -0.3, 0.6];
    let v = [1.0f32, -0.5, 0.25, 0.8];
    let (decay, beta) = (0.9f32, 0.5f32);

    let mut state_f64 = vec![0.1f64; d_k * d_v];
    let gdn_oracle = gdn_step_f64_oracle(&q, &k, &v, decay, beta, &mut state_f64, d_k, d_v);

    // Changing decay must change the oracle output
    let mut state_no_decay = vec![0.1f64; d_k * d_v];
    let gdn_no_decay = gdn_step_f64_oracle(&q, &k, &v, 1.0, beta, &mut state_no_decay, d_k, d_v);
    assert_ne!(gdn_oracle, gdn_no_decay);

    let gdn_f32: Vec<f32> = gdn_oracle.iter().map(|&x| x as f32).collect();
    assert!(cosine_vs_f64_oracle(&gdn_f32, &gdn_oracle) >= 0.999_999);

    // MoE weighted accumulation oracle
    let experts = [1.0f32, -2.0, 0.5, 4.0, -1.0, 3.0, 2.0, -0.5];
    let weights = [0.7f32, 0.3f32];
    let moe_oracle = moe_accum_f64_oracle(&experts, &weights, 4);
    let expected = [0.4f32, -0.5, 0.95, 2.65];
    assert!(cosine_vs_f64_oracle(&expected, &moe_oracle) >= 0.999_999);
}
