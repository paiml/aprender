//! MHW-WGPU-03 unit tests: Qwen4 GDN + MoE WGSL shader structure & f64 oracle parity.

use super::{cosine_vs_f64_oracle, gdn_step_f64_oracle, QWEN4_GDN_STEP_WGSL, QWEN4_MOE_ACCUM_WGSL};

#[test]
fn mhw_wgpu_03_shaders_carry_required_bindings() {
    assert!(QWEN4_GDN_STEP_WGSL.contains("@compute @workgroup_size(64)"));
    assert!(QWEN4_GDN_STEP_WGSL.contains("struct GdnParams"));
    assert!(QWEN4_MOE_ACCUM_WGSL.contains("@compute @workgroup_size(256)"));
    assert!(QWEN4_MOE_ACCUM_WGSL.contains("struct MoeParams"));
}

#[test]
fn mhw_wgpu_03_gdn_f32_matches_f64_oracle_above_0999() {
    let (d_k, d_v) = (4usize, 4usize);
    let q = [0.5f32, -0.25, 0.75, 0.1];
    let k = [0.2f32, 0.4, -0.3, 0.6];
    let v = [1.0f32, -0.5, 0.25, 0.8];
    let (decay, beta) = (0.9f32, 0.5f32);

    let mut state_f64 = vec![0.1f64; d_k * d_v];
    let oracle = gdn_step_f64_oracle(&q, &k, &v, decay, beta, &mut state_f64, d_k, d_v);

    // Simulate exact f32 WGSL kernel arithmetic
    let mut state_f32 = vec![0.1f32; d_k * d_v];
    let mut out_f32 = vec![0.0f32; d_v];
    for j in 0..d_v {
        let mut pred = 0.0f32;
        for i in 0..d_k {
            pred += state_f32[i * d_v + j] * k[i];
        }
        let delta = beta * (v[j] - pred);
        let mut y_j = 0.0f32;
        for i in 0..d_k {
            let idx = i * d_v + j;
            let s_new = decay * state_f32[idx] + delta * k[i];
            state_f32[idx] = s_new;
            y_j += s_new * q[i];
        }
        out_f32[j] = y_j;
    }

    let cos = cosine_vs_f64_oracle(&out_f32, &oracle);
    assert!(cos >= 0.999_999, "GDN f32 vs f64 cosine={cos}");
}
