//! MHW-METAL-02c unit tests: MSL RMSNorm/RoPE/SwiGLU source invariants & f64 oracles.

use super::{rms_norm_f64_oracle, rope_f64_oracle, METAL_NORM_ROPE_SWIGLU_MSL};

#[test]
fn mhw_metal_02c_msl_contains_all_three_kernels() {
    assert!(METAL_NORM_ROPE_SWIGLU_MSL.contains("kernel void rms_norm_simd"));
    assert!(METAL_NORM_ROPE_SWIGLU_MSL.contains("float sg = simd_sum(ss);"));
    assert!(METAL_NORM_ROPE_SWIGLU_MSL.contains("kernel void rope_apply"));
    assert!(METAL_NORM_ROPE_SWIGLU_MSL.contains("p.rope_type == 2u"));
    assert!(METAL_NORM_ROPE_SWIGLU_MSL.contains("kernel void swiglu_mul"));
}

#[test]
fn mhw_metal_02c_rms_norm_and_rope_f64_oracles_match_closed_form() {
    // x = [3, 4], w = [2, 0.5], eps = 0 -> mean_sq = 12.5, inv_rms = 1/sqrt(12.5)
    let y = rms_norm_f64_oracle(&[3.0, 4.0], &[2.0, 0.5], 0.0).expect("rms_norm");
    let inv = 1.0 / 12.5f64.sqrt();
    assert!((y[0] - 3.0 * inv * 2.0).abs() < 1e-12);
    assert!((y[1] - 4.0 * inv * 0.5).abs() < 1e-12);
    assert!(rms_norm_f64_oracle(&[], &[], 1e-5).is_err());
    assert!(rms_norm_f64_oracle(&[1.0], &[1.0, 2.0], 1e-5).is_err());
    assert!(rms_norm_f64_oracle(&[1.0], &[1.0], -1.0).is_err());

    // RoPE pos=1, head_dim=4, theta=10000: pair0 freq=1.0, pair1 freq=0.01
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let neox = rope_f64_oracle(&x, 4, 1, 10_000.0, 2).expect("neox rope");
    let norm = rope_f64_oracle(&x, 4, 1, 10_000.0, 0).expect("norm rope");
    // NeoX pairs (x[0], x[2])=(1,3) at angle=1.0
    let (s0, c0) = 1.0f64.sin_cos();
    assert!((neox[0] - (1.0 * c0 - 3.0 * s0)).abs() < 1e-12);
    assert!((neox[2] - (1.0 * s0 + 3.0 * c0)).abs() < 1e-12);
    // Norm pairs (x[0], x[1])=(1,2) at angle=1.0
    assert!((norm[0] - (1.0 * c0 - 2.0 * s0)).abs() < 1e-12);
    assert!((norm[1] - (1.0 * s0 + 2.0 * c0)).abs() < 1e-12);

    assert!(rope_f64_oracle(&x, 3, 1, 10_000.0, 2).is_err());
    assert!(rope_f64_oracle(&x, 4, 1, 0.0, 2).is_err());
}
