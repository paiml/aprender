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
    // x = [3, 4], w = [2, 0.5], eps = 0 and eps = 3.5 -> mean_sq = 12.5, 12.5 + 3.5 = 16.0
    let y0 = rms_norm_f64_oracle(&[3.0, 4.0], &[2.0, 0.5], 0.0).expect("rms_norm eps=0");
    let inv0 = 1.0 / 12.5f64.sqrt();
    assert!((y0[0] - 3.0 * inv0 * 2.0).abs() < 1e-12);
    assert!((y0[1] - 4.0 * inv0 * 0.5).abs() < 1e-12);
    let y_eps = rms_norm_f64_oracle(&[3.0, 4.0], &[2.0, 0.5], 3.5).expect("rms_norm eps=3.5");
    assert!((y_eps[0] - 3.0 * 0.25 * 2.0).abs() < 1e-12);
    assert!((y_eps[1] - 4.0 * 0.25 * 0.5).abs() < 1e-12);
    assert!(rms_norm_f64_oracle(&[], &[], 1e-5).is_err());
    assert!(rms_norm_f64_oracle(&[1.0], &[1.0, 2.0], 1e-5).is_err());
    assert!(rms_norm_f64_oracle(&[1.0], &[1.0], -1.0).is_err());
    assert!(rms_norm_f64_oracle(&[1.0], &[1.0], f64::NAN).is_err());
    assert!(rms_norm_f64_oracle(&[1.0], &[1.0], f64::INFINITY).is_err());

    // 2 heads x head_dim=4, pos=1, theta=10000: pair0 freq=1.0, pair1 freq=1/10000^0.5 = 0.01
    let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, -1.0, 2.0, 7.0];
    let neox = rope_f64_oracle(&x, 4, 1, 10_000.0, 2).expect("neox rope");
    let norm0 = rope_f64_oracle(&x, 4, 1, 10_000.0, 0).expect("norm0 rope");
    let norm1 = rope_f64_oracle(&x, 4, 1, 10_000.0, 1).expect("norm1 rope");
    let norm3 = rope_f64_oracle(&x, 4, 1, 10_000.0, 3).expect("norm3 rope");
    assert_eq!(norm0, norm1);
    assert_eq!(norm0, norm3); // kills rope_type == 2 -> rope_type > 1

    let (s0, c0) = 1.0f64.sin_cos();
    let (s1, c1) = 0.01f64.sin_cos();
    // Head 0 & Head 1, Pair 0 & Pair 1 in NeoX mode
    assert!((neox[0] - (1.0 * c0 - 3.0 * s0)).abs() < 1e-12);
    assert!((neox[2] - (1.0 * s0 + 3.0 * c0)).abs() < 1e-12);
    assert!((neox[1] - (2.0 * c1 - 4.0 * s1)).abs() < 1e-12);
    assert!((neox[3] - (2.0 * s1 + 4.0 * c1)).abs() < 1e-12);
    assert!((neox[4] - (5.0 * c0 - 2.0 * s0)).abs() < 1e-12);
    assert!((neox[6] - (5.0 * s0 + 2.0 * c0)).abs() < 1e-12);
    assert!((neox[5] - (-1.0 * c1 - 7.0 * s1)).abs() < 1e-12);
    assert!((neox[7] - (-1.0 * s1 + 7.0 * c1)).abs() < 1e-12);

    // Head 0 & Head 1, Pair 0 & Pair 1 in Norm mode
    assert!((norm0[0] - (1.0 * c0 - 2.0 * s0)).abs() < 1e-12);
    assert!((norm0[1] - (1.0 * s0 + 2.0 * c0)).abs() < 1e-12);
    assert!((norm0[2] - (3.0 * c1 - 4.0 * s1)).abs() < 1e-12);
    assert!((norm0[3] - (3.0 * s1 + 4.0 * c1)).abs() < 1e-12);
    assert!((norm0[4] - (5.0 * c0 - (-1.0) * s0)).abs() < 1e-12);
    assert!((norm0[5] - (5.0 * s0 + (-1.0) * c0)).abs() < 1e-12);
    assert!((norm0[6] - (2.0 * c1 - 7.0 * s1)).abs() < 1e-12);
    assert!((norm0[7] - (2.0 * s1 + 7.0 * c1)).abs() < 1e-12);

    // pos=0 identity and pos=2 (angle = 2*freq) kill `pos as f64 * freq -> freq`
    let id0 = rope_f64_oracle(&[1.0, 2.0, 3.0, 4.0], 4, 0, 10_000.0, 1).expect("pos=0");
    assert_eq!(id0, vec![1.0, 2.0, 3.0, 4.0]);
    let pos2 = rope_f64_oracle(&[1.0, 2.0, 3.0, 4.0], 4, 2, 10_000.0, 1).expect("pos=2");
    let (s2, c2) = 2.0f64.sin_cos();
    assert!((pos2[0] - (1.0 * c2 - 2.0 * s2)).abs() < 1e-12);
    assert!((pos2[1] - (1.0 * s2 + 2.0 * c2)).abs() < 1e-12);

    // Validation clauses: head_dim==0, odd head_dim, empty x, ragged len, non-finite/<=0 theta
    assert!(rope_f64_oracle(&x, 0, 1, 10_000.0, 2).is_err());
    assert!(rope_f64_oracle(&x, 3, 1, 10_000.0, 2).is_err());
    assert!(rope_f64_oracle(&[], 4, 1, 10_000.0, 2).is_err());
    assert!(rope_f64_oracle(&[1.0, 2.0, 3.0], 4, 1, 10_000.0, 2).is_err());
    assert!(rope_f64_oracle(&x, 4, 1, 0.0, 2).is_err());
    assert!(rope_f64_oracle(&x, 4, 1, f64::NAN, 2).is_err());
    assert!(rope_f64_oracle(&x, 4, 1, f64::INFINITY, 2).is_err());
}
