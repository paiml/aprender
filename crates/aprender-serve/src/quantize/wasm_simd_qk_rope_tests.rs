use super::*;

#[test]
fn validate_qk_rmsnorm_rope_accepts_valid_and_rejects_all_bad_shapes() {
    assert_eq!(
        validate_qk_rmsnorm_rope([8, 8, 4, 4, 8], 8, 1e-6).expect("ok"),
        1
    );
    assert_eq!(
        validate_qk_rmsnorm_rope([32, 16, 8, 8, 32], 16, 0.0).expect("eps=0"),
        2
    );
    // Bad eps
    assert!(validate_qk_rmsnorm_rope([8, 8, 4, 4, 8], 8, -1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([8, 8, 4, 4, 8], 8, f32::NAN).is_err());
    assert!(validate_qk_rmsnorm_rope([8, 8, 4, 4, 8], 8, f32::INFINITY).is_err());
    // Bad head_dim (0, not multiple of 8)
    assert!(validate_qk_rmsnorm_rope([8, 8, 4, 4, 8], 0, 1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([4, 4, 2, 2, 4], 4, 1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([12, 12, 6, 6, 12], 12, 1e-6).is_err());
    // Bad x_len (0, unaligned)
    assert!(validate_qk_rmsnorm_rope([0, 8, 4, 4, 0], 8, 1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([7, 8, 4, 4, 7], 8, 1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([9, 8, 4, 4, 9], 8, 1e-6).is_err());
    // Shorter and longer w, cos, sin, out (kills != -> < and != -> >)
    assert!(validate_qk_rmsnorm_rope([16, 8, 8, 8, 16], 16, 1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([16, 24, 8, 8, 16], 16, 1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([16, 16, 4, 8, 16], 16, 1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([16, 16, 12, 8, 16], 16, 1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([16, 16, 8, 4, 16], 16, 1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([16, 16, 8, 12, 16], 16, 1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([16, 16, 8, 8, 8], 16, 1e-6).is_err());
    assert!(validate_qk_rmsnorm_rope([16, 16, 8, 8, 24], 16, 1e-6).is_err());
}

#[test]
fn fused_qk_rmsnorm_rope_into_and_inplace_match_unfused_bit_exact() {
    let (num_heads, head_dim, half) = (3, 16, 8);
    let x: Vec<f32> = (0..num_heads * head_dim)
        .map(|i| ((i * 19 + 7) % 53) as f32 * 0.1 - 2.6)
        .collect();
    let w: Vec<f32> = (0..head_dim).map(|i| 0.4 + i as f32 * 0.13).collect();
    let cos: Vec<f32> = (0..half).map(|i| (i as f32 * 0.37).cos()).collect();
    let sin: Vec<f32> = (0..half).map(|i| (i as f32 * 0.37).sin()).collect();
    let eps = 1e-5f32;

    let mut out = vec![0.0f32; x.len()];
    fused_qk_rmsnorm_rope_into(&x, &w, &cos, &sin, head_dim, eps, &mut out).expect("into ok");

    let mut inp = x.clone();
    fused_qk_rmsnorm_rope_inplace(&mut inp, &w, &cos, &sin, head_dim, eps).expect("inplace ok");
    assert_eq!(out, inp);

    // Bit-exact verification against unfused per-head RMSNorm + NeoX RoPE
    for h in 0..num_heads {
        let base = h * head_dim;
        let ss: f32 = x[base..base + head_dim].iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for i in 0..half {
            let n1 = (x[base + i] * inv) * w[i];
            let n2 = (x[base + half + i] * inv) * w[half + i];
            let exp1 = n1 * cos[i] - n2 * sin[i];
            let exp2 = n1 * sin[i] + n2 * cos[i];
            assert_eq!(out[base + i].to_bits(), exp1.to_bits());
            assert_eq!(out[base + half + i].to_bits(), exp2.to_bits());
        }
    }
}

#[test]
fn fused_qk_rmsnorm_rope_kills_eps_sign_and_axis_swap_mutants() {
    // 1. eps = 3.0 with x = [1.0; 8] -> inv_rms = 0.5 exact; cos = 0.0, sin = 1.0 -> pure 90 deg rotation
    //    out1 = -n2 = -(0.5 * w2), out2 = +n1 = +(0.5 * w1)
    let x = vec![1.0f32; 8];
    let w = vec![2.0, 2.0, 2.0, 2.0, 6.0, 6.0, 6.0, 6.0];
    let cos = vec![0.0f32; 4];
    let sin = vec![1.0f32; 4];
    let mut out = vec![0.0f32; 8];
    fused_qk_rmsnorm_rope_into(&x, &w, &cos, &sin, 8, 3.0, &mut out).expect("rot90 ok");
    for i in 0..4 {
        assert_eq!(out[i].to_bits(), (-3.0f32).to_bits());
        assert_eq!(out[4 + i].to_bits(), 1.0f32.to_bits());
    }

    let mut inp = x.clone();
    fused_qk_rmsnorm_rope_inplace(&mut inp, &w, &cos, &sin, 8, 3.0).expect("inplace rot90 ok");
    assert_eq!(inp, out);

    // 2. Reject invalid shape on both public entry points
    let mut bad_out = vec![0.0f32; 4];
    assert!(fused_qk_rmsnorm_rope_into(&x, &w, &cos, &sin, 8, 1e-6, &mut bad_out).is_err());
    let mut bad_inp = vec![1.0f32; 7];
    assert!(fused_qk_rmsnorm_rope_inplace(&mut bad_inp, &w, &cos, &sin, 8, 1e-6).is_err());
}
