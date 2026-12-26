
#[test]
fn test_scaled_rope_linear_scaling() {
    // Linear scaling (Code Llama style)
    let scaling = RopeScalingType::Linear { scale: 4.0 };
    let scaled = ScaledRoPE::new(64, 10000.0, scaling).expect("test");

    assert!((scaled.context_length_multiplier() - 4.0).abs() < 1e-6);
    // Linear scaling doesn't change base frequency
    assert!((scaled.scaled_base() - 10000.0).abs() < 1e-6);
    assert!((scaled.mscale() - 1.0).abs() < 1e-6);
}

#[test]
fn test_scaled_rope_ntk_scaling() {
    // NTK-aware scaling
    let scaling = RopeScalingType::Ntk { scale: 4.0 };
    let scaled = ScaledRoPE::new(64, 10000.0, scaling).expect("test");

    assert!((scaled.context_length_multiplier() - 4.0).abs() < 1e-6);
    // NTK should increase base: base' = base * scale^(dim/(dim-2))
    // For dim=64: exponent = 64/62 ≈ 1.032
    // scaled_base = 10000 * 4^1.032 ≈ 41,376
    assert!(scaled.scaled_base() > 10000.0);
    assert!(scaled.scaled_base() > 40000.0);
    assert!((scaled.mscale() - 1.0).abs() < 1e-6);
}

#[test]
fn test_scaled_rope_dynamic_ntk() {
    // Dynamic NTK scaling
    let scaling = RopeScalingType::DynamicNtk {
        original_max_len: 2048,
        target_max_len: 8192,
    };
    let scaled = ScaledRoPE::new(64, 10000.0, scaling).expect("test");

    assert!((scaled.context_length_multiplier() - 4.0).abs() < 1e-6);
    // Should behave like NTK with scale = 4.0
    assert!(scaled.scaled_base() > 40000.0);
}

#[test]
fn test_scaled_rope_yarn() {
    // YaRN scaling
    let scaling = RopeScalingType::Yarn {
        original_max_len: 2048,
        target_max_len: 32768,
        attn_factor: 0.0, // Compute automatically
        beta_fast: 32.0,
        beta_slow: 1.0,
    };
    let scaled = ScaledRoPE::new(64, 10000.0, scaling).expect("test");

    // Context multiplier = 32768 / 2048 = 16
    assert!((scaled.context_length_multiplier() - 16.0).abs() < 1e-6);
    // YaRN should have mscale > 1.0 for large extensions
    assert!(scaled.mscale() > 1.0);
    // PMAT-874: YaRN does NOT apply the NTK base modification (that is a different
    // scaling type). YaRN uses the ORIGINAL base for the extrapolation (high-frequency)
    // dims; interpolation (low-frequency) dims use base-freq / scale. So scaled_base
    // must remain the original base, NOT base * scale^(dim/(dim-2)).
    assert!(
        (scaled.scaled_base() - 10000.0).abs() < 1e-3,
        "YaRN must use the original base, got {}",
        scaled.scaled_base()
    );
}

/// PMAT-874 falsifier: YaRN extrapolated (high-frequency) dims must use the ORIGINAL
/// base, not the NTK-modified base `base * scale^(dim/(dim-2))`.
///
/// Reference: YaRN (Peng et al. 2023, arXiv:2309.00071);
/// HuggingFace `modeling_rope_utils._compute_yarn_parameters` — in the full-extrapolation
/// regime, `inv_freq[i] == 1.0 / base^(2i/dim)` derived from the ORIGINAL base.
///
/// For dim=64, base=10000, scale=8192/2048=4.0, beta_fast=32, beta_slow=1:
///   - dim pair i=1 lies in the full-extrapolation regime (HF correction range low=8).
///   - HF / original-base YaRN inv_freq[1] = 10000^(-2/64) = 0.749_894_2 (GREEN).
///   - The buggy NTK-base value would be (10000 * 4^(64/62))^(-2/64) = 0.717_098_3 (RED).
#[test]
fn test_scaled_rope_yarn_extrapolation_uses_original_base() {
    let dim = 64usize;
    let base = 10000.0f32;
    let scaling = RopeScalingType::Yarn {
        original_max_len: 2048,
        target_max_len: 8192,
        attn_factor: 1.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
    };
    let scaled = ScaledRoPE::new(dim, base, scaling).expect("test");

    // Reference (HF / original-base YaRN) value for the high-frequency dim pair i=1.
    #[allow(clippy::cast_precision_loss)]
    let original_base_inv_freq_1 = base.powf(-2.0 * 1.0 / (dim as f32));
    // The buggy NTK-modified base value (what the bug produced) for i=1.
    #[allow(clippy::cast_precision_loss)]
    let ntk_base = base * 4.0f32.powf((dim as f32) / ((dim as f32) - 2.0));
    #[allow(clippy::cast_precision_loss)]
    let ntk_inv_freq_1 = ntk_base.powf(-2.0 * 1.0 / (dim as f32));

    let inv_freq = scaled.inv_freq();
    assert!(inv_freq.len() > 1, "need at least 2 frequency pairs");

    // GREEN: extrapolated dim 1 matches the ORIGINAL-base reference (HF YaRN).
    assert!(
        (inv_freq[1] - original_base_inv_freq_1).abs() < 1e-5,
        "PMAT-874: YaRN extrapolated dim 1 must use the ORIGINAL base \
         (expected {original_base_inv_freq_1}, got {})",
        inv_freq[1]
    );
    // RED guard: it must NOT equal the NTK-modified-base value.
    assert!(
        (inv_freq[1] - ntk_inv_freq_1).abs() > 1e-4,
        "PMAT-874: YaRN must NOT apply the NTK base modification \
         (got {} which matches the buggy NTK value {ntk_inv_freq_1})",
        inv_freq[1]
    );
}

#[test]
fn test_scaled_rope_yarn_custom_attn_factor() {
    // YaRN with custom attention factor
    let scaling = RopeScalingType::Yarn {
        original_max_len: 2048,
        target_max_len: 8192,
        attn_factor: 1.5, // Custom value
        beta_fast: 32.0,
        beta_slow: 1.0,
    };
    let scaled = ScaledRoPE::new(64, 10000.0, scaling).expect("test");

    // Should use custom attn_factor
    assert!((scaled.mscale() - 1.5).abs() < 1e-6);
}

#[test]
fn test_scaled_rope_forward_no_scaling() {
    let scaled = ScaledRoPE::new(4, 10000.0, RopeScalingType::None).expect("test");
    let input = Tensor::from_vec(vec![4], vec![1.0, 0.0, 0.0, 1.0]).expect("test");
    let output = scaled.forward(&input, 0).expect("test");

    // At position 0, rotation should be identity-like
    assert_eq!(output.shape(), &[4]);
}

#[test]
fn test_scaled_rope_forward_linear() {
    let scaling = RopeScalingType::Linear { scale: 2.0 };
    let scaled = ScaledRoPE::new(4, 10000.0, scaling).expect("test");
    let input = Tensor::from_vec(vec![4], vec![1.0, 0.0, 0.0, 1.0]).expect("test");

    // Position 10 with scale 2 should behave like position 5
    let output = scaled.forward(&input, 10).expect("test");
    assert_eq!(output.shape(), &[4]);
}

#[test]
fn test_scaled_rope_forward_ntk() {
    let scaling = RopeScalingType::Ntk { scale: 4.0 };
    let scaled = ScaledRoPE::new(4, 10000.0, scaling).expect("test");
    let input = Tensor::from_vec(vec![4], vec![1.0, 0.0, 0.0, 1.0]).expect("test");

    let output = scaled.forward(&input, 100).expect("test");
    assert_eq!(output.shape(), &[4]);
    // Output should preserve norm (rotation is norm-preserving)
    let norm: f32 = output.data().iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 2.0_f32.sqrt()).abs() < 0.1);
}

#[test]
fn test_scaled_rope_forward_yarn() {
    let scaling = RopeScalingType::Yarn {
        original_max_len: 2048,
        target_max_len: 8192,
        attn_factor: 1.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
    };
    let scaled = ScaledRoPE::new(4, 10000.0, scaling).expect("test");
    let input = Tensor::from_vec(vec![4], vec![1.0, 0.0, 0.0, 1.0]).expect("test");

    let output = scaled.forward(&input, 5000).expect("test");
    assert_eq!(output.shape(), &[4]);
}

#[test]
fn test_scaled_rope_zero_dim_error() {
    let result = ScaledRoPE::new(0, 10000.0, RopeScalingType::None);
    assert!(result.is_err());
}

#[test]
fn test_scaled_rope_odd_dim_error() {
    let result = ScaledRoPE::new(63, 10000.0, RopeScalingType::None);
    assert!(result.is_err());
}

#[test]
fn test_scaled_rope_dimension_mismatch() {
    let scaled = ScaledRoPE::new(4, 10000.0, RopeScalingType::None).expect("test");
    let input = Tensor::from_vec(vec![8], vec![0.0; 8]).expect("test");

    let result = scaled.forward(&input, 0);
    assert!(result.is_err());
}

#[test]
fn test_rope_scaling_type_default() {
    let scaling = RopeScalingType::default();
    assert_eq!(scaling, RopeScalingType::None);
}

#[test]
fn test_scaled_rope_with_default_base() {
    let scaled = ScaledRoPE::with_default_base(64, RopeScalingType::None).expect("test");
    assert!((scaled.original_base() - 10000.0).abs() < 1e-6);
}

#[test]
fn test_scaled_rope_inv_freq_length() {
    let scaled = ScaledRoPE::new(128, 10000.0, RopeScalingType::None).expect("test");
    assert_eq!(scaled.inv_freq().len(), 64); // dim / 2
}

// ALiBi (Attention with Linear Biases) tests

#[test]
fn test_alibi_creation() {
    let alibi = ALiBi::new(8).expect("test");
    assert_eq!(alibi.num_heads(), 8);
    assert_eq!(alibi.slopes().len(), 8);
}

#[test]
fn test_alibi_zero_heads_error() {
    let result = ALiBi::new(0);
    assert!(result.is_err());
}

#[test]
fn test_alibi_slopes_power_of_2() {
    // PMAT-858: m[h] = 2^(-8(h+1)/n) (Press et al. 2021 / llama.cpp ggml).
    // For 8 heads (power of 2): 2^(-8(h+1)/8) = 2^(-(h+1))
    let alibi = ALiBi::new(8).expect("test");
    let slopes = alibi.slopes();

    // Expected slopes: 2^-1, 2^-2, 2^-3, ..., 2^-8
    assert!((slopes[0] - 0.5).abs() < 1e-6); // 2^-1 = 0.5 (NOT the buggy 1.0)
    assert!((slopes[1] - 0.25).abs() < 1e-6); // 2^-2 = 0.25
    assert!((slopes[2] - 0.125).abs() < 1e-6); // 2^-3 = 0.125
    assert!((slopes[3] - 0.0625).abs() < 1e-6); // 2^-4 = 0.0625
}

#[test]
fn test_alibi_slopes_non_power_of_2() {
    // For 6 heads (not power of 2)
    let alibi = ALiBi::new(6).expect("test");
    let slopes = alibi.slopes();

    assert_eq!(slopes.len(), 6);

    // PMAT-858: first 4 slopes follow 2^(-8(h+1)/4) = 2^(-2(h+1))
    assert!((slopes[0] - 0.25).abs() < 1e-6); // 2^-2 (NOT the buggy 1.0)
    assert!((slopes[1] - 0.0625).abs() < 1e-6); // 2^-4
    assert!((slopes[2] - 0.015_625).abs() < 1e-6); // 2^-6
    assert!((slopes[3] - 0.003_906_25).abs() < 1e-6); // 2^-8

    // Extra 2 slopes follow 2^(-(2i+1)) with step=2
    // slopes[4] = 2^(-1) = 0.5
    // slopes[5] = 2^(-3) = 0.125
    assert!((slopes[4] - 0.5).abs() < 1e-6);
    assert!((slopes[5] - 0.125).abs() < 1e-6);
}

#[test]
fn test_alibi_bias_shape() {
    let alibi = ALiBi::new(4).expect("test");
    let bias = alibi.get_bias(10).expect("test");

    // Shape should be [seq_len, seq_len, num_heads]
    assert_eq!(bias.shape(), &[10, 10, 4]);
}

#[test]
fn test_alibi_bias_zero_seq_len_error() {
    let alibi = ALiBi::new(4).expect("test");
    let result = alibi.get_bias(0);
    assert!(result.is_err());
}

#[test]
fn test_alibi_bias_diagonal_zero() {
    // Diagonal elements (same position) should be zero
    let alibi = ALiBi::new(4).expect("test");
    let bias = alibi.get_bias(5).expect("test");

    for i in 0..5 {
        for h in 0..4 {
            let idx = i * 5 * 4 + i * 4 + h; // [i, i, h]
            let value = bias.data()[idx];
            assert!(
                value.abs() < 1e-6,
                "Diagonal bias[{i}, {i}, {h}] should be 0, got {value}"
            );
        }
    }
}

#[test]
fn test_alibi_bias_symmetry() {
    // |i - j| = |j - i|, so bias[i,j,h] should equal bias[j,i,h]
    let alibi = ALiBi::new(2).expect("test");
    let bias = alibi.get_bias(4).expect("test");

    for i in 0..4 {
        for j in 0..4 {
            for h in 0..2 {
                let idx_ij = i * 4 * 2 + j * 2 + h;
                let idx_ji = j * 4 * 2 + i * 2 + h;
                let bias_ij = bias.data()[idx_ij];
                let bias_ji = bias.data()[idx_ji];
                assert!(
                    (bias_ij - bias_ji).abs() < 1e-6,
                    "Bias should be symmetric: [{i},{j},{h}]={bias_ij} vs [{j},{i},{h}]={bias_ji}"
                );
            }
        }
    }
}

#[test]
fn test_alibi_bias_computation() {
    // Test exact bias values
    let alibi = ALiBi::new(2).expect("test");
    let slopes = alibi.slopes();
    let bias = alibi.get_bias(3).expect("test");

    // PMAT-858: For 2 heads, slopes = 2^(-4(h+1)) = [0.0625, 0.00390625]
    // bias[0, 2, 0] = -slopes[0] * |0 - 2| = -0.0625 * 2 = -0.125
    let idx = 2 * 2;
    let expected = -slopes[0] * 2.0;
    assert!(
        (bias.data()[idx] - expected).abs() < 1e-6,
        "Expected {expected}, got {}",
        bias.data()[idx]
    );

    // bias[1, 2, 1] = -slopes[1] * |1 - 2| = -slopes[1]
    let idx = 3 * 2 + 2 * 2 + 1;
    let expected = -slopes[1];
    assert!(
        (bias.data()[idx] - expected).abs() < 1e-6,
        "Expected {expected}, got {}",
        bias.data()[idx]
    );
}

#[test]
fn test_alibi_bias_negative() {
    // All bias values should be <= 0 (except diagonal which is 0)
    let alibi = ALiBi::new(4).expect("test");
    let bias = alibi.get_bias(10).expect("test");

    for &value in bias.data() {
        assert!(value <= 1e-6, "Bias should be non-positive, got {value}");
    }
}

#[test]
fn test_alibi_bias_distance_proportional() {
    // Bias should be proportional to distance: bias[0, d] = -slope * d.
    let alibi = ALiBi::new(1).expect("test");
    let slope = alibi.slopes()[0]; // PMAT-858: single head slope = 2^(-8) = 0.00390625
    let bias = alibi.get_bias(5).expect("test");

    let bias_01 = bias.data()[1];
    let bias_02 = bias.data()[2];
    let bias_03 = bias.data()[3];

    assert!((bias_01 - (-slope)).abs() < 1e-6);
    assert!((bias_02 - (-slope * 2.0)).abs() < 1e-6);
    assert!((bias_03 - (-slope * 3.0)).abs() < 1e-6);
}

#[test]
fn test_alibi_single_head() {
    let alibi = ALiBi::new(1).expect("test");
    assert_eq!(alibi.num_heads(), 1);
    assert_eq!(alibi.slopes().len(), 1);
    // PMAT-858: single-head slope is 2^(-8(0+1)/1) = 2^-8 = 0.00390625 (NOT 2^0 = 1.0).
    assert!((alibi.slopes()[0] - 0.003_906_25).abs() < 1e-6);
}

#[test]
fn test_alibi_large_num_heads() {
    // Test with large number of heads (non-power of 2)
    let alibi = ALiBi::new(12).expect("test");
    assert_eq!(alibi.num_heads(), 12);
    assert_eq!(alibi.slopes().len(), 12);

    // All slopes should be positive
    for slope in alibi.slopes() {
        assert!(*slope > 0.0, "Slope should be positive, got {slope}");
    }

    // PMAT-858: head 0 of the power-of-2 block has slope 2^(-8/8) = 0.5 (NOT 1.0).
    assert!((alibi.slopes()[0] - 0.5).abs() < 1e-6);
}

#[test]
fn test_alibi_bias_long_sequence() {
    // Test with longer sequence
    let alibi = ALiBi::new(8).expect("test");
    let bias = alibi.get_bias(128).expect("test");

    assert_eq!(bias.shape(), &[128, 128, 8]);

    // Check that far positions have larger negative bias
    let near_bias = bias.data()[8]; // distance 1
    let far_bias = bias.data()[100 * 8]; // distance 100

    assert!(near_bias > far_bias); // near should be less negative
}

// === rope-extrapolation-v1 ===

fn dynamic_ntk(original_max_len: usize, target_max_len: usize) -> RopeScalingType {
    RopeScalingType::DynamicNtk {
        original_max_len,
        target_max_len,
    }
}

fn yarn(original_max_len: usize, target_max_len: usize) -> RopeScalingType {
    RopeScalingType::Yarn {
        original_max_len,
        target_max_len,
        attn_factor: 1.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
    }
}

/// The rotation blocks `[[c, -s], [s, c]]` that `forward` applies, as rows `[c, -s, s, c]`.
fn rotation_blocks(rope: &ScaledRoPE, position: usize) -> Vec<[f64; 4]> {
    let column = |unit: [f32; 2]| {
        let input = Tensor::from_vec(vec![rope.dim()], unit.repeat(rope.dim() / 2)).expect("test");
        rope.forward(&input, position)
            .expect("test")
            .data()
            .to_vec()
    };
    let (first, second) = (column([1.0, 0.0]), column([0.0, 1.0]));
    first
        .chunks(2)
        .zip(second.chunks(2))
        .map(|(a, b)| [a[0], b[0], a[1], b[1]].map(f64::from))
        .collect()
}

/// FALSIFY-REXT-001: the frequencies of the code start at 1, are positive and fall, for a base above 1.
#[test]
fn falsify_rext_001_code_frequencies_fall_from_one() {
    for base in [1.5f32, 100.0, 10_000.0, 1_000_000.0] {
        for dim in [2, 4, 32, 128] {
            let rope = ScaledRoPE::new(dim, base, RopeScalingType::None).expect("test");
            let freq = rope.inv_freq();
            assert_eq!(freq[0], 1.0);
            assert!(freq.windows(2).all(|w| w[1] < w[0]), "{base} {dim}");
            assert!(freq.iter().all(|&f| f > 0.0));
        }
    }
    let flat = ScaledRoPE::new(4, 1.0, RopeScalingType::None).expect("test");
    assert_eq!(flat.inv_freq(), &[1.0, 1.0]);
}

/// FALSIFY-REXT-002 and 007: at the trained length the NTK base is the base, bit for bit, and a longer
/// target gives a larger one.
#[test]
fn falsify_rext_002_ntk_base_at_and_past_the_trained_length() {
    for dim in [4, 64, 128] {
        for length in [1usize, 2048, 32_768] {
            let base_for = |target| {
                ScaledRoPE::new(dim, 10_000.0, dynamic_ntk(length, target))
                    .expect("test")
                    .scaled_base()
            };
            assert_eq!(base_for(length), 10_000.0);
            let grown: Vec<f32> = [1, 2, 4, 5, 16].map(|k| base_for(k * length)).to_vec();
            assert!(grown.windows(2).all(|w| w[0] < w[1]), "{grown:?}");
        }
        let same = ScaledRoPE::new(dim, 10_000.0, RopeScalingType::Ntk { scale: 1.0 });
        assert_eq!(same.expect("test").scaled_base(), 10_000.0);
    }
}

/// FALSIFY-REXT-009: the NTK exponent `d / (d - 2)` has no value for `d = 2`. The code before December
/// 2026 took that dimension and gave an infinite base.
#[test]
fn falsify_rext_009_ntk_refuses_dimension_two() {
    for scaling in [
        RopeScalingType::Ntk { scale: 2.0 },
        RopeScalingType::Ntk { scale: 1.0 },
        dynamic_ntk(2048, 8192),
    ] {
        let refused = ScaledRoPE::new(2, 10_000.0, scaling.clone());
        assert!(
            matches!(refused, Err(crate::error::RealizarError::InvalidShape { .. })),
            "{refused:?}"
        );
        let taken = ScaledRoPE::new(4, 10_000.0, scaling).expect("dim 4");
        assert!(taken.scaled_base().is_finite());
    }
    for scaling in [
        RopeScalingType::None,
        RopeScalingType::Linear { scale: 2.0 },
        yarn(2048, 8192),
    ] {
        assert!(ScaledRoPE::new(2, 10_000.0, scaling).is_ok());
    }
}

/// FALSIFY-REXT-005 and 006: every block is a rotation within 2^-22, and position 0 changes nothing.
#[test]
fn falsify_rext_005_blocks_are_rotations() {
    for scaling in [
        RopeScalingType::None,
        RopeScalingType::Linear { scale: 3.0 },
        RopeScalingType::Ntk { scale: 4.0 },
        dynamic_ntk(2048, 10_000),
        yarn(2048, 32_768),
    ] {
        let rope = ScaledRoPE::new(64, 10_000.0, scaling).expect("test");
        for position in (0..200).chain([1000, 4097, 65_535, 1_000_003]) {
            for [a, b, c, d] in rotation_blocks(&rope, position) {
                for (got, want) in [
                    (a * a + c * c, 1.0),
                    (b * b + d * d, 1.0),
                    (a * b + c * d, 0.0),
                    (a * d - b * c, 1.0),
                ] {
                    assert!((got - want).abs() <= 2f64.powi(-22), "{got} at {position}");
                }
                if position == 0 {
                    assert_eq!([a, b, c, d], [1.0, 0.0, 0.0, 1.0]);
                }
            }
        }
    }
}

/// FALSIFY-REXT-003, 004 and 008: linear scaling divides every frequency by the scale. YaRN keeps the
/// high ones, divides the low ones, and in between goes from one to the other without a turn.
#[test]
fn falsify_rext_004_effective_frequencies() {
    let angles = |rope: &ScaledRoPE| -> Vec<f64> {
        let blocks = rotation_blocks(rope, 1);
        blocks.iter().map(|b| b[2].atan2(b[0])).collect()
    };
    let linear = ScaledRoPE::new(64, 10_000.0, RopeScalingType::Linear { scale: 4.0 });
    let linear = linear.expect("test");
    for (angle, &freq) in angles(&linear).iter().zip(linear.inv_freq()) {
        assert!((angle * 4.0 / f64::from(freq) - 1.0).abs() < 1e-6);
    }

    let rope = ScaledRoPE::new(64, 10_000.0, yarn(2048, 8192)).expect("test");
    let share: Vec<f64> = angles(&rope)
        .iter()
        .zip(rope.inv_freq())
        .map(|(angle, &freq)| angle / f64::from(freq))
        .collect();
    assert!((share[0] - 1.0).abs() < 1e-6 && (share[31] - 0.25).abs() < 1e-6);
    assert!(share.iter().all(|s| (0.25 - 1e-6..=1.0 + 1e-6).contains(s)));
    assert!(share.windows(2).all(|w| w[1] <= w[0] + 1e-6), "{share:?}");
    assert!(share.iter().any(|s| (0.3..0.95).contains(s)), "{share:?}");
}

/// FALSIFY-REXT-012: `new` refuses a scale that is not finite and positive, a length of 0, and YaRN
/// factors that leave the ramp no width. What it takes gives finite output.
#[test]
fn falsify_rext_012_new_refuses_scalings_without_a_value() {
    let refused = |scaling: RopeScalingType| {
        let text = format!("{scaling:?}");
        let result = ScaledRoPE::new(8, 10_000.0, scaling);
        assert!(matches!(result, Err(RealizarError::InvalidShape { .. })), "{text}: {result:?}");
    };
    for scale in [0.0, -0.0, -2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        refused(RopeScalingType::Linear { scale });
        refused(RopeScalingType::Ntk { scale });
    }
    for (original, target) in [(0, 4096), (2048, 0), (0, 0)] {
        refused(dynamic_ntk(original, target));
        refused(yarn(original, target));
    }
    let with_betas = |beta_fast, beta_slow| RopeScalingType::Yarn {
        original_max_len: 2048,
        target_max_len: 8192,
        attn_factor: 0.0,
        beta_fast,
        beta_slow,
    };
    for (fast, slow) in [(1.0, 1.0), (32.0, 32.0), (0.0, 0.0), (f32::NAN, 1.0), (32.0, f32::NAN)] {
        refused(with_betas(fast, slow));
    }
    // What is taken gives finite numbers, also at a wavelength that lies exactly on a bound.
    let input = Tensor::from_vec(vec![8], vec![1.0; 8]).expect("test");
    for scaling in [
        RopeScalingType::Linear { scale: 0.5 },
        RopeScalingType::Ntk { scale: 0.5 },
        dynamic_ntk(1, 1),
        yarn(2, 2),
        yarn(8192, 2048),
        with_betas(1.0, 32.0),
    ] {
        let text = format!("{scaling:?}");
        let rope = ScaledRoPE::new(8, 10_000.0, scaling).expect(&text);
        assert!(rope.mscale() > 0.0 && rope.scaled_base() > 0.0, "{text}");
        for position in [0, 1, 5000] {
            let output = rope.forward(&input, position).expect("test");
            assert!(output.data().iter().all(|x| x.is_finite()), "{text}");
        }
    }
}

/// FALSIFY-REXT-013: the default YaRN attention factor is `sqrt(ln(target) / ln(original))`. `new` refuses
/// the lengths of 1, for which it has no value or is 0, but takes them with a given factor.
#[test]
fn falsify_rext_013_default_attention_factor() {
    let scaling = |original_max_len, target_max_len, attn_factor| RopeScalingType::Yarn {
        original_max_len,
        target_max_len,
        attn_factor,
        beta_fast: 32.0,
        beta_slow: 1.0,
    };
    for (original, target) in [(1, 1), (1, 4), (4, 1)] {
        let result = ScaledRoPE::new(8, 10_000.0, scaling(original, target, 0.0));
        assert!(matches!(result, Err(RealizarError::InvalidShape { .. })), "{result:?}");
        assert!(ScaledRoPE::new(8, 10_000.0, scaling(original, target, 1.0)).is_ok());
    }
    for original in [2usize, 3, 2048, 131_072] {
        for target in [2usize, 5, 2048, 1 << 20] {
            let rope = ScaledRoPE::new(8, 10_000.0, scaling(original, target, 0.0)).expect("test");
            let want = ((target as f64).ln() / (original as f64).ln()).sqrt();
            let got = f64::from(rope.mscale());
            assert!((got / want - 1.0).abs() < 1e-5, "{original} to {target}: {got}, {want}");
        }
    }
}

/// FALSIFY-YROB-001: YaRN keeps the base and the frequencies of plain RoPE, bit for bit. The NTK base gives
/// other frequencies past the first pair, except at scale 1, where all three agree.
#[test]
fn falsify_yrob_001_yarn_keeps_the_original_base() {
    for dim in [4, 6, 64, 128] {
        for scale in [1usize, 2, 4, 16] {
            let make = |scaling| ScaledRoPE::new(dim, 10_000.0, scaling).expect("test");
            let plain = make(RopeScalingType::None);
            let yarn = make(yarn(2048, 2048 * scale));
            let ntk = make(dynamic_ntk(2048, 2048 * scale));
            assert_eq!(yarn.scaled_base(), 10_000.0);
            assert_eq!(yarn.inv_freq(), plain.inv_freq());
            assert_eq!(ntk.scaled_base() == 10_000.0, scale == 1);
            for i in 1..dim / 2 {
                assert_eq!(yarn.inv_freq()[i] == ntk.inv_freq()[i], scale == 1);
            }
        }
    }
}

// KVCache tests
