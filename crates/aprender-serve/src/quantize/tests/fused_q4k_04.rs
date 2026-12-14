
// =============================================================================
// Q4_K × Q8_K SIMD Variant Tests
// =============================================================================

#[test]
fn test_fused_q4k_q8k_dot_simd_zero_inputs() {
    let q4k_data = vec![0u8; 144];
    let q8k_scales = gen_q8k_scales();
    let q8k_quants = gen_q8k_quants();

    let result =
        fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants).expect("Should succeed");
    assert!(
        result.abs() < 1e-10,
        "Q4K×Q8K SIMD: Zero inputs should give zero result: {}",
        result
    );
}

#[test]
fn test_fused_q4k_q8k_dot_simd_matches_scalar() {
    let mut q4k_data = vec![0u8; 144];
    q4k_data[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
    for i in 16..144 {
        q4k_data[i] = 0xCC;
    }

    let q8k_scales: Vec<f32> = (0..8).map(|i| (i as f32) * 0.1 + 0.5).collect();
    let q8k_quants: Vec<i8> = (0..QK_K).map(|i| ((i % 100) as i8) - 50).collect();

    let scalar =
        fused_q4k_q8k_dot(&q4k_data, &q8k_scales, &q8k_quants).expect("Scalar should succeed");
    let simd =
        fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants).expect("SIMD should succeed");

    let tolerance = scalar.abs() * 1e-3 + 1e-4;
    assert!(
        (scalar - simd).abs() <= tolerance,
        "Q4K×Q8K SIMD should match scalar: scalar={}, simd={}, diff={}",
        scalar,
        simd,
        (scalar - simd).abs()
    );
}

#[test]
fn test_fused_q4k_q8k_dot_simd_invalid_length() {
    let q4k_data = vec![0u8; 100]; // Invalid
    let q8k_scales = gen_q8k_scales();
    let q8k_quants = gen_q8k_quants();

    let result = fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_err(), "Q4K×Q8K SIMD: Invalid length should error");
}

#[test]
fn test_fused_q4k_q8k_dot_simd_deterministic() {
    let q4k_data: Vec<u8> = (0..144).map(|i| (i * 31) as u8).collect();
    let q8k_scales: Vec<f32> = (0..8).map(|i| (i as f32) * 0.2 + 0.3).collect();
    let q8k_quants: Vec<i8> = (0..QK_K).map(|i| ((i % 80) as i8) - 40).collect();

    let result1 =
        fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants).expect("Should succeed");
    let result2 =
        fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants).expect("Should succeed");

    assert_eq!(
        result1, result2,
        "Q4K×Q8K SIMD should be deterministic: {} vs {}",
        result1, result2
    );
}

// =============================================================================
// Proptest for SIMD Variants
// =============================================================================

/// Forward-error bound for `sum(w_i * a_i)` evaluated in f32 (Higham, Thm 4.2).
///
/// Recursive summation of n terms has error <= gamma_n * S with
/// gamma_n = n*u/(1-n*u), u = EPSILON/2, and S = sum|w_i * a_i|. Each kernel
/// also rounds every dequantized weight (`d*sc*q - dmin*m`), counted as two
/// extra stages, so n = len + 2. Scalar and SIMD each lie within gamma_n of the
/// exact sum, so their difference is within 2*gamma_n ~= (len + 2) * EPSILON * S.
/// Assumes no cancellation inside one weight (|d*sc*q| and |dmin*m| of the order
/// of |w|); the CI input satisfies this since dmin*m is ~1e-5 there.
///
/// The bound scales with S, not with the result. CI failure: S = 1.95e6 while
/// the result is -0.67, so one f32 ulp at 2^20 (0.125) of partial-sum rounding
/// is well within the bound even though a 5e-3 * |result| tolerance is not.
fn q4k_dot_error_bound(dequantized: &[f32], activations: &[f32]) -> f32 {
    let abs_sum: f64 = dequantized
        .iter()
        .zip(activations)
        .map(|(w, a)| (f64::from(*w) * f64::from(*a)).abs())
        .sum();
    ((dequantized.len() + 2) as f64 * f64::from(f32::EPSILON) * abs_sum) as f32
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(25))]

    #[test]
    fn prop_fused_q4k_dot_simd_matches_scalar(
        q4k_data in gen_q4k_superblock(),
        activations in gen_activations(QK_K)
    ) {
        // Skip if dequantization fails
        let dequantized = match dequantize_q4_k(&q4k_data) {
            Ok(d) => d,
            Err(_) => return Ok(()),
        };

        // Skip if NaN/Inf
        if dequantized.iter().any(|v| !v.is_finite()) {
            return Ok(());
        }

        let scalar = match fused_q4k_dot(&q4k_data, &activations) {
            Ok(r) if r.is_finite() => r,
            _ => return Ok(()),
        };

        let simd = match fused_q4k_dot_simd(&q4k_data, &activations) {
            Ok(r) if r.is_finite() => r,
            _ => return Ok(()),
        };

        let tolerance = q4k_dot_error_bound(&dequantized, &activations);
        prop_assert!(
            (scalar - simd).abs() <= tolerance,
            "SIMD should match scalar: scalar={}, simd={}, diff={}, tolerance={}",
            scalar, simd, (scalar - simd).abs(), tolerance
        );
    }
}

// =============================================================================
// Phase 49: Multi-Block Tests for SIMD Loop Coverage
// =============================================================================

/// Generate multiple Q4_K super-blocks for multi-block testing
fn gen_multi_q4k_blocks(num_blocks: usize) -> Vec<u8> {
    (0..num_blocks)
        .flat_map(|b| (0..144).map(move |i| ((i + b * 31) % 256) as u8))
        .collect()
}

/// Generate multi-block Q8_K data
fn gen_multi_q8k_data(num_blocks: usize) -> (Vec<f32>, Vec<i8>) {
    let scales: Vec<f32> = (0..num_blocks).map(|b| 0.3 + (b as f32) * 0.1).collect();
    let quants: Vec<i8> = (0..num_blocks * QK_K)
        .map(|i| ((i % 127) as i8) - 64)
        .collect();
    (scales, quants)
}

// -----------------------------------------------------------------------------
// fused_q4k_dot Multi-Block Tests
// -----------------------------------------------------------------------------

#[test]
fn test_fused_q4k_dot_two_blocks() {
    let q4k_data = gen_multi_q4k_blocks(2);
    let activations = vec![0.1f32; 2 * QK_K];

    let result = fused_q4k_dot(&q4k_data, &activations);
    assert!(result.is_ok(), "2-block Q4K dot should succeed");
}

#[test]
fn test_fused_q4k_dot_four_blocks() {
    let q4k_data = gen_multi_q4k_blocks(4);
    let activations: Vec<f32> = (0..4 * QK_K).map(|i| (i as f32 * 0.01) - 1.28).collect();

    let result = fused_q4k_dot(&q4k_data, &activations);
    assert!(result.is_ok(), "4-block Q4K dot should succeed");
}

#[test]
fn test_fused_q4k_dot_eight_blocks() {
    let q4k_data = gen_multi_q4k_blocks(8);
    let activations: Vec<f32> = (0..8 * QK_K)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();

    let result = fused_q4k_dot(&q4k_data, &activations);
    assert!(result.is_ok(), "8-block Q4K dot should succeed");
}

#[test]
fn test_fused_q4k_dot_simd_two_blocks() {
    let q4k_data = gen_multi_q4k_blocks(2);
    let activations = vec![0.5f32; 2 * QK_K];

    let result = fused_q4k_dot_simd(&q4k_data, &activations);
    assert!(result.is_ok(), "2-block SIMD Q4K dot should succeed");
}

#[test]
fn test_fused_q4k_dot_simd_four_blocks() {
    let q4k_data = gen_multi_q4k_blocks(4);
    let activations: Vec<f32> = (0..4 * QK_K).map(|i| (i as f32).sin() * 0.5).collect();

    let result = fused_q4k_dot_simd(&q4k_data, &activations);
    assert!(result.is_ok(), "4-block SIMD Q4K dot should succeed");
}

#[test]
fn test_fused_q4k_dot_simd_eight_blocks() {
    let q4k_data = gen_multi_q4k_blocks(8);
    let activations = vec![0.25f32; 8 * QK_K];

    let result = fused_q4k_dot_simd(&q4k_data, &activations);
    assert!(result.is_ok(), "8-block SIMD Q4K dot should succeed");
}

#[test]
fn test_fused_q4k_dot_simd_sixteen_blocks() {
    let q4k_data = gen_multi_q4k_blocks(16);
    let activations: Vec<f32> = (0..16 * QK_K)
        .map(|i| ((i % 64) as f32 - 32.0) * 0.1)
        .collect();

    let result = fused_q4k_dot_simd(&q4k_data, &activations);
    assert!(result.is_ok(), "16-block SIMD Q4K dot should succeed");
}

#[test]
fn test_fused_q4k_dot_multi_block_simd_vs_scalar() {
    for num_blocks in [2, 4, 8] {
        let q4k_data = gen_multi_q4k_blocks(num_blocks);
        let activations: Vec<f32> = (0..num_blocks * QK_K)
            .map(|i| (i as f32 * 0.001) - 0.128)
            .collect();

        let scalar = fused_q4k_dot(&q4k_data, &activations).expect("scalar");
        let simd = fused_q4k_dot_simd(&q4k_data, &activations).expect("simd");

        if scalar.is_finite() && simd.is_finite() {
            let tolerance = scalar.abs() * 0.01 + simd.abs() * 0.01 + 0.01;
            assert!(
                (scalar - simd).abs() <= tolerance,
                "{}-block: scalar={}, simd={}, diff={}",
                num_blocks,
                scalar,
                simd,
                (scalar - simd).abs()
            );
        }
    }
}

// -----------------------------------------------------------------------------
// fused_q4k_q8k_dot Multi-Block Tests
// -----------------------------------------------------------------------------

#[test]
fn test_fused_q4k_q8k_dot_two_blocks() {
    let q4k_data = gen_multi_q4k_blocks(2);
    let (q8k_scales, q8k_quants) = gen_multi_q8k_data(2);

    let result = fused_q4k_q8k_dot(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_ok(), "2-block Q4K×Q8K dot should succeed");
}

#[test]
fn test_fused_q4k_q8k_dot_four_blocks() {
    let q4k_data = gen_multi_q4k_blocks(4);
    let (q8k_scales, q8k_quants) = gen_multi_q8k_data(4);

    let result = fused_q4k_q8k_dot(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_ok(), "4-block Q4K×Q8K dot should succeed");
}

#[test]
fn test_fused_q4k_q8k_dot_eight_blocks() {
    let q4k_data = gen_multi_q4k_blocks(8);
    let (q8k_scales, q8k_quants) = gen_multi_q8k_data(8);

    let result = fused_q4k_q8k_dot(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_ok(), "8-block Q4K×Q8K dot should succeed");
}

#[test]
fn test_fused_q4k_q8k_dot_simd_two_blocks() {
    let q4k_data = gen_multi_q4k_blocks(2);
    let (q8k_scales, q8k_quants) = gen_multi_q8k_data(2);

    let result = fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_ok(), "2-block SIMD Q4K×Q8K dot should succeed");
}

#[test]
fn test_fused_q4k_q8k_dot_simd_four_blocks() {
    let q4k_data = gen_multi_q4k_blocks(4);
    let (q8k_scales, q8k_quants) = gen_multi_q8k_data(4);

    let result = fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_ok(), "4-block SIMD Q4K×Q8K dot should succeed");
}

#[test]
fn test_fused_q4k_q8k_dot_simd_eight_blocks() {
    let q4k_data = gen_multi_q4k_blocks(8);
    let (q8k_scales, q8k_quants) = gen_multi_q8k_data(8);

    let result = fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_ok(), "8-block SIMD Q4K×Q8K dot should succeed");
}

#[test]
fn test_fused_q4k_q8k_dot_simd_sixteen_blocks() {
    let q4k_data = gen_multi_q4k_blocks(16);
    let (q8k_scales, q8k_quants) = gen_multi_q8k_data(16);

    let result = fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_ok(), "16-block SIMD Q4K×Q8K dot should succeed");
}

#[test]
fn test_fused_q4k_q8k_dot_multi_block_simd_vs_scalar() {
    for num_blocks in [2, 4, 8] {
        let q4k_data = gen_multi_q4k_blocks(num_blocks);
        let (q8k_scales, q8k_quants) = gen_multi_q8k_data(num_blocks);

        let scalar = fused_q4k_q8k_dot(&q4k_data, &q8k_scales, &q8k_quants).expect("scalar");
        let simd = fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants).expect("simd");

        if scalar.is_finite() && simd.is_finite() {
            let tolerance = scalar.abs() * 0.01 + simd.abs() * 0.01 + 1.0;
            assert!(
                (scalar - simd).abs() <= tolerance,
                "{}-block Q4K×Q8K: scalar={}, simd={}, diff={}",
                num_blocks,
                scalar,
                simd,
                (scalar - simd).abs()
            );
        }
    }
}

// -----------------------------------------------------------------------------
// Edge Case Activation Patterns
// -----------------------------------------------------------------------------

#[test]
fn test_fused_q4k_dot_all_negative_activations() {
    let q4k_data = gen_multi_q4k_blocks(1);
    let activations = vec![-0.5f32; QK_K];

    let result = fused_q4k_dot(&q4k_data, &activations);
    assert!(result.is_ok());
}

#[test]
fn test_fused_q4k_dot_alternating_activations() {
    let q4k_data = gen_multi_q4k_blocks(2);
    let activations: Vec<f32> = (0..2 * QK_K)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();

    let scalar = fused_q4k_dot(&q4k_data, &activations).expect("scalar");
    let simd = fused_q4k_dot_simd(&q4k_data, &activations).expect("simd");

    assert!(scalar.is_finite());
    assert!(simd.is_finite());
}

#[test]
fn test_fused_q4k_dot_sparse_activations() {
    let q4k_data = gen_multi_q4k_blocks(2);
    // Only every 8th activation is non-zero
    let activations: Vec<f32> = (0..2 * QK_K)
        .map(|i| if i % 8 == 0 { 1.0 } else { 0.0 })
        .collect();

    let result = fused_q4k_dot_simd(&q4k_data, &activations);
    assert!(result.is_ok());
}

#[test]
fn test_fused_q4k_dot_large_values() {
    let q4k_data = gen_multi_q4k_blocks(1);
    let activations = vec![100.0f32; QK_K];

    let result = fused_q4k_dot_simd(&q4k_data, &activations);
    assert!(result.is_ok());
}

#[test]
fn test_fused_q4k_dot_small_values() {
    let q4k_data = gen_multi_q4k_blocks(1);
    let activations = vec![1e-6f32; QK_K];

    let result = fused_q4k_dot_simd(&q4k_data, &activations);
    assert!(result.is_ok());
}

// -----------------------------------------------------------------------------
// Q8K Edge Cases
// -----------------------------------------------------------------------------

#[test]
fn test_fused_q4k_q8k_dot_all_negative_quants() {
    let q4k_data = gen_multi_q4k_blocks(1);
    let q8k_scales = vec![1.0f32];
    let q8k_quants = vec![-64i8; QK_K];

    let result = fused_q4k_q8k_dot(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_ok());
}

#[test]
fn test_fused_q4k_q8k_dot_max_quant_values() {
    let q4k_data = gen_multi_q4k_blocks(1);
    let q8k_scales = vec![1.0f32];
    let q8k_quants = vec![127i8; QK_K];

    let result = fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_ok());
}

#[test]
fn test_fused_q4k_q8k_dot_min_quant_values() {
    let q4k_data = gen_multi_q4k_blocks(1);
    let q8k_scales = vec![1.0f32];
    let q8k_quants = vec![-128i8; QK_K];

    let result = fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_ok());
}

#[test]
fn test_fused_q4k_q8k_dot_alternating_quants() {
    let q4k_data = gen_multi_q4k_blocks(2);
    let q8k_scales = vec![0.5f32, 1.5f32];
    let q8k_quants: Vec<i8> = (0..2 * QK_K)
        .map(|i| if i % 2 == 0 { 100 } else { -100 })
        .collect();

    let scalar = fused_q4k_q8k_dot(&q4k_data, &q8k_scales, &q8k_quants).expect("scalar");
    let simd = fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants).expect("simd");

    assert!(scalar.is_finite());
    assert!(simd.is_finite());
}

#[test]
fn test_fused_q4k_q8k_dot_zero_scales() {
    let q4k_data = gen_multi_q4k_blocks(2);
    let q8k_scales = vec![0.0f32, 0.0f32];
    let q8k_quants: Vec<i8> = (0..2 * QK_K).map(|i| (i % 127) as i8).collect();

    let result = fused_q4k_q8k_dot_simd(&q4k_data, &q8k_scales, &q8k_quants);
    assert!(result.is_ok());
    // With zero scales, result should be zero or very small
}

// -----------------------------------------------------------------------------
// Forward-error bound checks (PMAT-8834)
// -----------------------------------------------------------------------------

/// The 144-byte Q4_K super-block from CI run 151708211526 (prop_fused_q4k_dot_simd_matches_scalar).
const FAILING_BLOCK: [u8; 144] = [
    33, 68, 79, 0, 248, 221, 238, 187, 0, 0, 0, 13, 70, 72, 215, 226, 221, 176, 11, 187, 170, 251,
    114, 182, 93, 92, 224, 251, 101, 100, 70, 218, 194, 54, 117, 227, 130, 218, 212, 136, 2, 93,
    165, 185, 182, 89, 27, 57, 223, 116, 244, 191, 6, 105, 3, 6, 152, 106, 134, 18, 218, 147, 105,
    49, 58, 180, 25, 105, 10, 92, 199, 149, 121, 162, 72, 6, 119, 113, 154, 64, 180, 95, 69, 184,
    61, 220, 241, 99, 138, 109, 22, 190, 30, 254, 6, 245, 48, 223, 158, 0, 192, 62, 181, 77, 255,
    213, 16, 130, 212, 152, 84, 68, 254, 85, 228, 40, 136, 232, 9, 225, 6, 101, 85, 148, 75, 241,
    234, 225, 219, 126, 184, 120, 117, 45, 149, 172, 85, 236, 11, 86, 42, 171, 28, 154,
];

#[test]
fn test_fused_q4k_dot_simd_failing_block_within_bound() {
    let activations: Vec<f32> = (0..QK_K).map(|i| ((i * 37 % 21) as f32) - 10.0).collect();
    let dequantized = dequantize_q4_k(&FAILING_BLOCK).expect("Dequant should succeed");
    let scalar = fused_q4k_dot(&FAILING_BLOCK, &activations).expect("Scalar should succeed");
    let simd = fused_q4k_dot_simd(&FAILING_BLOCK, &activations).expect("SIMD should succeed");
    let bound = q4k_dot_error_bound(&dequantized, &activations);
    assert!(
        (scalar - simd).abs() <= bound,
        "SIMD should match scalar within bound: scalar={}, simd={}, diff={}, bound={}",
        scalar,
        simd,
        (scalar - simd).abs(),
        bound
    );
}

#[test]
fn test_q4k_dot_error_bound_rejects_dropped_block() {
    // d = 1.0, dmin = 0, every sub-block scale = 1, every nibble = 15, activations = 1.0:
    // each super-block contributes exactly 256 * 15 = 3840, so the bound (~0.24 here)
    // is tiny and a kernel that drops one block must be caught.
    let mut block = vec![0u8; 144];
    block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    block[4..8].fill(1);
    block[12..16].fill(1);
    block[16..144].fill(0xFF);
    let data: Vec<u8> = block.iter().chain(block.iter()).copied().collect();
    let activations = vec![1.0f32; 2 * QK_K];

    let full = fused_q4k_dot(&data, &activations).expect("Two blocks should succeed");
    let simd = fused_q4k_dot_simd(&data, &activations).expect("SIMD should succeed");
    let dropped = fused_q4k_dot(&data[..144], &activations[..QK_K]).expect("One block");
    let dequantized = dequantize_q4_k(&data).expect("Dequant should succeed");
    let bound = q4k_dot_error_bound(&dequantized, &activations);

    assert!(
        (full - simd).abs() <= bound,
        "Correct kernel must be within bound: full={}, simd={}, bound={}",
        full,
        simd,
        bound
    );
    assert!(
        (full - dropped).abs() > bound,
        "Dropping one block must exceed bound: diff={}, bound={}",
        (full - dropped).abs(),
        bound
    );
}
