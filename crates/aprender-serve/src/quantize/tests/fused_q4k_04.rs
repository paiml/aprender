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
    let bound = ((dequantized.len() + 2) as f64 * f64::from(f32::EPSILON) * abs_sum) as f32;
    // A non-finite bound (inf from an overflowing sum, NaN from 0 * inf) makes every
    // `<= bound` comparison pass, so it must never reach a call site.
    assert!(
        bound.is_finite(),
        "Q4K error bound must be finite, got {bound}"
    );
    bound
}

/// Exact f64 sum of `dequantized[i] * activations[i]`, the reference for the kernels.
fn q4k_f64_reference(dequantized: &[f32], activations: &[f32]) -> f64 {
    dequantized
        .iter()
        .zip(activations)
        .map(|(w, a)| f64::from(*w) * f64::from(*a))
        .sum()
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
        let reference = q4k_f64_reference(&dequantized, &activations);
        prop_assert!(
            (f64::from(scalar) - reference).abs() <= f64::from(tolerance),
            "Scalar should be within bound of f64 reference: scalar={}, reference={}, tolerance={}",
            scalar, reference, tolerance
        );
        prop_assert!(
            (f64::from(simd) - reference).abs() <= f64::from(tolerance),
            "SIMD should be within bound of f64 reference: simd={}, reference={}, tolerance={}",
            simd, reference, tolerance
        );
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

/// The 144-byte Q4_K super-block from CI job 151708211526 (run 49305228100, `pr-fast`,
/// prop_fused_q4k_dot_simd_matches_scalar). Bytes and activations below are the proptest
/// minimal failing input, copied verbatim from that job's log; all three retries printed it identically.
const FAILING_BLOCK: [u8; 144] = [
    33, 68, 79, 0, 248, 221, 238, 187, 0, 0, 0, 13, 70, 72, 215, 226, 221, 176, 11, 187, 170, 251,
    114, 182, 93, 92, 224, 251, 101, 100, 70, 218, 194, 54, 117, 227, 130, 218, 212, 136, 2, 93,
    165, 185, 182, 89, 27, 57, 223, 116, 244, 191, 6, 105, 3, 6, 152, 106, 134, 18, 218, 147, 105,
    49, 58, 180, 25, 105, 10, 92, 199, 149, 121, 162, 72, 6, 119, 113, 154, 64, 180, 95, 69, 184,
    61, 220, 241, 99, 138, 109, 22, 190, 30, 254, 6, 245, 48, 223, 158, 0, 192, 62, 181, 77, 255,
    213, 16, 130, 212, 152, 84, 68, 254, 85, 228, 40, 136, 232, 9, 225, 6, 101, 85, 148, 75, 241,
    234, 225, 219, 126, 184, 120, 117, 45, 149, 172, 85, 236, 11, 86, 42, 171, 28, 154,
];

/// The 256 activations of the same CI failing input (proptest minimal failing input, from the log).
const FAILING_ACTIVATIONS: [f32; QK_K] = [
    1.1671364,
    -8.779626,
    2.1401596,
    7.8925385,
    9.146225,
    5.393218,
    -8.331932,
    -2.6257315,
    2.894327,
    3.1911817,
    -1.5245868,
    -3.7734401,
    -6.9344497,
    1.9865719,
    8.724934,
    3.8449118,
    8.123721,
    0.19375874,
    -3.467532,
    9.403508,
    2.927759,
    -0.5374901,
    -9.220756,
    -6.712897,
    3.8965948,
    -6.4786415,
    2.9150574,
    -5.4105377,
    -0.5630515,
    -9.404774,
    -9.833562,
    0.5386911,
    -4.496436,
    4.5528336,
    2.4798648,
    7.2492485,
    7.5974245,
    9.964468,
    -5.3845115,
    8.378141,
    -8.075597,
    9.834598,
    6.972775,
    -0.0692857,
    0.45284522,
    -0.31062406,
    5.88575,
    -5.4462576,
    -0.18360674,
    -4.297372,
    -7.9607277,
    9.3715105,
    -8.187889,
    4.687863,
    8.245577,
    4.559221,
    -1.1865911,
    -7.8098335,
    5.7939105,
    9.347703,
    -3.118937,
    7.1929007,
    8.515527,
    5.185756,
    -5.7282057,
    6.102898,
    3.4720247,
    1.6668203,
    -0.2219,
    6.5549088,
    -8.308603,
    2.2610846,
    0.6456383,
    9.293619,
    7.18634,
    5.7923455,
    7.43553,
    0.22950968,
    9.395366,
    -9.106965,
    1.2997483,
    8.809995,
    -3.2441695,
    -2.7764878,
    -9.736408,
    3.468657,
    9.786042,
    -7.9946456,
    -5.1575303,
    -5.104356,
    -8.529671,
    4.374447,
    8.890577,
    5.4759264,
    3.9966774,
    -9.472562,
    1.5084635,
    9.232663,
    0.052087642,
    1.942073,
    6.951006,
    1.8623601,
    5.119133,
    -2.8328137,
    1.4127,
    0.4716361,
    9.120778,
    -6.1463723,
    -8.2414055,
    3.627176,
    -9.306548,
    7.190664,
    2.9556065,
    -4.2508397,
    7.930034,
    9.481729,
    7.7231445,
    0.06525244,
    -7.465663,
    -1.6904331,
    -6.8037176,
    2.430522,
    6.2403526,
    2.3342607,
    0.92473525,
    -2.80566,
    1.6118522,
    9.293211,
    -4.991077,
    4.360373,
    -3.9078653,
    -7.4421926,
    -3.955243,
    7.7812414,
    -2.8734078,
    -5.927304,
    3.2559516,
    -3.30206,
    9.637506,
    3.742715,
    -7.9744287,
    -8.409088,
    -6.9721794,
    -3.6552956,
    -4.4789395,
    -9.25554,
    0.61777693,
    5.549824,
    5.1152687,
    -4.1270785,
    6.564399,
    -3.562533,
    2.306663,
    9.363867,
    3.8053656,
    -7.005676,
    -8.914756,
    2.65725,
    7.885546,
    -9.079082,
    -4.875344,
    -6.763983,
    -8.272974,
    3.1738136,
    9.625235,
    -4.8606615,
    8.70265,
    6.696399,
    7.591961,
    -6.2018657,
    6.9453354,
    0.54761064,
    -0.3083863,
    -8.842266,
    6.192684,
    -5.5357404,
    8.82335,
    -4.925202,
    1.9554397,
    -5.6952376,
    -4.9064174,
    -5.468662,
    0.75393313,
    8.566442,
    -8.493147,
    -1.6141646,
    5.8471107,
    3.5227394,
    -4.003183,
    -3.7475204,
    -0.31432137,
    -3.7995176,
    0.890807,
    -8.116422,
    -5.4343853,
    -8.633481,
    -4.5822935,
    4.702147,
    -9.312987,
    2.7675054,
    -7.721987,
    -6.3676577,
    -0.37824807,
    4.975285,
    -1.0703863,
    -7.048186,
    3.2551363,
    -5.1484137,
    -0.6124341,
    8.236798,
    -6.2988605,
    4.875175,
    9.747056,
    -6.0158887,
    2.6173859,
    -1.0062665,
    7.178995,
    7.630782,
    2.8113313,
    -4.131184,
    4.2534494,
    6.191921,
    8.634554,
    6.077474,
    -4.5797157,
    6.2646003,
    -6.099941,
    -6.4509687,
    -6.469798,
    -1.0613651,
    -4.2965837,
    6.0544004,
    -7.7851696,
    -1.0794077,
    7.1049256,
    -2.953692,
    -6.4183316,
    -3.707389,
    -7.161961,
    7.8284764,
    7.772671,
    6.7529087,
    -7.201663,
    -8.515287,
    8.739942,
    7.792709,
    -1.5942346,
    -8.24341,
    -1.1849,
    -5.559897,
    1.6737964,
    5.3319125,
    -9.57614,
    8.859199,
    6.4098253,
    -9.081881,
];

#[test]
fn test_fused_q4k_dot_simd_failing_block_within_bound() {
    let activations = FAILING_ACTIVATIONS.to_vec();
    let dequantized = dequantize_q4_k(&FAILING_BLOCK).expect("Dequant should succeed");
    let scalar = fused_q4k_dot(&FAILING_BLOCK, &activations).expect("Scalar should succeed");
    let simd = fused_q4k_dot_simd(&FAILING_BLOCK, &activations).expect("SIMD should succeed");
    let bound = q4k_dot_error_bound(&dequantized, &activations);
    // f64 reference: exact sum of the dequantized weights times the activations.
    let reference: f64 = dequantized
        .iter()
        .zip(&activations)
        .map(|(w, a)| f64::from(*w) * f64::from(*a))
        .sum();
    assert!(
        (f64::from(scalar) - reference).abs() <= f64::from(bound),
        "Scalar should be within bound of f64 reference: scalar={}, reference={}, bound={}",
        scalar,
        reference,
        bound
    );
    assert!(
        (f64::from(simd) - reference).abs() <= f64::from(bound),
        "SIMD should be within bound of f64 reference: simd={}, reference={}, bound={}",
        simd,
        reference,
        bound
    );
    assert!(
        (scalar - simd).abs() <= bound,
        "SIMD should match scalar within bound: scalar={}, simd={}, diff={}, bound={}",
        scalar,
        simd,
        (scalar - simd).abs(),
        bound
    );
    // The bound (~60) is ~90x the result (~-0.67) on this cancellation input, so it cannot
    // reject a kernel that returns 0.0 or flips the sign. Probe the same block with
    // non-cancelling activations (every product w * a >= 0) so the bound is tiny next to the sum.
    let probe: Vec<f32> = FAILING_ACTIVATIONS
        .iter()
        .zip(&dequantized)
        .map(|(a, w)| if *w < 0.0 { -a.abs() } else { a.abs() })
        .collect();
    let probe_scalar = fused_q4k_dot(&FAILING_BLOCK, &probe).expect("Scalar probe should succeed");
    let probe_simd = fused_q4k_dot_simd(&FAILING_BLOCK, &probe).expect("SIMD probe should succeed");
    let probe_bound = q4k_dot_error_bound(&dequantized, &probe);
    let probe_reference: f64 = dequantized
        .iter()
        .zip(&probe)
        .map(|(w, a)| f64::from(*w) * f64::from(*a))
        .sum();
    assert!(
        probe_reference > 100.0 * f64::from(probe_bound),
        "Probe reference must exceed 100x its bound: reference={}, bound={}",
        probe_reference,
        probe_bound
    );
    assert!(
        (f64::from(probe_scalar) - probe_reference).abs() <= f64::from(probe_bound),
        "Scalar probe should be within bound of reference: scalar={}, reference={}, bound={}",
        probe_scalar,
        probe_reference,
        probe_bound
    );
    assert!(
        (f64::from(probe_simd) - probe_reference).abs() <= f64::from(probe_bound),
        "SIMD probe should be within bound of reference: simd={}, reference={}, bound={}",
        probe_simd,
        probe_reference,
        probe_bound
    );
}

#[test]
fn test_q4k_dot_error_bound_rejects_dropped_block() {
    // d = 1.0, dmin = 0, every sub-block scale = 1, every nibble = 15, activations = 1.0:
    // each super-block contributes exactly 256 * 15 = 3840. For two blocks the bound is
    // (512 + 2) * f32::EPSILON * (512 * 15) ~= 0.47, far below one dropped block's 3840,
    // so a kernel that drops one block must be caught.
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
    let reference = q4k_f64_reference(&dequantized, &activations);

    assert!(
        (f64::from(full) - reference).abs() <= f64::from(bound),
        "Full kernel should be within bound of f64 reference: full={}, reference={}, bound={}",
        full,
        reference,
        bound
    );
    assert!(
        (f64::from(simd) - reference).abs() <= f64::from(bound),
        "SIMD should be within bound of f64 reference: simd={}, reference={}, bound={}",
        simd,
        reference,
        bound
    );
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
