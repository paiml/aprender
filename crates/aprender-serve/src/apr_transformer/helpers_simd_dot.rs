
// ============================================================================
// Tests for SIMD Helpers (PMAT-802: T-COV-95)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // -------------------------------------------------------------------------
    // simd_dot_f32 Tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_simd_dot_f32_basic() {
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![5.0f32, 6.0, 7.0, 8.0];
        let result = simd_dot_f32(&a, &b);
        // 1*5 + 2*6 + 3*7 + 4*8 = 5 + 12 + 21 + 32 = 70
        assert!((result - 70.0).abs() < 0.001);
    }

    #[test]
    fn test_simd_dot_f32_zeros() {
        let a = vec![0.0f32; 16];
        let b = vec![1.0f32; 16];
        let result = simd_dot_f32(&a, &b);
        assert!((result - 0.0).abs() < 0.001);
    }

    #[test]
    fn test_simd_dot_f32_ones() {
        let a = vec![1.0f32; 16];
        let b = vec![1.0f32; 16];
        let result = simd_dot_f32(&a, &b);
        assert!((result - 16.0).abs() < 0.001);
    }

    #[test]
    fn test_simd_dot_f32_large_vector() {
        // Test with vector size > 8 to exercise AVX2 path
        let n = 64;
        let a: Vec<f32> = (1..=n).map(|i| i as f32).collect();
        let b = vec![1.0f32; n];
        let result = simd_dot_f32(&a, &b);
        // Sum of 1 to 64 = 64*65/2 = 2080
        assert!((result - 2080.0).abs() < 0.001);
    }

    #[test]
    fn test_simd_dot_f32_remainder() {
        // Test with size not divisible by 8 to exercise remainder handling
        let n = 13;
        let a = vec![2.0f32; n];
        let b = vec![3.0f32; n];
        let result = simd_dot_f32(&a, &b);
        // 2*3*13 = 78
        assert!((result - 78.0).abs() < 0.001);
    }

    #[test]
    fn test_simd_dot_f32_small_vector() {
        // Test with size < 8 to exercise scalar fallback
        let a = vec![1.0f32, 2.0, 3.0];
        let b = vec![4.0f32, 5.0, 6.0];
        let result = simd_dot_f32(&a, &b);
        // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
        assert!((result - 32.0).abs() < 0.001);
    }

    #[test]
    fn test_simd_dot_f32_negative() {
        let a = vec![-1.0f32, 2.0, -3.0, 4.0];
        let b = vec![1.0f32, 1.0, 1.0, 1.0];
        let result = simd_dot_f32(&a, &b);
        // -1 + 2 - 3 + 4 = 2
        assert!((result - 2.0).abs() < 0.001);
    }

    // -------------------------------------------------------------------------
    // simd_add_weighted Tests
    // -------------------------------------------------------------------------

    #[test]
    fn test_simd_add_weighted_basic() {
        let mut out = vec![1.0f32, 2.0, 3.0, 4.0];
        let val = vec![10.0f32, 20.0, 30.0, 40.0];
        simd_add_weighted(&mut out, &val, 0.5);
        // out[i] = out[i] + 0.5 * val[i]
        assert!((out[0] - 6.0).abs() < 0.001); // 1 + 0.5*10 = 6
        assert!((out[1] - 12.0).abs() < 0.001); // 2 + 0.5*20 = 12
        assert!((out[2] - 18.0).abs() < 0.001); // 3 + 0.5*30 = 18
        assert!((out[3] - 24.0).abs() < 0.001); // 4 + 0.5*40 = 24
    }

    #[test]
    fn test_simd_add_weighted_zero_weight() {
        let mut out = vec![1.0f32, 2.0, 3.0, 4.0];
        let val = vec![100.0f32; 4];
        simd_add_weighted(&mut out, &val, 0.0);
        // out should remain unchanged
        assert!((out[0] - 1.0).abs() < 0.001);
        assert!((out[1] - 2.0).abs() < 0.001);
    }

    #[test]
    fn test_simd_add_weighted_large_vector() {
        // Test with vector size > 8 to exercise AVX2 path
        let n = 64;
        let mut out = vec![1.0f32; n];
        let val = vec![2.0f32; n];
        simd_add_weighted(&mut out, &val, 3.0);
        // out[i] = 1 + 3*2 = 7
        for &v in &out {
            assert!((v - 7.0).abs() < 0.001);
        }
    }

    #[test]
    fn test_simd_add_weighted_remainder() {
        // Test with size not divisible by 8
        let n = 11;
        let mut out = vec![0.0f32; n];
        let val: Vec<f32> = (1..=n).map(|i| i as f32).collect();
        simd_add_weighted(&mut out, &val, 2.0);
        // out[i] = 0 + 2*val[i]
        for (i, &v) in out.iter().enumerate() {
            let expected = 2.0 * (i + 1) as f32;
            assert!((v - expected).abs() < 0.001);
        }
    }

    #[test]
    fn test_simd_add_weighted_small_vector() {
        // Test with size < 8 to exercise scalar fallback
        let mut out = vec![5.0f32, 10.0];
        let val = vec![1.0f32, 1.0];
        simd_add_weighted(&mut out, &val, -2.0);
        // out[0] = 5 + (-2)*1 = 3
        // out[1] = 10 + (-2)*1 = 8
        assert!((out[0] - 3.0).abs() < 0.001);
        assert!((out[1] - 8.0).abs() < 0.001);
    }

    #[test]
    fn test_simd_add_weighted_accumulate() {
        // Test multiple accumulations
        let mut out = vec![0.0f32; 16];
        let val1 = vec![1.0f32; 16];
        let val2 = vec![2.0f32; 16];

        simd_add_weighted(&mut out, &val1, 1.0);
        simd_add_weighted(&mut out, &val2, 0.5);
        // out = 0 + 1*1 + 0.5*2 = 2
        for &v in &out {
            assert!((v - 2.0).abs() < 0.001);
        }
    }

    // -------------------------------------------------------------------------
    // Row helpers: one call per block of rows, the same bits as one call per row
    // -------------------------------------------------------------------------

    fn mixed_rows(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 + seed * 11) % 29) as f32 * 0.07 - 1.0)
            .collect()
    }

    fn row_bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn test_simd_dot_rows_equals_simd_dot_f32_per_row() {
        for n in [3, 8, 13, 32] {
            let stride = n + 3;
            let x = mixed_rows(n, 1);
            let rows = mixed_rows(4 * stride + n, 2);
            let mut got = vec![0.0f32; 5];
            simd_dot_rows(&x, &rows, stride, &mut got);
            let want: Vec<f32> = (0..5)
                .map(|r| simd_dot_f32(&x, &rows[r * stride..r * stride + n]))
                .collect();
            assert_eq!(row_bits(&got), row_bits(&want), "n={n}");
        }
    }

    #[test]
    fn test_simd_add_weighted_rows_equals_simd_add_weighted_per_row() {
        for n in [3, 8, 13, 32] {
            let stride = n + 3;
            let weights = mixed_rows(5, 3);
            let rows = mixed_rows(4 * stride + n, 4);
            let mut got = mixed_rows(n, 5);
            let mut want = got.clone();
            simd_add_weighted_rows(&mut got, &weights, &rows, stride);
            for (r, &w) in weights.iter().enumerate() {
                simd_add_weighted(&mut want, &rows[r * stride..r * stride + n], w);
            }
            assert_eq!(row_bits(&got), row_bits(&want), "n={n}");
        }
    }

    #[test]
    fn test_f32_matmul_equals_simd_dot_f32_per_output() {
        // One output count below the parallel threshold, one above it with a short last chunk
        for out_dim in [7, F32_PARALLEL_THRESHOLD + 9] {
            let in_dim = 21;
            let input = mixed_rows(2 * in_dim, 6);
            let weight = mixed_rows(in_dim * out_dim, 7);
            let got = f32_matmul(&input, &weight, in_dim, out_dim);
            let mut want = Vec::new();
            for x in input.chunks_exact(in_dim) {
                for row in weight.chunks_exact(in_dim) {
                    want.push(simd_dot_f32(x, row));
                }
            }
            assert_eq!(row_bits(&got), row_bits(&want), "out_dim={out_dim}");
        }
    }
}
