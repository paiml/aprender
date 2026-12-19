use super::*;

#[test]
fn test_dot_and_axpy_parity_qwen4_and_tail_dims() {
    for d in [0, 1, 3, 5, 13, 128, 256, 2048] {
        let a: Vec<f32> = (0..d)
            .map(|i| ((i * 17 + 3) % 53) as f32 * 0.02 - 0.5)
            .collect();
        let b: Vec<f32> = (0..d)
            .map(|i| ((i * 23 + 7) % 47) as f32 * 0.02 - 0.45)
            .collect();
        let expected_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot_f32_fast(&a, &b) - expected_dot).abs() < 1e-4);

        let mut dst = a.clone();
        axpy_f32_fast(&mut dst, &b, 0.37);
        for i in 0..d {
            let want = a[i] + 0.37 * b[i];
            assert!((dst[i] - want).abs() < 1e-5);
        }
    }
}

#[test]
fn test_weighted_sum_rows_fast_matches_f64_reference_and_zero_dim() {
    assert!(weighted_sum_rows_fast(&[1.0], &[], 0).is_empty());
    let (s, d) = (4, 2048);
    let w = [0.2f32, 0.3, 0.15, 0.35];
    let rows: Vec<f32> = (0..s * d)
        .map(|i| (((i * 19 + 5) % 89) as f32 - 44.0) * 0.01)
        .collect();
    let got = weighted_sum_rows_fast(&w, &rows, d);
    for c in 0..d {
        let mut want = 0.0f64;
        for r in 0..s {
            want += f64::from(w[r]) * f64::from(rows[r * d + c]);
        }
        assert!((got[c] - want as f32).abs() < 1e-5);
    }
    // Exact f64 accumulation contract: 16777216.0 + 1.0 + 1.0 == 16777218.0 (f32 loses +1/+1)
    let f64_out = weighted_sum_rows_fast(&[1.0, 1.0, 1.0], &[16_777_216.0, 1.0, 1.0], 1);
    assert_eq!(f64_out, vec![16_777_218.0f32]);
}

#[test]
fn test_dot_and_axpy_unequal_lengths_use_min() {
    // Kills min -> a.len() and min -> b.len() mutants
    assert_eq!(dot_f32_fast(&[1.0, 2.0, 3.0], &[1.0]), 1.0);
    assert_eq!(dot_f32_fast(&[1.0], &[1.0, 2.0, 3.0]), 1.0);

    let mut dst3 = [10.0f32, 20.0, 30.0];
    axpy_f32_fast(&mut dst3, &[2.0], 3.0);
    assert_eq!(dst3, [16.0, 20.0, 30.0]);

    let mut dst1 = [10.0f32];
    axpy_f32_fast(&mut dst1, &[2.0, 5.0, 7.0], 3.0);
    assert_eq!(dst1, [16.0]);
}
