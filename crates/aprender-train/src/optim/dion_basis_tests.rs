use super::*;

fn col_norm(mat: &[f32], rows: usize, cols: usize, j: usize) -> f32 {
    (0..rows).map(|i| f64::from(mat[i * cols + j]).powi(2)).sum::<f64>().sqrt() as f32
}

#[test]
fn test_orthonormalize_columns_scale_relative_tiny_matrix() {
    // Entries ~1e-15 << eps = 1e-7 must still orthonormalize cleanly.
    let mut m = vec![1e-15_f32, 0.0, 0.0, 2e-15_f32, 1e-15_f32, 1e-15_f32];
    let eff = orthonormalize_columns(&mut m, 3, 2, 1e-7).expect("tiny ortho");
    assert_eq!(eff, 2);
    assert!((col_norm(&m, 3, 2, 0) - 1.0).abs() < 1e-5);
    assert!((col_norm(&m, 3, 2, 1) - 1.0).abs() < 1e-5);
}

#[test]
fn test_orthonormalize_columns_error_payload_and_init_basis_validation() {
    let mut m = vec![1.0_f32; 6];
    assert!(matches!(
        orthonormalize_columns(&mut m, 2, 3, 1e-7),
        Err(DionError::RankExceedsDimension { rank: 3, rows: 2, cols: 3 })
    ));
    assert!(init_orthonormal_basis(4, 2, 1, 0, 0.0).is_err());
    assert!(init_orthonormal_basis(4, 2, 1, 0, f32::NAN).is_err());
}

#[test]
fn test_column_normalize_replenishes_zero_columns() {
    // Column 0 active, column 1 zero -> active_count == 1, yet both columns of Q have unit norm.
    let r_scaled = vec![3.0_f32, 0.0, 4.0, 0.0, 0.0, 0.0];
    let mut q = vec![0.0_f32; 6];
    let collapsed = column_normalize_and_replenish(&r_scaled, &mut q, 3, 2, 1e-7, 42, 1);
    assert_eq!(collapsed, vec![1]);
    assert!((col_norm(&q, 3, 2, 0) - 1.0).abs() < 1e-5);
    assert!((col_norm(&q, 3, 2, 1) - 1.0).abs() < 1e-5);
    // Column 0 matches exact ColumnNormalize([3, 4, 0]) = [0.6, 0.8, 0.0].
    assert!((q[0] - 0.6).abs() < 1e-6);
    assert!((q[2] - 0.8).abs() < 1e-6);
}

#[test]
fn test_orthonormalize_columns_large_finite_matrix_no_overflow() {
    // Entries near 3e38_f32 must pre-scale in f64 so ortho_col never overflows intermediate f32.
    let mut m = vec![3e38_f32, 3e38, 3e38, 3e38, 3e38, 3e38, 3e38, -3e38];
    let eff = orthonormalize_columns(&mut m, 4, 2, 1e-7).expect("large finite ortho");
    assert_eq!(eff, 2);
    assert!(m.iter().all(|v| v.is_finite()));
    assert!((col_norm(&m, 4, 2, 0) - 1.0).abs() < 1e-5);
    assert!((col_norm(&m, 4, 2, 1) - 1.0).abs() < 1e-5);
}
