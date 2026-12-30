use super::*;
use approx::assert_abs_diff_eq;

fn transpose_mat(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0_f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            t[j * rows + i] = m[i * cols + j];
        }
    }
    t
}

fn orthogonality_error(u: &[f32], rows: usize, cols: usize) -> f32 {
    let (r, mat) =
        if rows >= cols { (cols, transpose_mat(u, rows, cols)) } else { (rows, u.to_vec()) };
    let c = rows.max(cols);
    let mut gram = vec![0.0_f32; r * r];
    matmul_a_bt(&mat, r, c, &mut gram);
    let mut err_sq = 0.0_f64;
    for i in 0..r {
        for j in 0..r {
            let target = if i == j { 1.0_f64 } else { 0.0_f64 };
            let diff = f64::from(gram[i * r + j]) - target;
            err_sq += diff * diff;
        }
    }
    err_sq.sqrt() as f32
}

fn off_diagonal_norm(u: &[f32], rows: usize, cols: usize) -> f32 {
    let (r, mat) =
        if rows >= cols { (cols, transpose_mat(u, rows, cols)) } else { (rows, u.to_vec()) };
    let c = rows.max(cols);
    let mut gram = vec![0.0_f32; r * r];
    matmul_a_bt(&mat, r, c, &mut gram);
    let mut err_sq = 0.0_f64;
    for i in 0..r {
        for j in 0..r {
            if i != j {
                let v = f64::from(gram[i * r + j]);
                err_sq += v * v;
            }
        }
    }
    err_sq.sqrt() as f32
}

#[test]
fn test_newton_schulz_orthogonality_error() {
    let (rows, cols) = (4, 4);
    let mut m = vec![0.0_f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            m[i * cols + j] =
                if i == j { 2.0 + 0.3 * i as f32 } else { 0.15 * ((i + j) as f32).sin() };
        }
    }
    let u = newton_schulz_5(&m, rows, cols).expect("newton_schulz_5 succeeds");
    let err = orthogonality_error(&u, rows, cols);
    let off_diag = off_diagonal_norm(&u, rows, cols);
    assert!(err < 1.2, "orthogonality error too large: {err}");
    assert!(off_diag < 0.3, "off-diagonal inner products too large: {off_diag}");

    let norm: f32 = m.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let normalized: Vec<f32> = m.iter().map(|&v| v / norm).collect();
    assert!(err < orthogonality_error(&normalized, rows, cols));
}

#[test]
fn test_newton_schulz_tall_vs_wide_transpose_symmetry() {
    let (rows, cols) = (6, 3);
    let tall: Vec<f32> =
        (0..(rows * cols)).map(|k| ((k as f32) * 0.73 + 0.1).sin() * 1.5).collect();
    let wide = transpose_mat(&tall, rows, cols);
    let u_tall = newton_schulz_5(&tall, rows, cols).expect("tall NS-5");
    let u_wide = newton_schulz_5(&wide, cols, rows).expect("wide NS-5");
    let u_tall_t = transpose_mat(&u_tall, rows, cols);
    for (&a, &b) in u_tall_t.iter().zip(u_wide.iter()) {
        assert_abs_diff_eq!(a, b, epsilon = 1e-6);
        assert!(a.is_finite());
    }
}

#[test]
fn test_newton_schulz_large_finite_matrix_avoids_subnormal_underflow() {
    // Entries near 1e38 have frob_norm > 8.5e37 where (1/norm) as f32 would underflow.
    let m = vec![1e38_f32, 0.0, 0.0, 1e38_f32];
    let u = newton_schulz_5(&m, 2, 2).expect("large finite matrix succeeds");
    assert!(u.iter().all(|v| v.is_finite()));
    assert!(orthogonality_error(&u, 2, 2) < 0.5);
}

#[test]
fn test_rms_scale_exactness() {
    for (r, c, expected) in [(4, 4, 0.4_f32), (16, 4, 0.8), (4, 16, 0.8), (100, 25, 2.0)] {
        assert_abs_diff_eq!(rms_scale(r, c).expect("valid"), expected, epsilon = 1e-6);
    }
    assert!(matches!(rms_scale(0, 4), Err(MuonError::ZeroDimension { rows: 0, cols: 4 })));
    assert!(matches!(rms_scale(4, 0), Err(MuonError::ZeroDimension { rows: 4, cols: 0 })));
}
