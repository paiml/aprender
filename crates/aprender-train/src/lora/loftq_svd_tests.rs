use super::*;

#[test]
fn test_small_scale_matrix_converges_accurately() {
    // Entries ~1e-8 so singular values are < 1e-6; verifies no premature 1-iter stop.
    let (out_dim, in_dim) = (8, 8);
    let mut mat = vec![0.0_f32; out_dim * in_dim];
    for i in 0..out_dim {
        for j in 0..in_dim {
            let u1 = ((i as f32) * 0.7).sin();
            let v1 = ((j as f32) * 0.5).cos();
            let u2 = ((i as f32) * 1.3).cos();
            let v2 = ((j as f32) * 1.1).sin();
            mat[i * in_dim + j] = (u1 * v1 + 0.3 * u2 * v2) * 1e-8;
        }
    }
    let (b, a) = truncated_svd_factors(&mat, out_dim, in_dim, 2, 42).expect("small-scale svd");
    let recon = matmul_ba(&b, &a, out_dim, in_dim, 2).expect("matmul");

    let err_sq: f64 =
        mat.iter().zip(recon.iter()).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum();
    let norm_sq: f64 = mat.iter().map(|&x| f64::from(x).powi(2)).sum();
    let rel_err = (err_sq / norm_sq).sqrt();
    assert!(rel_err < 1e-3, "small-scale rank-2 SVD relative error too large: {rel_err}");
}

#[test]
fn test_large_scale_matrix_does_not_overflow_f32_norm() {
    // |x| > 1.84e19 overflows f32 x*x; f64 accumulation must succeed cleanly.
    let (out_dim, in_dim) = (6, 6);
    let mut mat = vec![0.0_f32; out_dim * in_dim];
    for i in 0..out_dim {
        for j in 0..in_dim {
            mat[i * in_dim + j] = (((i + 1) * (j + 1)) as f32) * 1e19;
        }
    }
    let (b, a) = truncated_svd_factors(&mat, out_dim, in_dim, 1, 7).expect("large-scale svd");
    assert!(b.iter().all(|x| x.is_finite()));
    assert!(a.iter().all(|x| x.is_finite()));
    let recon = matmul_ba(&b, &a, out_dim, in_dim, 1).expect("matmul");
    assert!(recon.iter().all(|x| x.is_finite()));
}

#[test]
fn test_zero_matrix_and_zero_dim_guards() {
    let zeros = vec![0.0_f32; 16];
    let (b, a) = truncated_svd_factors(&zeros, 4, 4, 2, 1).expect("zero matrix");
    assert!(b.iter().all(|&x| x == 0.0));
    assert!(a.iter().all(|&x| x == 0.0));

    assert!(truncated_svd_factors(&[], 0, 4, 1, 1).is_err());
    assert!(matmul_ba(&[], &[], 0, 0, 0).is_err());
    assert!(matmul_ba(&[], &[], 4, 0, 0).is_err());
}
