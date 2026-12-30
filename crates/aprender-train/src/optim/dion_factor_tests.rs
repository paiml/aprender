use super::*;

fn column_orthonormality_error(x: &[f32], rows: usize, r: usize) -> f32 {
    let mut gram = vec![0.0_f32; r * r];
    matmul_at_b(x, x, rows, r, r, &mut gram);
    let mut err_sq = 0.0_f64;
    for i in 0..r {
        for j in 0..r {
            let target = if i == j { 1.0_f64 } else { 0.0_f64 };
            err_sq += (f64::from(gram[i * r + j]) - target).powi(2);
        }
    }
    err_sq.sqrt() as f32
}

fn col_norm(mat: &[f32], rows: usize, cols: usize, j: usize) -> f32 {
    (0..rows).map(|i| f64::from(mat[i * cols + j]).powi(2)).sum::<f64>().sqrt() as f32
}

fn frob_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum::<f64>().sqrt() as f32
}

#[test]
fn test_dion_low_rank_orthonormality_and_exact_rank_reconstruction() {
    let (rows, cols, true_rank) = (6, 5, 2);
    let u: Vec<f32> = (0..(rows * true_rank)).map(|i| ((i as f32) * 0.61 + 0.2).sin()).collect();
    let v: Vec<f32> =
        (0..(cols * true_rank)).map(|i| ((i as f32) * 0.93 - 0.3).cos() * 2.0).collect();
    let b = matmul_a_bt(&u, &v, rows, cols, true_rank);

    let q0 = init_orthonormal_basis(cols, true_rank, 123, 0, 1e-7).expect("init Q0");
    let fact = low_rank_orthonormalize(&b, rows, cols, &q0, true_rank, 1, 1e-7).expect("fact");

    assert_eq!(fact.effective_rank, true_rank);
    assert!(column_orthonormality_error(&fact.p, rows, true_rank) < 1e-5);
    for j in 0..true_rank {
        assert!((col_norm(&fact.q, cols, true_rank, j) - 1.0).abs() < 1e-5);
    }
    assert!(frob_diff(&b, &fact.reconstruct()) < 1e-4);
}

#[test]
fn test_dion_tiny_gradient_does_not_freeze() {
    let (rows, cols, rank) = (4, 4, 2);
    let b: Vec<f32> = (0..(rows * cols)).map(|k| ((k as f32) * 0.47 + 0.3).sin() * 1e-12).collect();
    let q0 = init_orthonormal_basis(cols, rank, 7, 1, 1e-7).expect("init Q0");
    let fact = low_rank_orthonormalize(&b, rows, cols, &q0, rank, 1, 1e-7).expect("tiny fact");
    assert_eq!(fact.effective_rank, rank);
    assert!(column_orthonormality_error(&fact.p, rows, rank) < 1e-5);
}

#[test]
fn test_dion_partial_rank_collapse_recovers_on_next_step() {
    let (rows, cols, rank) = (6, 5, 3);
    let b_rank1: Vec<f32> = (0..rows)
        .flat_map(|i| (0..cols).map(move |j| (i as f32 + 1.0) * (j as f32 + 1.0)))
        .collect();
    let q0 = init_orthonormal_basis(cols, rank, 42, 0, 1e-7).expect("q0");
    let f1 = low_rank_orthonormalize(&b_rank1, rows, cols, &q0, rank, 1, 1e-7).expect("step 1");
    assert_eq!(f1.effective_rank, 1);
    for j in 0..rank {
        assert!((col_norm(&f1.q, cols, rank, j) - 1.0).abs() < 1e-5);
    }

    // Subsequent full-rank matrix using warm-started f1.q must recover full rank 3!
    let b_full: Vec<f32> =
        (0..(rows * cols)).map(|k| ((k as f32) * 0.71 + 0.2).sin() * 2.0).collect();
    let f2 = low_rank_orthonormalize(&b_full, rows, cols, &f1.q, rank, 1, 1e-7).expect("step 2");
    assert_eq!(f2.effective_rank, rank);
}

#[test]
fn test_dion_p_rank_gt_q_rank_zeros_collapsed_update_columns() {
    // Regression test: B = diag(1.0, 8e-8, 0.0) with rank=2, eps=1e-7 and q_init whose first
    // column shrinks ||B Q||_F so rel_eps_P < 8e-8 <= eps. Column 1 passes P ortho (p_rank=2)
    // but collapses in ColumnNormalize(R) (q_rank=1). Collapsed p[:, 1] must be zeroed so P Q^T
    // never leaks random replenishment vectors into row 1 or zero-gradient column 2.
    let b = vec![1.0_f32, 0.0, 0.0, 0.0, 8e-8, 0.0, 0.0, 0.0, 0.0];
    let s = 0.96_f32.sqrt();
    let q_init = vec![0.2, 0.0, 0.0, 1.0, s, 0.0];
    let fact = low_rank_orthonormalize(&b, 3, 3, &q_init, 2, 1, 1e-7).expect("fact");
    assert_eq!(fact.effective_rank, 1);
    // Warm-start Q still has full unit-norm columns (no permanent rank collapse).
    assert!((col_norm(&fact.q, 3, 2, 0) - 1.0).abs() < 1e-5);
    assert!((col_norm(&fact.q, 3, 2, 1) - 1.0).abs() < 1e-5);
    // Update P Q^T must have zero in row 1 (collapsed column) and zero in column 2.
    let upd = fact.orthonormal_update();
    assert!((upd[0] - 1.0).abs() < 1e-5);
    for &v in &upd[3..9] {
        assert_eq!(v, 0.0, "collapsed column leaked non-zero update: {upd:?}");
    }
}
