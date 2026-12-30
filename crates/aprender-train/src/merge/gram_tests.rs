use super::*;

#[test]
fn test_gram_validation_accepts_spd_and_rank_deficient_psd() {
    let eye = GramMatrix::new(2, vec![1.0, 0.0, 0.0, 1.0]).expect("identity is SPD");
    assert_eq!(eye.dim(), 2);
    assert_eq!(eye.data(), &[1.0, 0.0, 0.0, 1.0]);

    // Rank-1 PSD matrix [[1, 1], [1, 1]]
    assert!(GramMatrix::new(2, vec![1.0, 1.0, 1.0, 1.0]).is_ok());

    // Zero matrix is PSD
    assert!(GramMatrix::new(2, vec![0.0, 0.0, 0.0, 0.0]).is_ok());

    // Slight asymmetry within SYMMETRY_TOL is symmetrized
    let sym = GramMatrix::new(2, vec![2.0, 0.50001, 0.49999, 2.0]).expect("symmetrized");
    assert_eq!(sym.data()[1], sym.data()[2]);
}

#[test]
fn test_gram_validation_rejects_negative_diag_asymmetric_and_indefinite() {
    // Zero dim and shape mismatch
    assert!(GramMatrix::new(0, vec![]).is_err());
    assert!(GramMatrix::new(2, vec![1.0, 0.0, 0.0]).is_err());

    // Non-finite
    assert!(GramMatrix::new(2, vec![f32::NAN, 0.0, 0.0, 1.0]).is_err());

    // Negative diagonal (even tiny negative like -1e-7)
    assert!(GramMatrix::new(2, vec![-1e-7, 0.0, 0.0, 1.0]).is_err());
    assert!(GramMatrix::new(2, vec![-1.0, 0.0, 0.0, 1.0]).is_err());

    // Asymmetric
    assert!(GramMatrix::new(2, vec![1.0, 2.0, 0.0, 1.0]).is_err());

    // 2x2 indefinite (violates Cauchy-Schwarz: 2^2 > 1*1)
    assert!(GramMatrix::new(2, vec![1.0, 2.0, 2.0, 1.0]).is_err());

    // 3x3 indefinite that passes pairwise Cauchy-Schwarz (eigenvalues 1.8, 1.8, -0.6)
    let indef_3x3 = vec![1.0, 0.8, 0.8, 0.8, 1.0, -0.8, 0.8, -0.8, 1.0];
    assert!(GramMatrix::new(3, indef_3x3).is_err());
}

#[test]
fn test_gram_from_activations() {
    let r1 = [1.0f32, 2.0];
    let r2 = [3.0f32, -1.0];
    let g = GramMatrix::from_activations(&[&r1[..], &r2[..]]).expect("valid activations");
    assert_eq!(g.dim(), 2);
    // X^T X = [[1+9, 2-3], [2-3, 4+1]] = [[10, -1], [-1, 5]]
    assert!((g.data()[0] - 10.0).abs() < 1e-6);
    assert!((g.data()[1] + 1.0).abs() < 1e-6);
    assert!((g.data()[2] + 1.0).abs() < 1e-6);
    assert!((g.data()[3] - 5.0).abs() < 1e-6);

    assert!(GramMatrix::from_activations(&[]).is_err());
    let bad_row = [1.0f32];
    assert!(GramMatrix::from_activations(&[&r1[..], &bad_row[..]]).is_err());
}
