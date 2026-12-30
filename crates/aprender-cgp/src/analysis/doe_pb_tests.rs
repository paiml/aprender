use super::*;

#[test]
fn pb_designs_are_exactly_orthogonal() {
    for design in [
        PbDesign::Pb12,
        PbDesign::Pb20,
        PbDesign::Pb24,
        PbDesign::Pb48,
    ] {
        let k = design.max_factors();
        let x = design.matrix(k).expect("base matrix");
        assert_eq!(x.len(), design.runs());
        assert_eq!(x[0].len(), k);
        verify_orthogonality(&x).expect("X^T X == N * I");

        let folded = design.folded_matrix(k).expect("folded matrix");
        assert_eq!(folded.len(), 2 * design.runs());
        verify_orthogonality(&folded).expect("X_fold^T X_fold == 2N * I");
    }
}

#[test]
fn folded_pb_recovers_exact_main_effects_under_two_factor_interaction() {
    let design = PbDesign::Pb12;
    let x = design.folded_matrix(5).expect("folded PB12");
    let true_effects = [4.0, -2.5, 0.0, 1.25, -6.0];
    let responses: Vec<f64> = x
        .iter()
        .map(|row| {
            let linear: f64 = row
                .iter()
                .zip(&true_effects)
                .map(|(&xi, &eff)| 0.5 * f64::from(xi) * eff)
                .sum();
            // Two-factor interaction term canceled by foldover `-X`.
            let interaction = 3.5 * f64::from(row[0]) * f64::from(row[1]);
            100.0 + linear + interaction
        })
        .collect();

    let est = estimate_main_effects(&x, &responses).expect("effects");
    for (got, want) in est.iter().zip(&true_effects) {
        assert!((got - want).abs() <= 1e-12, "got {got}, want {want}");
    }
}

#[test]
fn invalid_factor_count_and_mismatched_responses_error() {
    assert!(PbDesign::Pb12.matrix(0).is_err());
    assert!(PbDesign::Pb12.matrix(12).is_err());
    let x = PbDesign::Pb12.matrix(4).expect("valid");
    assert!(estimate_main_effects(&x, &[1.0; 11]).is_err());
}

#[test]
fn jagged_matrix_and_non_binary_entries_are_rejected() {
    let jagged_short = vec![vec![1, -1], vec![-1]];
    assert!(estimate_main_effects(&jagged_short, &[1.0, 2.0]).is_err());
    assert!(verify_orthogonality(&jagged_short).is_err());

    let jagged_long = vec![vec![1, -1], vec![-1, 1, 1]];
    assert!(estimate_main_effects(&jagged_long, &[1.0, 2.0]).is_err());

    // Satisfies col_sum == 0 and dot == 6 == n, but violates {-1, +1} domain.
    let non_binary = vec![vec![2], vec![-1], vec![-1], vec![0], vec![0], vec![0]];
    assert!(verify_orthogonality(&non_binary).is_err());
    assert!(estimate_main_effects(&non_binary, &[1.0; 6]).is_err());

    let valid = vec![vec![1], vec![-1]];
    assert!(estimate_main_effects(&valid, &[f64::NAN, 1.0]).is_err());
    assert!(estimate_main_effects(&valid, &[1.0, f64::INFINITY]).is_err());
}
