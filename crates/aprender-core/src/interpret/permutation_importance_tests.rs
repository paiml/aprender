use super::*;

fn v(values: &[f32]) -> Vector<f32> {
    Vector::from_slice(values)
}

/// Sorted data: moving each value one row on barely changes it.
#[test]
fn permutation_importance_really_shuffles_sorted_data() {
    let x: Vec<Vector<f32>> = (0..100).map(|i| v(&[i as f32, 0.0])).collect();
    let y: Vec<f32> = (0..100).map(|i| i as f32).collect();
    let run =
        || PermutationImportance::compute(|s: &Vector<f32>| s[0], &x, &y, |p, t| (p - t).powi(2));
    let importance = run();
    // the mean over all shuffles is 2 * variance = 1666.5
    let got = importance.scores()[0];
    assert!((got - 1666.5).abs() < 250.0, "importance of x0: {got}");
    assert!(importance.scores()[1].abs() < 1e-3);
    assert_eq!(got, run().scores()[0], "seeded");
}

#[test]
fn permutation_ranking_is_by_importance_not_by_size() {
    let importance = PermutationImportance {
        importance: v(&[-0.9, 0.5, 0.0]),
        baseline_score: 1.0,
    };
    assert_eq!(importance.ranking(), vec![1, 2, 0]);
}
