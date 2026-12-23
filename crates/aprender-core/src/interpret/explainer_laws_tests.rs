//! The rules proved in Lean (`ProvableContracts/Theorems/Explain`), held against the real functions.
//! Contract: `contracts/explainers-v1.yaml`.
use super::*;

fn v(values: &[f32]) -> Vector<f32> {
    Vector::from_slice(values)
}

fn close(actual: f32, wanted: f32, what: &str) {
    assert!(
        (actual - wanted).abs() < 1e-3,
        "{what}: got {actual}, wanted {wanted}"
    );
}

/// The shares of an interaction add up to prediction minus base value and go to the right columns,
/// listed (3 columns) and sampled (12 columns), and an unused column gets 0.
#[test]
fn law_shap_shares_add_up_and_go_to_the_features_that_earn_them() {
    let model = |x: &Vector<f32>| x[0] + x[1] * x[2];
    for n in [3, 12] {
        let background = [v(&vec![0.0; n]), v(&vec![1.0; n])];
        let sample = v(&vec![2.0; n]);
        let explainer = ShapExplainer::new(&background, model).with_n_samples(1);
        let phi = explainer.explain_with_model(&sample, model);
        close(
            phi.sum(),
            model(&sample) - explainer.expected_value(),
            "sum",
        );
        close(phi[0], 1.5, "x0 alone: 2 minus the mean 0.5");
        close(phi[1] + phi[2], 3.5, "the product: 4 minus the mean 0.5");
        for j in 3..n {
            assert_eq!(phi[j], 0.0, "unused column {j}");
        }
    }
}

/// `x[a] + x[b] * x[c]` in every order of the three columns: 2, 1/2, 1/2 go with the features.
#[test]
fn law_shap_share_does_not_depend_on_the_column() {
    for [a, b, c] in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let model = move |x: &Vector<f32>| 2.0 * x[a] + x[b] * x[c];
        let explainer = ShapExplainer::new(&[v(&[0.0; 3])], model);
        let phi = explainer.explain_with_model(&v(&[1.0; 3]), model);
        close(phi[a], 2.0, "alone");
        close(phi[b], 0.5, "in the product");
        close(phi[c], 0.5, "in the product");
    }
}

/// Sorted column `0..m`, predicted exactly, squared loss: `(m^2 - 1) / 6` on average over the
/// shuffles. One shift by a row gives `m - 1`. An unused column gets 0.
#[test]
fn law_importance_of_a_sorted_column_is_twice_its_variance() {
    for m in [50_u16, 200] {
        let x: Vec<Vector<f32>> = (0..m).map(|i| v(&[1.0, f32::from(i)])).collect();
        let y: Vec<f32> = (0..m).map(f32::from).collect();
        let importance = PermutationImportance::compute(
            |row: &Vector<f32>| row[1],
            &x,
            &y,
            |p, t| (p - t).powi(2),
        );
        let wanted = (f32::from(m) * f32::from(m) - 1.0) / 6.0;
        let got = importance.scores()[1];
        assert!(
            (got / wanted - 1.0).abs() < 0.2,
            "{m} rows: got {got}, wanted about {wanted}"
        );
        assert!(importance.scores()[0].abs() < 1e-3 * wanted);
        assert_eq!(importance.ranking(), vec![1, 0]);
    }
}

/// Every feature once, never a less important one first, and a harmful feature last.
#[test]
fn law_ranking_is_sorted_by_the_signed_importance() {
    let importance = PermutationImportance {
        importance: v(&[-0.9, 0.5, 0.0, 0.5, -2.0]),
        baseline_score: 1.0,
    };
    let ranking = importance.ranking();
    assert_eq!(ranking, vec![1, 3, 2, 0, 4]);
    for pair in ranking.windows(2) {
        assert!(importance.importance[pair[0]] >= importance.importance[pair[1]]);
    }
}

/// The point has the class, lies at the border `x0 + x1 = 2`, and a column that the classifier does
/// not use keeps its value to the last bit.
#[test]
fn law_counterfactual_has_the_class_and_lies_at_the_border() {
    let model = |x: &Vector<f32>| usize::from(x[0] + x[1] > 2.0);
    let start = v(&[0.5, 0.5, 0.123]);
    let found = CounterfactualExplainer::new(500, 0.1)
        .find(&start, 1, model)
        .expect("class 1 is near the start");
    let point = &found.counterfactual;
    assert_eq!(model(point), 1);
    assert_eq!(point[2], start[2], "unused column");
    let over = point[0] + point[1] - 2.0;
    assert!(over > 0.0 && over < 1e-5, "{over} over the border");
}

/// `None` only if no point that was tried has the class.
#[test]
fn law_counterfactual_gives_up_only_if_no_tried_point_has_the_class() {
    use std::cell::Cell;
    let start = v(&[0.0, 0.0]);
    for border in [0.05_f32, 1.0, 50.0, 1e9] {
        let seen = Cell::new(false);
        let model = |x: &Vector<f32>| {
            let hit = x[0] - x[1] > border;
            seen.set(seen.get() || hit);
            usize::from(hit)
        };
        let found = CounterfactualExplainer::new(300, 0.1).find(&start, 1, model);
        assert_eq!(found.is_some(), seen.get(), "border {border}");
        assert_eq!(found.is_some(), border < 100.0, "border {border}");
    }
}
