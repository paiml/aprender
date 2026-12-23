use super::*;

fn v(values: &[f32]) -> Vector<f32> {
    Vector::from_slice(values)
}

/// A classifier has no slope: the answer is a step. The border x0 + x1 = 2 is
/// 0.707 from the start (1.0, from (0.5, 0.5)).
#[test]
fn counterfactual_is_found_away_from_the_border() {
    let model = |x: &Vector<f32>| usize::from(x[0] + x[1] > 2.0);
    let explainer = CounterfactualExplainer::new(500, 0.1);
    let found = explainer
        .find(&v(&[0.5, 0.5]), 1, model)
        .expect("there is one");
    assert_eq!(model(&found.counterfactual), 1);
    // the nearest point is (1, 1); undoing one change leads to (1.5, 0.5)
    assert!(found.distance < 1.05, "distance {}", found.distance);
}

#[test]
fn counterfactual_undoes_changes_that_are_not_needed() {
    let model = |x: &Vector<f32>| usize::from(x[2] > 10.0);
    let explainer = CounterfactualExplainer::new(500, 0.1);
    let found = explainer
        .find(&v(&[1.0, 2.0, 3.0, 4.0]), 1, model)
        .expect("there is one");
    let changes = found.feature_changes();
    assert_eq!([changes[0], changes[1], changes[3]], [0.0, 0.0, 0.0]);
    assert!(
        changes[2] > 7.0 && changes[2] < 7.01,
        "x2 moved {}",
        changes[2]
    );
}

#[test]
fn counterfactual_of_the_wanted_class_is_the_start() {
    let explainer = CounterfactualExplainer::new(10, 0.1);
    let found = explainer.find(&v(&[1.0]), 0, |_| 0).expect("already there");
    assert_eq!(found.distance, 0.0);
}
