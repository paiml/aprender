use super::*;

fn v(values: &[f32]) -> Vector<f32> {
    Vector::from_slice(values)
}

fn close(actual: f32, wanted: f32) {
    assert!(
        (actual - wanted).abs() < 1e-3,
        "got {actual}, wanted {wanted}"
    );
}

#[test]
fn shap_splits_an_interaction_between_its_two_features() {
    let model = |x: &Vector<f32>| x[0] * x[1];
    let explainer = ShapExplainer::new(&[v(&[0.0, 0.0])], model);
    let phi = explainer.explain_with_model(&v(&[1.0, 1.0]), model);
    close(phi[0], 0.5);
    close(phi[1], 0.5);
}

#[test]
fn shap_gives_an_unused_feature_nothing_and_equal_features_the_same() {
    let model = |x: &Vector<f32>| (x[0] * x[1]).max(0.0) + x[0] + x[1];
    let background = [v(&[0.0, 0.0, 5.0]), v(&[0.5, 0.5, -3.0])];
    let explainer = ShapExplainer::new(&background, model);
    let sample = v(&[2.0, 2.0, 9.0]);
    let phi = explainer.explain_with_model(&sample, model);
    close(phi[2], 0.0);
    close(phi[0], phi[1]);
    close(phi.sum(), model(&sample) - explainer.expected_value());
}

/// 12 features: too many to list every coalition, so permutations are sampled.
#[test]
fn shap_samples_permutations_for_many_features() {
    let model = |x: &Vector<f32>| x[0] * x[1] + 2.0 * x[2];
    let background = [v(&[0.0; 12])];
    let sample = v(&[1.0; 12]);
    let few = ShapExplainer::new(&background, model).with_n_samples(3);
    let many = ShapExplainer::new(&background, model).with_n_samples(2000);
    let phi_few = few.explain_with_model(&sample, model);
    let phi = many.explain_with_model(&sample, model);

    assert!((phi[0] - 0.5).abs() < 0.05, "x0: {}", phi[0]);
    assert!((phi[1] - 0.5).abs() < 0.05, "x1: {}", phi[1]);
    close(phi[2], 2.0);
    for i in 3..12 {
        close(phi[i], 0.0);
    }
    close(phi.sum(), 3.0);
    close(phi_few.sum(), 3.0);
    assert!(
        (phi_few[0] - phi[0]).abs() > 0.01,
        "with_n_samples changes nothing: {} and {}",
        phi_few[0],
        phi[0]
    );
    // seeded: the same call gives the same numbers
    assert_eq!(
        phi.as_slice(),
        many.explain_with_model(&sample, model).as_slice()
    );
}
