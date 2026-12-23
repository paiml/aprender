use super::*;
use crate::primitives::Matrix;

/// The booster is binary: a third class is refused, not silently never predicted.
#[test]
fn fit_refuses_more_than_two_classes() {
    let x = Matrix::from_vec(6, 1, vec![0.0, 0.1, 1.0, 1.1, 2.0, 2.1]).expect("valid");
    let mut gbm = GradientBoostingClassifier::new().with_n_estimators(5);
    let err = gbm
        .fit(&x, &[0, 0, 1, 1, 2, 2])
        .expect_err("three classes must be refused");
    assert!(err.to_string().contains("binary"), "error: {err}");
    assert!(gbm.predict(&x).is_err(), "a refused fit leaves no model");
}
