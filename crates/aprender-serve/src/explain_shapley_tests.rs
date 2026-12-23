use super::*;

struct Closure(usize, fn(&[f32]) -> f32);

impl Explainable for Closure {
    fn predict(&self, x: &[f32]) -> Result<f32, ExplainError> {
        Ok((self.1)(x))
    }

    fn n_features(&self) -> usize {
        self.0
    }
}

/// A tree model: x0 AND x1.
struct AndTree(TreeStructure);

impl Explainable for AndTree {
    fn predict(&self, x: &[f32]) -> Result<f32, ExplainError> {
        Ok(self.0.trees[0].predict(x))
    }

    fn n_features(&self) -> usize {
        2
    }

    fn is_tree_model(&self) -> bool {
        true
    }

    fn get_tree_structure(&self) -> Option<&TreeStructure> {
        Some(&self.0)
    }
}

fn close(actual: f32, wanted: f32) {
    assert!(
        (actual - wanted).abs() < 1e-3,
        "got {actual}, wanted {wanted}"
    );
}

#[test]
fn every_feature_of_a_linear_model_gets_its_share() {
    let model = Closure(3, |x| x[0] + 2.0 * x[1] + 3.0 * x[2]);
    let explainer = ShapExplainer::new(vec![vec![0.0; 3]]);
    let out = explainer
        .explain(&model, &[1.0, 1.0, 1.0])
        .expect("explain");
    for (got, wanted) in out.shap_values.iter().zip([1.0, 2.0, 3.0]) {
        close(*got, wanted);
    }
}

#[test]
fn tree_values_equal_the_enumeration_of_coalitions() {
    let tree = DecisionTree::new(
        vec![0, -1, 1, -1, -1],
        vec![0.5, 0.0, 0.5, 0.0, 0.0],
        vec![1, 0, 3, 0, 0],
        vec![2, 0, 4, 0, 0],
        vec![0.0, 0.0, 0.0, 0.0, 1.0],
    );
    let model = AndTree(TreeStructure {
        n_trees: 1,
        n_features: 2,
        trees: vec![tree],
    });
    let explainer = ShapExplainer::new(vec![vec![0.0, 0.0]]);
    let out = explainer.explain(&model, &[1.0, 1.0]).expect("explain");
    close(out.shap_values[0], 0.5);
    close(out.shap_values[1], 0.5);
}

/// 12 features: permutations are sampled from a seeded generator.
#[test]
fn many_features_are_sampled_and_add_up() {
    let model = Closure(12, |x| x[0] * x[1] + 2.0 * x[3]);
    let explain = |n| {
        ShapExplainer::new(vec![vec![0.0; 12]])
            .with_nsamples(n)
            .explain(&model, &[1.0; 12])
            .expect("explain")
    };
    let many = explain(2000);
    assert!(
        (many.shap_values[0] - 0.5).abs() < 0.05,
        "{:?}",
        many.shap_values
    );
    assert!(
        (many.shap_values[1] - 0.5).abs() < 0.05,
        "{:?}",
        many.shap_values
    );
    close(many.shap_values[3], 2.0);
    close(many.shap_values[2], 0.0);
    assert!(many.verify_consistency(1e-3));
    assert_eq!(many.shap_values, explain(2000).shap_values, "seeded");
    assert!((explain(3).shap_values[0] - many.shap_values[0]).abs() > 0.01);
}
