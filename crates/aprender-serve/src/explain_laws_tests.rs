//! The rules proved in Lean (`ProvableContracts/Theorems/Explain`), held against the real functions.
//! Contract: `contracts/explainers-v1.yaml`.
use super::*;

/// `x[a] + x[b] * x[c]` over `n` columns, as a plain model or as one that calls itself a tree.
struct Product {
    n: usize,
    at: [usize; 3],
    tree: Option<TreeStructure>,
}

impl Explainable for Product {
    fn predict(&self, x: &[f32]) -> Result<f32, ExplainError> {
        let [a, b, c] = self.at;
        Ok(x[a] + x[b] * x[c])
    }

    fn n_features(&self) -> usize {
        self.n
    }

    fn is_tree_model(&self) -> bool {
        self.tree.is_some()
    }

    fn get_tree_structure(&self) -> Option<&TreeStructure> {
        self.tree.as_ref()
    }
}

struct And(TreeStructure);

impl Explainable for And {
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

fn close(actual: f32, wanted: f32, what: &str) {
    assert!(
        (actual - wanted).abs() < 1e-3,
        "{what}: got {actual}, wanted {wanted}"
    );
}

/// Even and odd columns alike, listed (3 columns) and sampled (12 columns).
#[test]
fn law_serve_shap_adds_up_wherever_the_features_stand() {
    for (n, at) in [
        (3, [0, 1, 2]),
        (3, [1, 0, 2]),
        (12, [1, 3, 5]),
        (12, [11, 2, 9]),
    ] {
        let model = Product { n, at, tree: None };
        let out = ShapExplainer::new(vec![vec![0.0; n], vec![1.0; n]])
            .with_nsamples(1)
            .explain(&model, &vec![2.0; n])
            .expect("explain");
        let phi = &out.shap_values;
        assert!(out.verify_consistency(1e-3), "{at:?}: {phi:?}");
        close(phi[at[0]], 1.5, "alone: 2 minus the mean 0.5");
        close(phi[at[1]] + phi[at[2]], 3.5, "4 minus the mean 0.5");
        for j in (0..n).filter(|j| !at.contains(j)) {
            assert_eq!(phi[j], 0.0, "unused column {j}");
        }
    }
}

/// A tree model gets its Shapley values, not one prediction difference for each column.
#[test]
fn law_serve_tree_values_add_up() {
    let tree = DecisionTree::new(
        vec![1, -1, 0, -1, -1],
        vec![0.5, 0.0, 0.5, 0.0, 0.0],
        vec![1, 0, 3, 0, 0],
        vec![2, 0, 4, 0, 0],
        vec![0.0, 0.0, 0.0, 0.0, 6.0],
    );
    let model = And(TreeStructure {
        n_trees: 1,
        n_features: 2,
        trees: vec![tree],
    });
    let out = ShapExplainer::new(vec![vec![0.0, 0.0]])
        .explain(&model, &[1.0, 1.0])
        .expect("explain");
    close(out.shap_values[0], 3.0, "x0");
    close(out.shap_values[1], 3.0, "x1");
    assert!(out.verify_consistency(1e-3));
}
