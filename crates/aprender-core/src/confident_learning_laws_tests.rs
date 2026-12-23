//! The rules proved in Lean (`ProvableContracts/Theorems/Explain/LabelTools.lean`), held against the
//! real functions. Contract: `contracts/explainers-v1.yaml`.
use super::*;

fn rows(probs: &[[f32; 3]]) -> Vec<Vector<f32>> {
    probs.iter().map(|p| Vector::from_slice(p)).collect()
}

/// Examples, 3 classes: the likeliest of each given label reaches its mean, so something is counted.
fn cases() -> Vec<(Vec<usize>, Vec<Vector<f32>>)> {
    vec![
        (vec![0], rows(&[[0.1, 0.2, 0.7]])),
        (vec![1, 1], rows(&[[0.8, 0.1, 0.1], [0.7, 0.2, 0.1]])),
        (
            vec![0, 0, 1, 1, 2],
            rows(&[
                [0.9, 0.05, 0.05],
                [0.3, 0.6, 0.1],
                [0.1, 0.8, 0.1],
                [0.6, 0.3, 0.1],
                [0.2, 0.2, 0.6],
            ]),
        ),
    ]
}

#[test]
fn law_confident_joint_adds_up_and_counts_an_example_in_its_own_row() {
    let cl = ConfidentLearning::new(3);
    for (labels, probs) in cases() {
        let joint = cl.compute_confident_joint(&labels, &probs);
        let total: f32 = joint.iter().flatten().sum();
        assert!((total - 1.0).abs() < 1e-6, "{labels:?}: {joint:?}");
        for (i, row) in joint.iter().enumerate() {
            if !labels.contains(&i) {
                assert_eq!(row, &vec![0.0; 3], "nobody has label {i}");
                for other in &joint {
                    assert_eq!(other[i], 0.0, "class {i} has no threshold");
                }
            }
        }
    }
}

#[test]
fn law_confident_threshold_is_the_mean_over_the_given_label() {
    let cl = ConfidentLearning::new(3);
    let (labels, probs) = cases().remove(2);
    let joint = cl.compute_confident_joint(&labels, &probs);
    // t = [0.6, 0.55, 0.6]: examples 1 and 3 count as label errors
    for (i, k, wanted) in [(0, 0, 0.2), (0, 1, 0.2), (1, 1, 0.2), (1, 0, 0.2)] {
        assert!((joint[i][k] - wanted).abs() < 1e-6, "[{i}][{k}]: {joint:?}");
    }
}

#[test]
fn law_noise_matrix_columns_add_up_to_one() {
    let cl = ConfidentLearning::new(3);
    let mut all = cases();
    all.push((vec![], vec![]));
    for (labels, probs) in all {
        let noise = cl.estimate_noise_matrix(&labels, &probs);
        for k in 0..3 {
            let column: f32 = noise.iter().map(|row| row[k]).sum();
            assert!(
                (column - 1.0).abs() < 1e-6,
                "{labels:?}, column {k}: {noise:?}"
            );
            if !labels.contains(&k) {
                assert_eq!(noise[k][k], 1.0, "unit column for class {k}");
            }
        }
    }
}
