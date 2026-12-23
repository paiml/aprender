//! Which tensors `weighted_average_merge` returns, compared with the Lean theorems in
//! `ProvableContracts/Theorems/Claims/DataAndCommands.lean`
//! (contracts/apr-model-lifecycle-v1.yaml, `ensemble_weighted_average_tensors`).

use crate::autograd::Tensor;
use crate::merge::ensemble::{ensemble_merge, EnsembleConfig, Model};
use crate::merge::MergeError;

/// A model with the given tensors, by name and length.
fn model(tensors: &[(&str, usize)], value: f32) -> Model {
    tensors
        .iter()
        .map(|&(name, len)| (name.to_string(), Tensor::from_vec(vec![value; len], false)))
        .collect()
}

/// Names with lengths, sorted.
fn names_and_lengths(model: &Model) -> Vec<(String, usize)> {
    let mut out: Vec<_> = model.iter().map(|(name, t)| (name.clone(), t.len())).collect();
    out.sort();
    out
}

fn average(models: &[Model]) -> Result<Model, MergeError> {
    ensemble_merge(models, &EnsembleConfig::uniform_average())
}

const TENSORS: [(&str, usize); 3] = [("embed", 8), ("w", 6), ("bias", 1)];

#[test]
fn weighted_average_keeps_exactly_the_tensors_of_the_models() {
    for count in 2..=4 {
        let models: Vec<Model> = (0..count).map(|k| model(&TENSORS, k as f32)).collect();
        let merged = average(&models).expect("merge");
        for m in &models {
            assert_eq!(names_and_lengths(&merged), names_and_lengths(m), "{count} models");
        }
    }
}

/// The result has the tensors of the first model, whatever the others have besides. So a tensor
/// that only a later model has is lost without an error. When the function refuses such models,
/// as `apr merge` does, this test and the row AML-CON-007 change.
#[test]
fn weighted_average_keeps_the_tensors_of_the_first_model_only() {
    let first = model(&[("w", 1)], 1.0);
    let second = model(&[("w", 1), ("bias", 1)], 1.0);
    let merged = average(&[first.clone(), second.clone()]).expect("merge");
    assert_eq!(names_and_lengths(&merged), names_and_lengths(&first));

    // The other way round the missing tensor is noticed.
    assert!(matches!(average(&[second, first]), Err(MergeError::IncompatibleArchitectures(_))));
}

#[test]
fn weighted_average_refuses_a_tensor_of_another_length() {
    let models = [model(&TENSORS, 1.0), model(&[("embed", 8), ("w", 5), ("bias", 1)], 1.0)];
    assert!(matches!(average(&models), Err(MergeError::ShapeMismatch(_))));
}
