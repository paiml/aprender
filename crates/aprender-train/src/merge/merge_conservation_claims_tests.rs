//! Claim 165 falsification tests for `aprender-train` model merging conservation
//! (`crates/aprender-train/src/merge/ensemble/weighted.rs` and `mod.rs`).
//!
//! Binds `ProvableContracts.Claims.train_weighted_merge_conserves`,
//! `ProvableContracts.Claims.train_merge_with_base_keys`, and
//! `ProvableContracts.Claims.train_ties_extra_base_key_counterexample`.

use std::collections::{BTreeSet, HashMap};

use super::{
    dare_merge, ensemble_merge, ties_merge, DareConfig, EnsembleConfig, EnsembleStrategy, Model,
    TiesConfig,
};
use crate::autograd::Tensor;

fn multi_tensor_model(offset: f32) -> Model {
    let mut m = HashMap::new();
    m.insert("embed".to_string(), Tensor::from_vec(vec![1.0 + offset, 2.0 + offset], false));
    m.insert(
        "layer0.w".to_string(),
        Tensor::from_vec(vec![0.5 + offset, -0.5 + offset, 0.25 + offset, 0.75 + offset], false),
    );
    m.insert("layer0.b".to_string(), Tensor::from_vec(vec![0.1 + offset], false));
    m.insert(
        "head".to_string(),
        Tensor::from_vec(vec![0.2 + offset, 0.3 + offset, 0.4 + offset], false),
    );
    m
}

fn key_set(m: &Model) -> BTreeSet<String> {
    m.keys().cloned().collect()
}

fn assert_conserves_model_keys_and_lengths(label: &str, reference: &Model, merged: &Model) {
    assert_eq!(merged.len(), reference.len(), "{label}: tensor count must match reference");
    assert_eq!(key_set(merged), key_set(reference), "{label}: tensor names must match reference");
    for (k, ref_t) in reference {
        let out_t = merged.get(k).expect("reference key must exist in merged model");
        assert_eq!(out_t.len(), ref_t.len(), "{label}: length mismatch for tensor '{k}'");
    }
}

#[test]
fn test_weighted_average_slerp_hierarchical_conserve_reference_keys() {
    let m1 = multi_tensor_model(0.0);
    let m2 = multi_tensor_model(1.0);
    let m3 = multi_tensor_model(2.0);
    let models = vec![m1.clone(), m2, m3];

    let uniform = ensemble_merge(&models, &EnsembleConfig::uniform_average())
        .expect("uniform average must succeed");
    assert_conserves_model_keys_and_lengths("WeightedAverage(uniform)", &m1, &uniform);

    let weighted = ensemble_merge(&models, &EnsembleConfig::weighted_average(vec![0.2, 0.3, 0.5]))
        .expect("weighted average must succeed");
    assert_conserves_model_keys_and_lengths("WeightedAverage(explicit)", &m1, &weighted);

    let slerp = ensemble_merge(&models, &EnsembleConfig::iterative_slerp(0.5))
        .expect("iterative slerp must succeed");
    assert_conserves_model_keys_and_lengths("IterativeSlerp", &m1, &slerp);

    let hier = ensemble_merge(
        &models,
        &EnsembleConfig::hierarchical(EnsembleStrategy::WeightedAverage {
            weights: vec![0.5, 0.5],
        }),
    )
    .expect("hierarchical merge must succeed");
    assert_conserves_model_keys_and_lengths("Hierarchical(WeightedAverage)", &m1, &hier);
}

#[test]
fn test_ties_and_dare_conserve_keys_when_base_matches_models() {
    let base = multi_tensor_model(0.0);
    let m1 = multi_tensor_model(1.0);
    let m2 = multi_tensor_model(2.0);
    let models = vec![m1.clone(), m2];

    let ties = ties_merge(&models, &base, &TiesConfig::new(0.5).expect("valid density"))
        .expect("ties_merge must succeed");
    assert_conserves_model_keys_and_lengths("TIES(matching base)", &m1, &ties);

    let dare =
        dare_merge(&models, &base, &DareConfig::new(0.5).expect("valid drop_prob").with_seed(42))
            .expect("dare_merge must succeed");
    assert_conserves_model_keys_and_lengths("DARE(matching base)", &m1, &dare);
}

/// Witnesses three Claim 165 code faults in `crates/aprender-train/src/merge/`:
/// 1. `weighted_average_merge` silently drops extra keys present in `models[1]`.
/// 2. `normalize_weights` accepts `f32::NAN` weights (`NAN <= 0.0` is false).
/// 3. `ties_merge` / `dare_merge` follow `base`'s keys via `merge_with_base`, so
///    an extra key in `base` yields `merged.len() > models[0].len()`.
#[test]
fn test_code_faults_witnessed_extra_keys_and_nan_weight() {
    // Fault 1: extra key in models[1] is silently dropped by weighted_average_merge.
    let mut m0 = HashMap::new();
    m0.insert("w".to_string(), Tensor::from_vec(vec![1.0], false));
    let mut m1 = HashMap::new();
    m1.insert("w".to_string(), Tensor::from_vec(vec![3.0], false));
    m1.insert("extra".to_string(), Tensor::from_vec(vec![9.0], false));

    let out_extra = ensemble_merge(&[m0.clone(), m1], &EnsembleConfig::uniform_average())
        .expect("current code accepts mismatched extra key in models[1]");
    assert_eq!(out_extra.len(), 1);
    assert!(!out_extra.contains_key("extra"));

    // Fault 2: NaN weight passes `sum <= 0.0` and poisons output with NaN.
    let out_nan = ensemble_merge(
        &[m0.clone(), m0.clone()],
        &EnsembleConfig::weighted_average(vec![f32::NAN, 1.0]),
    )
    .expect("current code accepts NaN weight");
    assert!(out_nan["w"].data()[0].is_nan());

    // Fault 3: TIES/DARE with extra tensor in `base` emit base.len() != models[0].len().
    let mut base = HashMap::new();
    base.insert("w".to_string(), Tensor::from_vec(vec![0.0], false));
    base.insert("b".to_string(), Tensor::from_vec(vec![2.0], false));
    let mut m_a = HashMap::new();
    m_a.insert("w".to_string(), Tensor::from_vec(vec![1.0], false));
    let mut m_b = HashMap::new();
    m_b.insert("w".to_string(), Tensor::from_vec(vec![3.0], false));

    let ties_out = ties_merge(&[m_a.clone(), m_b.clone()], &base, &TiesConfig::default())
        .expect("current code succeeds with extra key in base");
    assert_eq!(ties_out.len(), 2);
    assert_ne!(ties_out.len(), m_a.len());
    assert!(ties_out.contains_key("b"));

    let dare_out = dare_merge(
        &[m_a.clone(), m_b],
        &base,
        &DareConfig::new(0.5).expect("valid drop_prob").with_seed(42),
    )
    .expect("current code succeeds with extra key in base");
    assert_eq!(dare_out.len(), 2);
    assert_ne!(dare_out.len(), m_a.len());
    assert!(dare_out.contains_key("b"));
}
