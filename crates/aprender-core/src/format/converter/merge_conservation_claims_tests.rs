//! Claim 116 falsification tests for `aprender-core` model merging conservation
//! (`crates/aprender-core/src/format/converter/{merge,ties_merge,advanced_merge}.rs`).
//!
//! Binds `ProvableContracts.Claims.core_merge_conserves`,
//! `ProvableContracts.Claims.compat_keys_perm`, and
//! `ProvableContracts.Claims.core_merge_preserves_shapes`.

use std::collections::BTreeMap;

use super::*;
use crate::serialization::safetensors::save_safetensors;
use tempfile::tempdir;

fn sample_model(offset: f32) -> BTreeMap<String, (Vec<f32>, Vec<usize>)> {
    let mut m = BTreeMap::new();
    m.insert(
        "embed.weight".to_string(),
        (vec![0.1 + offset, 0.2 + offset, 0.3 + offset, 0.4 + offset], vec![2, 2]),
    );
    m.insert(
        "layers.0.attn.weight".to_string(),
        (vec![1.0 + offset, -0.5 + offset, 0.25 + offset, 0.75 + offset], vec![2, 2]),
    );
    m.insert(
        "layers.0.mlp.bias".to_string(),
        (vec![0.05 + offset, -0.05 + offset], vec![2]),
    );
    m.insert(
        "lm_head.weight".to_string(),
        (vec![0.5 + offset, 0.6 + offset, 0.7 + offset], vec![3]),
    );
    m
}

fn assert_conserves_reference(
    label: &str,
    reference: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    merged: &BTreeMap<String, (Vec<f32>, Vec<usize>)>,
) {
    assert_eq!(
        merged.len(),
        reference.len(),
        "{label}: tensor count must match reference"
    );
    let ref_keys: Vec<&String> = reference.keys().collect();
    let out_keys: Vec<&String> = merged.keys().collect();
    assert_eq!(out_keys, ref_keys, "{label}: tensor names must match reference");
    for (name, (_, ref_shape)) in reference {
        let (out_data, out_shape) = merged
            .get(name)
            .expect("reference tensor must exist in merged output");
        assert_eq!(
            out_shape, ref_shape,
            "{label}: tensor '{name}' shape must match reference"
        );
        let expected_len: usize = ref_shape.iter().product();
        assert_eq!(
            out_data.len(),
            expected_len,
            "{label}: tensor '{name}' element count must match shape"
        );
    }
}

#[test]
fn test_all_eleven_non_passthrough_strategies_conserve_reference_tensors() {
    let base = sample_model(0.0);
    let m1 = sample_model(0.5);
    let m2 = sample_model(1.5);
    let m3 = sample_model(2.5);
    let models = vec![m1.clone(), m2.clone(), m3.clone()];

    verify_tensor_compatibility(&models)
        .expect("identical-architecture models must pass compatibility check");

    // 1 & 2. Average and Weighted (`merge_tensors`)
    let avg = merge_tensors(&models, &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]);
    assert_conserves_reference("Average", &m1, &avg);

    let weighted = merge_tensors(&models, &[0.2, 0.3, 0.5]);
    assert_conserves_reference("Weighted", &m1, &weighted);

    // 3. SLERP
    let slerp = slerp_tensors(&m1, &m2, 0.5);
    assert_conserves_reference("Slerp", &m1, &slerp);

    // 4. NuSLERP
    let nuslerp = nuslerp_tensors(&m1, &m2, 0.5);
    assert_conserves_reference("NuSlerp", &m1, &nuslerp);

    // 5. MultiSLERP
    let multislerp = multi_slerp_tensors(&models, &[0.2, 0.3, 0.5]);
    assert_conserves_reference("MultiSlerp", &m1, &multislerp);

    // 6. TIES
    let ties = ties_merge(&base, &models, 0.5);
    assert_conserves_reference("Ties", &m1, &ties);

    // 7. DARE
    let dare = dare_merge(&base, &models, 0.5, 42, None);
    assert_conserves_reference("Dare", &m1, &dare);

    // 8. TaskArithmetic
    let ta = task_arithmetic_merge(&base, &models, &[1.0, 1.0, 1.0]);
    assert_conserves_reference("TaskArithmetic", &m1, &ta);

    // 9. DELLA
    let della = della_merge(&base, &models, 0.5, 42, None);
    assert_conserves_reference("Della", &m1, &della);

    // 10. Breadcrumbs
    let bc = breadcrumbs_merge(&base, &models, &[1.0, 1.0, 1.0], 3.0);
    assert_conserves_reference("Breadcrumbs", &m1, &bc);

    // 11. SCE
    let sce = sce_merge(&models, &[0.2, 0.3, 0.5]);
    assert_conserves_reference("Sce", &m1, &sce);
}

#[test]
fn test_verify_tensor_compatibility_rejects_extra_tensor_in_second_model() {
    let m1 = sample_model(0.5);
    let mut m2 = sample_model(1.5);
    m2.insert("extra.weight".to_string(), (vec![1.0], vec![1]));

    let res = verify_tensor_compatibility(&[m1, m2]);
    assert!(
        res.is_err(),
        "verify_tensor_compatibility must reject model with extra tensor"
    );
}

#[test]
fn test_apr_merge_end_to_end_conserves_tensor_count_and_names() {
    let dir = tempdir().expect("tempdir must succeed");
    let p_base = dir.path().join("base.safetensors");
    let p1 = dir.path().join("m1.safetensors");
    let p2 = dir.path().join("m2.safetensors");

    let base = sample_model(0.0);
    let m1 = sample_model(0.5);
    let m2 = sample_model(1.5);
    save_safetensors(&p_base, &base).expect("save base");
    save_safetensors(&p1, &m1).expect("save m1");
    save_safetensors(&p2, &m2).expect("save m2");

    let configs = [
        ("avg.safetensors", MergeOptions::default()),
        (
            "weighted.safetensors",
            MergeOptions {
                strategy: MergeStrategy::Weighted,
                weights: Some(vec![0.4, 0.6]),
                ..Default::default()
            },
        ),
        (
            "slerp.safetensors",
            MergeOptions {
                strategy: MergeStrategy::Slerp,
                weights: Some(vec![0.5]),
                ..Default::default()
            },
        ),
        (
            "ties.safetensors",
            MergeOptions {
                strategy: MergeStrategy::Ties,
                base_model: Some(p_base.clone()),
                density: 0.5,
                ..Default::default()
            },
        ),
        (
            "dare.safetensors",
            MergeOptions {
                strategy: MergeStrategy::Dare,
                base_model: Some(p_base),
                drop_rate: 0.5,
                seed: 42,
                ..Default::default()
            },
        ),
    ];

    for (out_name, opts) in configs {
        let out_path = dir.path().join(out_name);
        let report = apr_merge(&[&p1, &p2], &out_path, opts)
            .expect("apr_merge must succeed for compatible models");
        assert_eq!(report.tensor_count, m1.len(), "{out_name}: report count");
        let reloaded = load_model_tensors(&out_path).expect("reload merged model");
        assert_conserves_reference(out_name, &m1, &reloaded);
    }
}

#[test]
fn test_passthrough_frankenmerge_changes_tensor_count() {
    let mut m1 = BTreeMap::new();
    m1.insert("embed.weight".to_string(), (vec![1.0, 2.0], vec![2]));
    m1.insert("layers.0.w".to_string(), (vec![3.0], vec![1]));
    m1.insert("layers.1.w".to_string(), (vec![4.0], vec![1]));
    let m2 = m1.clone();

    let stacked = passthrough_merge(&[m1.clone(), m2.clone()], &[(0, 0, 2), (1, 0, 2)]);
    assert_eq!(stacked.len(), 5, "stacking 2+2 layers plus embed yields 5 tensors");
    assert_ne!(stacked.len(), m1.len(), "passthrough intentionally changes count");

    let trimmed = passthrough_merge(&[m1.clone(), m2], &[(0, 0, 1)]);
    assert_eq!(trimmed.len(), 2, "keeping 1 layer plus embed yields 2 tensors");
    assert_ne!(trimmed.len(), m1.len());
}
