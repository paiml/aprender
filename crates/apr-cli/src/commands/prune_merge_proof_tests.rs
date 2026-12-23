//! Proof-backed falsification tests for `apr prune` commands.
//!
//! Each test calls `commands::prune::run` on tiny APR v2 fixtures and backs a
//! theorem in `ProvableContracts.Theorems.Models.PruneMerge`.

use super::prune;
use aprender::format::converter::load_model_tensors;
use aprender::format::v2::{AprV2Metadata, AprV2Writer};
use std::path::Path;
use tempfile::tempdir;

fn write_apr(path: &Path, num_layers: usize, tensors: &[(&str, &[f32], &[usize])]) {
    let mut meta = AprV2Metadata {
        architecture: Some("llama".to_string()),
        hidden_size: Some(4),
        num_layers: Some(num_layers),
        ..Default::default()
    };
    meta.custom.insert(
        "tokenizer.vocabulary".to_string(),
        serde_json::json!(["<bos>", "x"]),
    );
    let mut writer = AprV2Writer::new(meta);
    for &(name, data, shape) in tensors {
        writer.add_f32_tensor(name, shape.to_vec(), data);
    }
    std::fs::write(path, writer.write().expect("serialize apr")).expect("write apr");
}

#[test]
fn magnitude_prune_exact_zeros_on_ties_and_edges() {
    let dir = tempdir().expect("tempdir");

    // Equal magnitudes: [2, 2, 2, 2] at s = 0.5 must zero exactly 2 entries.
    let eq_in = dir.path().join("eq.apr");
    let eq_out = dir.path().join("eq_out.apr");
    write_apr(
        &eq_in,
        1,
        &[("model.layers.0.mlp.weight", &[2.0, 2.0, 2.0, 2.0], &[4])],
    );
    prune::run(
        &eq_in,
        "magnitude",
        0.5,
        0.5,
        Some(&eq_out),
        None,
        false,
        false,
        None,
        true,
    )
    .expect("magnitude prune on equal weights");
    let eq_tensors = load_model_tensors(&eq_out).expect("load pruned eq");
    let eq_keys: Vec<&str> = eq_tensors.keys().map(String::as_str).collect();
    assert_eq!(eq_keys, vec!["model.layers.0.mlp.weight"]);
    let eq_vals = &eq_tensors["model.layers.0.mlp.weight"].0;
    let eq_zeros = eq_vals.iter().filter(|v| v.abs() < 1e-12).count();
    assert_eq!(
        eq_zeros, 2,
        "50% magnitude prune of [2,2,2,2] must zero 2 entries, got {eq_vals:?}"
    );

    // s = 1.0 on [1, 2, 3, 4] must zero all 4 entries.
    let full_in = dir.path().join("full.apr");
    let full_out = dir.path().join("full_out.apr");
    write_apr(
        &full_in,
        1,
        &[("model.layers.0.mlp.weight", &[1.0, 2.0, 3.0, 4.0], &[4])],
    );
    prune::run(
        &full_in,
        "magnitude",
        0.5,
        1.0,
        Some(&full_out),
        None,
        false,
        false,
        None,
        true,
    )
    .expect("magnitude prune at s=1.0");
    let full_vals =
        &load_model_tensors(&full_out).expect("load pruned full")["model.layers.0.mlp.weight"].0;
    let full_zeros = full_vals.iter().filter(|v| v.abs() < 1e-12).count();
    assert_eq!(
        full_zeros, 4,
        "100% magnitude prune must zero all 4 entries, got {full_vals:?}"
    );
}

#[test]
fn cli_prune_refuses_unimplemented_methods() {
    let dir = tempdir().expect("tempdir");
    let input = dir.path().join("m.apr");
    let out = dir.path().join("o.apr");
    write_apr(
        &input,
        1,
        &[(
            "model.layers.0.mlp.weight",
            &[1.0, 10.0, 10.0, 1.0],
            &[2, 2],
        )],
    );

    for method in ["structured", "width", "wanda", "sparsegpt"] {
        let res = prune::run(
            &input,
            method,
            0.5,
            0.0,
            Some(&out),
            None,
            false,
            false,
            None,
            true,
        );
        assert!(res.is_err(), "method '{method}' must be refused");
        assert!(!out.exists(), "refused method '{method}' wrote output");
    }
}

#[test]
fn depth_prune_removes_named_layers_renumbers_and_refuses_absent() {
    let dir = tempdir().expect("tempdir");
    let input = dir.path().join("m.apr");
    let out = dir.path().join("o.apr");
    write_apr(
        &input,
        3,
        &[
            ("model.embed_tokens.weight", &[9.0, 9.0], &[2]),
            ("model.layers.0.mlp.weight", &[1.0, 0.0, 0.0, 0.0], &[4]),
            ("model.layers.1.mlp.weight", &[2.0, 0.0, 0.0, 0.0], &[4]),
            ("model.layers.2.mlp.weight", &[3.0, 0.0, 0.0, 0.0], &[4]),
        ],
    );

    prune::run(
        &input,
        "depth",
        0.5,
        0.0,
        Some(&out),
        Some("1"),
        false,
        false,
        None,
        true,
    )
    .expect("depth prune layer 1");
    let pruned = load_model_tensors(&out).expect("load depth pruned");
    let keys: Vec<&str> = pruned.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        vec![
            "model.embed_tokens.weight",
            "model.layers.0.mlp.weight",
            "model.layers.1.mlp.weight",
        ],
        "non-layer and surviving layers must appear once and renumber without gap"
    );
    assert!((pruned["model.embed_tokens.weight"].0[0] - 9.0).abs() < 1e-6);
    assert!((pruned["model.layers.0.mlp.weight"].0[0] - 1.0).abs() < 1e-6);
    assert!((pruned["model.layers.1.mlp.weight"].0[0] - 3.0).abs() < 1e-6);

    // Absent layers and removing all layers must be refused
    for bad in ["7-9", "0-2"] {
        let bad_out = dir.path().join(format!("bad_{bad}.apr"));
        let res = prune::run(
            &input,
            "depth",
            0.5,
            0.0,
            Some(&bad_out),
            Some(bad),
            false,
            false,
            None,
            true,
        );
        assert!(res.is_err(), "invalid layer spec '{bad}' must be refused");
    }
}
