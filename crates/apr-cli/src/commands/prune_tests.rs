use super::*;
use aprender::format::v2::{AprV2Flags, AprV2Metadata, AprV2Reader, AprV2Writer};

fn write_three_layer_apr(path: &Path) {
    let mut meta = AprV2Metadata {
        architecture: Some("llama".to_string()),
        hidden_size: Some(4),
        num_layers: Some(3),
        ..Default::default()
    };
    meta.custom.insert(
        "tokenizer.vocabulary".into(),
        serde_json::json!(["<bos>", "x"]),
    );
    meta.custom
        .insert("num_hidden_layers".into(), serde_json::json!(3));
    meta.custom
        .insert("model.num_layers".into(), serde_json::json!(3));
    let mut writer = AprV2Writer::new(meta);
    writer.set_header_flags(AprV2Flags::from_bits(
        AprV2Flags::HAS_VOCAB | AprV2Flags::QUANTIZED,
    ));
    for layer in 0..3 {
        let name = format!("model.layers.{layer}.mlp.weight");
        writer.add_f32_tensor(name, vec![4], &[layer as f32 + 1.0, 2.0, 3.0, 4.0]);
    }
    std::fs::write(path, writer.write().expect("serialize")).expect("write");
}

fn prune_exec(input: &Path, method: &str, layers: Option<&str>, out: &Path) -> Result<()> {
    run(
        input,
        method,
        0.5,
        0.0,
        Some(out),
        layers,
        false,
        false,
        None,
        true,
    )
}

#[test]
fn methods_that_do_not_exist_are_refused_by_name() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (input, out) = (dir.path().join("m.apr"), dir.path().join("o.apr"));
    write_three_layer_apr(&input);
    for method in ["structured", "width", "wanda", "sparsegpt"] {
        for plan in [false, true] {
            let message = run(
                &input,
                method,
                0.5,
                0.0,
                Some(&out),
                None,
                false,
                plan,
                None,
                true,
            )
            .expect_err("not implemented")
            .to_string();
            assert!(
                message.contains(method),
                "{method} (plan={plan}): {message}"
            );
            assert!(!out.exists(), "{method} wrote a file");
        }
    }
}

#[test]
fn a_name_that_only_ends_in_h_is_no_layer() {
    assert!(layer_index("model.patch.0.weight").is_none());
    assert_eq!(
        layer_index("transformer.h.3.weight").map(|(_, l)| l),
        Some(3)
    );
}

#[test]
fn non_apr_files_are_refused_before_any_work() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (input, out) = (dir.path().join("m.apr"), dir.path().join("o.bin"));
    write_three_layer_apr(&input);
    assert!(prune_exec(&input, "magnitude", None, &out).is_err());
    assert!(!out.exists());

    let text = dir.path().join("m.safetensors");
    std::fs::write(&text, b"not apr").expect("write");
    let plan = run(
        &text,
        "magnitude",
        0.5,
        0.0,
        None,
        None,
        false,
        true,
        None,
        true,
    );
    assert!(plan.is_err(), "planned a run that would be refused");
}

#[test]
fn pruned_depth_model_keeps_metadata_flags_and_renumbers_layers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (input, out) = (dir.path().join("m.apr"), dir.path().join("o.apr"));
    write_three_layer_apr(&input);
    prune_exec(&input, "depth", Some("1"), &out).expect("depth prune");

    let bytes = std::fs::read(&out).expect("read");
    let reader = AprV2Reader::from_bytes(&bytes).expect("an APR v2 file");
    let flags = reader.header().flags;
    assert!(flags.is_row_major());
    assert!(flags.contains(AprV2Flags::HAS_VOCAB));
    assert!(!flags.is_quantized(), "F32 output must not carry QUANTIZED");

    let meta = reader.metadata();
    assert_eq!(meta.architecture.as_deref(), Some("llama"));
    assert!(meta.custom.contains_key("tokenizer.vocabulary"));
    assert!(!meta.custom.contains_key("num_hidden_layers"));
    assert_eq!(meta.num_layers, Some(2));
    assert_eq!(
        meta.custom.get("model.num_layers"),
        Some(&serde_json::json!(2))
    );
    assert_eq!(meta.param_count, 8);
    assert_eq!(
        meta.custom.get("tensor_shapes"),
        Some(&serde_json::json!({
            "model.layers.0.mlp.weight": [4],
            "model.layers.1.mlp.weight": [4],
        }))
    );

    // Layer 2 moves down to 1, so the layers the metadata counts exist.
    assert_eq!(
        reader.get_f32_tensor("model.layers.1.mlp.weight"),
        Some(vec![3.0, 2.0, 3.0, 4.0])
    );
    assert_eq!(reader.tensor_names().len(), 2);
}

#[test]
fn pruned_magnitude_model_keeps_metadata_and_zeroes_weights() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (input, out) = (dir.path().join("m.apr"), dir.path().join("o.apr"));
    write_three_layer_apr(&input);

    run(
        &input,
        "magnitude",
        0.5,
        0.5,
        Some(&out),
        None,
        false,
        false,
        None,
        true,
    )
    .expect("magnitude prune");

    let bytes = std::fs::read(&out).expect("read");
    let reader = AprV2Reader::from_bytes(&bytes).expect("an APR v2 file");
    assert!(reader.header().flags.contains(AprV2Flags::HAS_VOCAB));
    assert_eq!(reader.metadata().architecture.as_deref(), Some("llama"));
    assert_eq!(reader.metadata().num_layers, Some(3));
    let layer0 = reader
        .get_f32_tensor("model.layers.0.mlp.weight")
        .expect("layer 0");
    assert_eq!(layer0.iter().filter(|v| **v == 0.0).count(), 2);
}

#[test]
fn removing_layers_that_are_not_there_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (input, out) = (dir.path().join("m.apr"), dir.path().join("o.apr"));
    write_three_layer_apr(&input);
    for spec in ["7-9", "2,3", "2-1", "0-2"] {
        assert!(
            prune_exec(&input, "depth", Some(spec), &out).is_err(),
            "{spec}"
        );
        assert!(!out.exists(), "{spec} wrote a file");
        let plan = run(
            &input,
            "depth",
            0.5,
            0.0,
            None,
            Some(spec),
            false,
            true,
            None,
            true,
        );
        assert!(plan.is_err(), "plan accepted invalid layer spec {spec}");
    }
}

#[test]
fn ignored_prune_options_are_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (input, out) = (dir.path().join("m.apr"), dir.path().join("o.apr"));
    write_three_layer_apr(&input);

    // --remove-layers with magnitude does nothing -> refused
    for plan in [false, true] {
        let err = run(
            &input,
            "magnitude",
            0.5,
            0.0,
            Some(&out),
            Some("1"),
            false,
            plan,
            None,
            true,
        )
        .expect_err("--remove-layers with magnitude must be refused");
        assert!(err.to_string().contains("--remove-layers"), "{err}");
        assert!(!out.exists());
    }

    // --sparsity with depth does nothing -> refused
    for plan in [false, true] {
        let err = run(
            &input,
            "depth",
            0.5,
            0.5,
            Some(&out),
            Some("1"),
            false,
            plan,
            None,
            true,
        )
        .expect_err("--sparsity with depth must be refused");
        assert!(err.to_string().contains("--sparsity"), "{err}");
        assert!(!out.exists());
    }
}
