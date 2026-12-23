use super::*;
use crate::format::v2::{
    AprV2Flags, AprV2Metadata, AprV2Reader, AprV2Writer, QuantizationMetadata, ShardingMetadata,
};

fn one_tensor(data: &[f32]) -> BTreeMap<String, (Vec<f32>, Vec<usize>)> {
    BTreeMap::from([("w".to_string(), (data.to_vec(), vec![data.len()]))])
}

/// The first weight is the share of the first model, as for every other strategy.
#[test]
fn test_slerp_first_weight_belongs_to_first_model() {
    let dir = tempdir().expect("tempdir");
    let (a, b) = (
        dir.path().join("a.safetensors"),
        dir.path().join("b.safetensors"),
    );
    create_test_model(&a, &one_tensor(&[1.0, 0.0])).expect("write a");
    create_test_model(&b, &one_tensor(&[0.0, 1.0])).expect("write b");

    for strategy in [MergeStrategy::Slerp, MergeStrategy::NuSlerp] {
        // [1.0, 0.0] => 100% first model
        let out_a = dir.path().join("out_a.safetensors");
        let opts_a = MergeOptions {
            strategy,
            weights: Some(vec![1.0, 0.0]),
            ..Default::default()
        };
        apr_merge(&[&a, &b], &out_a, opts_a).expect("merge [1,0]");
        let data_a = &load_model_tensors(&out_a).expect("load")["w"].0;
        assert!(
            (data_a[0] - 1.0).abs() < 1e-4 && data_a[1].abs() < 1e-4,
            "{strategy:?} [1,0]: {data_a:?}"
        );

        // [0.0, 1.0] => 100% second model
        let out_b = dir.path().join("out_b.safetensors");
        let opts_b = MergeOptions {
            strategy,
            weights: Some(vec![0.0, 1.0]),
            ..Default::default()
        };
        apr_merge(&[&a, &b], &out_b, opts_b).expect("merge [0,1]");
        let data_b = &load_model_tensors(&out_b).expect("load")["w"].0;
        assert!(
            data_b[0].abs() < 1e-4 && (data_b[1] - 1.0).abs() < 1e-4,
            "{strategy:?} [0,1]: {data_b:?}"
        );

        // Single weight [0.8] means [0.8, 0.2] (first model has larger share)
        let out_single = dir.path().join("out_single.safetensors");
        let opts_single = MergeOptions {
            strategy,
            weights: Some(vec![0.8]),
            ..Default::default()
        };
        apr_merge(&[&a, &b], &out_single, opts_single).expect("merge [0.8]");
        let data_single = &load_model_tensors(&out_single).expect("load")["w"].0;
        assert!(
            data_single[0] > data_single[1],
            "{strategy:?} [0.8] should favor first model: {data_single:?}"
        );
    }
}

/// A `.apr` output is an APR v2 file keeping the first model's architecture,
/// tokenizer, and valid content flags, clearing quantization/compression/sharding
/// flags, canonicalizing HF aliases, and updating tensor shapes.
#[test]
fn test_merge_to_apr_keeps_metadata_flags_and_canonicalizes_aliases() {
    #[derive(serde::Deserialize)]
    struct RealizarLikeMeta {
        #[serde(default, alias = "num_hidden_layers")]
        num_layers: Option<usize>,
        #[serde(default, alias = "hidden_dim")]
        hidden_size: Option<usize>,
        #[serde(default)]
        architecture: Option<String>,
    }

    let dir = tempdir().expect("tempdir");
    let (a, b) = (dir.path().join("a.apr"), dir.path().join("b.apr"));
    for (path, value) in [(&a, 1.0_f32), (&b, 3.0)] {
        let mut meta = AprV2Metadata {
            architecture: Some("qwen2".to_string()),
            hidden_size: Some(2),
            num_layers: Some(1),
            total_size: 9999,
            quantization: Some(QuantizationMetadata {
                quant_type: "q4_k".to_string(),
                bits: 4,
                block_size: Some(256),
                symmetric: false,
            }),
            sharding: Some(ShardingMetadata {
                shard_count: 2,
                shard_index: 0,
                total_size: 9999,
                pattern: None,
            }),
            ..Default::default()
        };
        meta.custom.insert(
            "tokenizer.vocabulary".into(),
            serde_json::json!(["<bos>", "x"]),
        );
        // Simulate import-produced HF alias keys alongside canonical typed fields.
        meta.custom
            .insert("num_hidden_layers".into(), serde_json::json!(1));
        meta.custom
            .insert("hidden_dim".into(), serde_json::json!(2));
        meta.custom.insert(
            "tensor_shapes".into(),
            serde_json::json!({"stale.tensor": [9, 9]}),
        );
        let mut writer = AprV2Writer::new(meta);
        writer.set_header_flags(AprV2Flags::from_bits(
            AprV2Flags::HAS_VOCAB
                | AprV2Flags::HAS_MODEL_CARD
                | AprV2Flags::QUANTIZED
                | AprV2Flags::LZ4_COMPRESSED
                | AprV2Flags::SHARDED,
        ));
        writer.add_f32_tensor("w", vec![2], &[value, value]);
        std::fs::write(path, writer.write().expect("serialize")).expect("write");
    }

    let out = dir.path().join("merged.apr");
    apr_merge(&[&a, &b], &out, MergeOptions::default()).expect("merge");

    let bytes = std::fs::read(&out).expect("read");
    let reader = AprV2Reader::from_bytes(&bytes).expect("an APR file");
    let flags = reader.header().flags;
    assert!(flags.is_row_major(), "LAYOUT_ROW_MAJOR must be set");
    assert!(
        flags.contains(AprV2Flags::HAS_VOCAB),
        "HAS_VOCAB must be preserved"
    );
    assert!(
        flags.contains(AprV2Flags::HAS_MODEL_CARD),
        "HAS_MODEL_CARD must be preserved"
    );
    assert!(!flags.is_quantized(), "F32 output must clear QUANTIZED");
    assert!(
        !flags.is_lz4_compressed(),
        "uncompressed output must clear LZ4_COMPRESSED"
    );
    assert!(!flags.is_sharded(), "single-file output must clear SHARDED");

    let meta = reader.metadata();
    assert_eq!(meta.architecture.as_deref(), Some("qwen2"));
    assert_eq!(meta.num_layers, Some(1));
    assert_eq!(meta.hidden_size, Some(2));
    assert_eq!(meta.param_count, 2);
    assert_eq!(meta.total_size, 0);
    assert!(meta.quantization.is_none());
    assert!(meta.sharding.is_none());
    assert!(meta.custom.contains_key("tokenizer.vocabulary"));
    assert!(!meta.custom.contains_key("num_hidden_layers"));
    assert!(!meta.custom.contains_key("hidden_dim"));
    assert_eq!(
        meta.custom.get("tensor_shapes"),
        Some(&serde_json::json!({"w": [2]}))
    );

    // Must deserialize cleanly through a realizar-style aliased struct (no duplicate keys).
    let raw_meta_json = meta.to_json().expect("serialize metadata");
    let parsed: RealizarLikeMeta =
        serde_json::from_slice(&raw_meta_json).expect("aliased metadata must deserialize");
    assert_eq!(parsed.architecture.as_deref(), Some("qwen2"));
    assert_eq!(parsed.num_layers, Some(1));
    assert_eq!(parsed.hidden_size, Some(2));

    assert_eq!(reader.get_f32_tensor("w"), Some(vec![2.0, 2.0]));
}

/// Passthrough merge into `.apr` updates `num_layers`, `model.num_layers`, and `tensor_shapes`.
#[test]
fn test_merge_passthrough_to_apr_updates_layer_count() {
    let dir = tempdir().expect("tempdir");
    let (a, b) = (dir.path().join("a.apr"), dir.path().join("b.apr"));
    for (path, val) in [(&a, 1.0_f32), (&b, 5.0)] {
        let mut meta = AprV2Metadata {
            architecture: Some("llama".to_string()),
            num_layers: Some(2),
            ..Default::default()
        };
        meta.custom
            .insert("model.num_layers".into(), serde_json::json!(2));
        meta.custom
            .insert("tokenizer.vocabulary".into(), serde_json::json!(["a"]));
        let mut writer = AprV2Writer::new(meta);
        for layer in 0..2 {
            writer.add_f32_tensor(
                format!("model.layers.{layer}.mlp.weight"),
                vec![2],
                &[val + layer as f32, val],
            );
        }
        std::fs::write(path, writer.write().expect("serialize")).expect("write");
    }

    let out = dir.path().join("stacked.apr");
    let options = MergeOptions {
        strategy: MergeStrategy::Passthrough,
        layer_ranges: Some(vec![(0, 0, 2), (1, 0, 1)]),
        ..Default::default()
    };
    apr_merge(&[&a, &b], &out, options).expect("passthrough merge");

    let bytes = std::fs::read(&out).expect("read");
    let reader = AprV2Reader::from_bytes(&bytes).expect("APR v2");
    assert_eq!(reader.metadata().num_layers, Some(3));
    assert_eq!(
        reader.metadata().custom.get("model.num_layers"),
        Some(&serde_json::json!(3))
    );
    assert_eq!(reader.tensor_names().len(), 3);
    assert_eq!(
        reader.get_f32_tensor("model.layers.2.mlp.weight"),
        Some(vec![5.0, 5.0])
    );
}

/// SafeTensors inputs carry no APR metadata, and `.gguf` is not written here:
/// both are refused and nothing is written.
#[test]
fn test_merge_refuses_output_it_cannot_write() {
    let dir = tempdir().expect("tempdir");
    let (a, b) = (
        dir.path().join("a.safetensors"),
        dir.path().join("b.safetensors"),
    );
    create_test_model(&a, &one_tensor(&[1.0, 0.0])).expect("write a");
    create_test_model(&b, &one_tensor(&[0.0, 1.0])).expect("write b");
    for name in ["out.apr", "out.gguf", "out"] {
        let out = dir.path().join(name);
        let result = apr_merge(&[&a, &b], &out, MergeOptions::default());
        assert!(result.is_err(), "{name} was accepted");
        assert!(!out.exists(), "{name} was written");
    }
}

#[test]
fn test_slerp_refuses_weights_that_are_not_two_shares() {
    let dir = tempdir().expect("tempdir");
    let a = dir.path().join("a.safetensors");
    create_test_model(&a, &one_tensor(&[1.0, 0.0])).expect("write a");
    let out = dir.path().join("out.safetensors");
    for weights in [
        vec![-1.0, -3.0],
        vec![0.0, 0.0],
        vec![0.5, 0.3, 0.2],
        vec![f32::INFINITY, 1.0],
        vec![f32::NAN, 1.0],
        vec![-0.1],
        vec![1.5],
    ] {
        let options = MergeOptions {
            strategy: MergeStrategy::Slerp,
            weights: Some(weights.clone()),
            ..Default::default()
        };
        assert!(apr_merge(&[&a, &a], &out, options).is_err(), "{weights:?}");
        assert!(!out.exists(), "{weights:?} wrote a file");
    }
}

#[test]
fn test_dare_and_della_keep_delta_scale_semantics_and_reject_invalid() {
    let dir = tempdir().expect("tempdir");
    let base = dir.path().join("base.safetensors");
    let a = dir.path().join("a.safetensors");
    let b = dir.path().join("b.safetensors");
    create_test_model(&base, &one_tensor(&[1.0, 2.0, 3.0, 4.0])).expect("base");
    create_test_model(&a, &one_tensor(&[2.0, 3.0, 4.0, 5.0])).expect("a");
    create_test_model(&b, &one_tensor(&[3.0, 4.0, 5.0, 6.0])).expect("b");

    for strategy in [MergeStrategy::Dare, MergeStrategy::Della] {
        // [0.0, 0.0] scales deltas to 0 => returns base unchanged
        let out_zero = dir.path().join(format!("{strategy:?}_zero.safetensors"));
        let opts_zero = MergeOptions {
            strategy,
            weights: Some(vec![0.0, 0.0]),
            base_model: Some(base.clone()),
            drop_rate: 0.5,
            seed: 42,
            ..Default::default()
        };
        apr_merge(&[&a, &b], &out_zero, opts_zero).expect("zero scale is valid");
        assert_eq!(
            load_model_tensors(&out_zero).expect("load")["w"].0,
            vec![1.0, 2.0, 3.0, 4.0]
        );

        // [1.0, 1.0] must NOT be normalized to [0.5, 0.5]: delta is 2x the [0.5, 0.5] delta.
        let out_half = dir.path().join(format!("{strategy:?}_half.safetensors"));
        let out_one = dir.path().join(format!("{strategy:?}_one.safetensors"));
        for (weights, out) in [(vec![0.5, 0.5], &out_half), (vec![1.0, 1.0], &out_one)] {
            let opts = MergeOptions {
                strategy,
                weights: Some(weights),
                base_model: Some(base.clone()),
                drop_rate: 0.5,
                seed: 42,
                ..Default::default()
            };
            apr_merge(&[&a, &b], out, opts).expect("scale merge");
        }
        let d_half = &load_model_tensors(&out_half).expect("load half")["w"].0;
        let d_one = &load_model_tensors(&out_one).expect("load one")["w"].0;
        let base_vals = [1.0_f32, 2.0, 3.0, 4.0];
        let mut saw_nonzero = false;
        for i in 0..4 {
            let delta_half = d_half[i] - base_vals[i];
            let delta_one = d_one[i] - base_vals[i];
            if delta_half.abs() > 1e-4 {
                saw_nonzero = true;
            }
            assert!(
                (delta_one - 2.0 * delta_half).abs() < 1e-4,
                "{strategy:?}[{i}]: [1,1] delta {delta_one} != 2 * [0.5,0.5] delta {delta_half}"
            );
        }
        assert!(
            saw_nonzero,
            "{strategy:?}: expected at least one kept delta"
        );

        // Wrong count or non-finite weights must be refused without writing a file.
        let out_bad = dir.path().join(format!("{strategy:?}_bad.safetensors"));
        for bad in [vec![0.5], vec![f32::NAN, 1.0], vec![f32::INFINITY, 1.0]] {
            let opts = MergeOptions {
                strategy,
                weights: Some(bad.clone()),
                base_model: Some(base.clone()),
                drop_rate: 0.5,
                ..Default::default()
            };
            assert!(
                apr_merge(&[&a, &b], &out_bad, opts).is_err(),
                "{strategy:?} accepted {bad:?}"
            );
            assert!(!out_bad.exists(), "{strategy:?} wrote file on {bad:?}");
        }
    }
}

#[test]
fn test_multislerp_and_sce_handle_zero_prefix_and_reject_invalid_shares() {
    let dir = tempdir().expect("tempdir");
    let a = dir.path().join("a.safetensors");
    let b = dir.path().join("b.safetensors");
    let c = dir.path().join("c.safetensors");
    create_test_model(&a, &one_tensor(&[1.0, 0.0])).expect("a");
    create_test_model(&b, &one_tensor(&[0.0, 1.0])).expect("b");
    create_test_model(&c, &one_tensor(&[3.0, 4.0])).expect("c");

    // MultiSLERP with leading zero weights [0, 0, 1] must not produce NaN (0/0).
    let out_ms = dir.path().join("ms_zero_prefix.safetensors");
    let opts_ms = MergeOptions {
        strategy: MergeStrategy::MultiSlerp,
        weights: Some(vec![0.0, 0.0, 1.0]),
        ..Default::default()
    };
    apr_merge(&[&a, &b, &c], &out_ms, opts_ms).expect("multi-slerp [0,0,1]");
    let data = &load_model_tensors(&out_ms).expect("load")["w"].0;
    assert!(
        (data[0] - 3.0).abs() < 1e-4 && (data[1] - 4.0).abs() < 1e-4,
        "expected model c [3,4], got {data:?}"
    );

    // MultiSLERP with leading zero weight [0, 0.3, 0.7] matches 2-model NuSLERP of (b, c).
    let out_ms2 = dir.path().join("ms_zero_two.safetensors");
    let out_nu = dir.path().join("nu_bc.safetensors");
    apr_merge(
        &[&a, &b, &c],
        &out_ms2,
        MergeOptions {
            strategy: MergeStrategy::MultiSlerp,
            weights: Some(vec![0.0, 0.3, 0.7]),
            ..Default::default()
        },
    )
    .expect("multi-slerp [0,0.3,0.7]");
    apr_merge(
        &[&b, &c],
        &out_nu,
        MergeOptions {
            strategy: MergeStrategy::NuSlerp,
            weights: Some(vec![0.3, 0.7]),
            ..Default::default()
        },
    )
    .expect("nuslerp [0.3,0.7]");
    let d_ms2 = &load_model_tensors(&out_ms2).expect("load ms2")["w"].0;
    let d_nu = &load_model_tensors(&out_nu).expect("load nu")["w"].0;
    for i in 0..2 {
        assert!(
            d_ms2[i].is_finite() && (d_ms2[i] - d_nu[i]).abs() < 1e-5,
            "multi-slerp [0,0.3,0.7] diverged from nuslerp [0.3,0.7]: {d_ms2:?} vs {d_nu:?}"
        );
    }

    let out_bad = dir.path().join("share_bad.safetensors");
    for strategy in [MergeStrategy::MultiSlerp, MergeStrategy::Sce] {
        for bad in [
            vec![0.5],
            vec![0.0, 0.0],
            vec![-1.0, 2.0],
            vec![f32::NAN, 1.0],
            vec![f32::INFINITY, 1.0],
        ] {
            let opts = MergeOptions {
                strategy,
                weights: Some(bad.clone()),
                ..Default::default()
            };
            assert!(
                apr_merge(&[&a, &b], &out_bad, opts).is_err(),
                "{strategy:?} accepted {bad:?}"
            );
            assert!(!out_bad.exists(), "{strategy:?} wrote file on {bad:?}");
        }
    }
}
