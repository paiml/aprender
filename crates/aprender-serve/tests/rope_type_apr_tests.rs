#![allow(clippy::expect_used, clippy::panic)]

use apr_format::rope::{NEOX_ARCHITECTURES, ROPE_TYPE_NEOX, ROPE_TYPE_NORM};
use apr_format::v2::{AprV2Metadata, AprV2Reader, AprV2Writer};
use realizar::apr::{AprV2Model, MappedAprModel};
use realizar::apr_transformer::{
    AprKVCache, AprTransformer, AprTransformerConfig, QuantizedAprLayerQ4, QuantizedAprTensorQ4,
    QuantizedAprTransformerQ4,
};
use realizar::convert::{GgufToAprConverter, GgufToAprQ4KConverter};
use realizar::gguf::{
    infer_rope_type, ArchConstraints, GGUFConfig, GGUFModel, ValidatedModelConfig,
};
use std::collections::HashMap;
use tempfile::TempDir;

fn det_weights(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut vals: Vec<f32> = (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0 * scale
        })
        .collect();
    let mean = vals.iter().sum::<f32>() / (len as f32);
    for v in &mut vals {
        *v -= mean;
    }
    vals
}

fn det_norms(len: usize, seed: u64) -> Vec<f32> {
    det_weights(len, seed, 0.15)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "logit length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn build_tiny_apr_v2_with_metadata(metadata: AprV2Metadata) -> Vec<u8> {
    let vocab = 16usize;
    let hidden = 16usize;
    let num_layers = 2usize;
    let inter = 32usize;

    let mut writer = AprV2Writer::new(metadata);
    writer.add_f32_tensor(
        "model.embed_tokens.weight",
        vec![vocab, hidden],
        &det_weights(vocab * hidden, 1, 0.2),
    );
    for l in 0..num_layers {
        let s = (l as u64 + 1) * 100;
        writer.add_f32_tensor(
            format!("model.layers.{l}.input_layernorm.weight"),
            vec![hidden],
            &det_norms(hidden, s + 1),
        );
        writer.add_f32_tensor(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            vec![hidden, hidden],
            &det_weights(hidden * hidden, s + 2, 0.2),
        );
        writer.add_f32_tensor(
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            vec![hidden, hidden],
            &det_weights(hidden * hidden, s + 3, 0.2),
        );
        writer.add_f32_tensor(
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            vec![hidden, hidden],
            &det_weights(hidden * hidden, s + 4, 0.2),
        );
        writer.add_f32_tensor(
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            vec![hidden, hidden],
            &det_weights(hidden * hidden, s + 5, 0.2),
        );
        writer.add_f32_tensor(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            vec![hidden],
            &det_norms(hidden, s + 6),
        );
        writer.add_f32_tensor(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            vec![inter, hidden],
            &det_weights(inter * hidden, s + 7, 0.2),
        );
        writer.add_f32_tensor(
            format!("model.layers.{l}.mlp.up_proj.weight"),
            vec![inter, hidden],
            &det_weights(inter * hidden, s + 8, 0.2),
        );
        writer.add_f32_tensor(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            vec![hidden, inter],
            &det_weights(hidden * inter, s + 9, 0.2),
        );
    }
    writer.add_f32_tensor("model.norm.weight", vec![hidden], &det_norms(hidden, 900));
    writer.add_f32_tensor(
        "lm_head.weight",
        vec![vocab, hidden],
        &det_weights(vocab * hidden, 901, 0.2),
    );
    writer.write().expect("write tiny apr v2")
}

fn build_tiny_apr_v2(arch: &str, rope_type: Option<u32>) -> Vec<u8> {
    let metadata = AprV2Metadata {
        model_type: "transformer_lm".to_string(),
        architecture: Some(arch.to_string()),
        hidden_size: Some(16),
        num_layers: Some(2),
        num_heads: Some(2),
        num_kv_heads: Some(2),
        vocab_size: Some(16),
        intermediate_size: Some(32),
        max_position_embeddings: Some(64),
        rope_theta: Some(10_000.0),
        rope_type,
        rms_norm_eps: Some(1e-6),
        ..Default::default()
    };
    build_tiny_apr_v2_with_metadata(metadata)
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_minimal_gguf(arch: &str, rope_scaling: Option<&str>) -> Vec<u8> {
    let mut kvs: Vec<(String, u32, Vec<u8>)> = vec![
        ("general.architecture".to_string(), 8, {
            let mut v = Vec::new();
            push_gguf_str(&mut v, arch);
            v
        }),
        (
            format!("{arch}.embedding_length"),
            4,
            8u32.to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.block_count"),
            4,
            1u32.to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.attention.head_count"),
            4,
            2u32.to_le_bytes().to_vec(),
        ),
    ];
    if let Some(scaling) = rope_scaling {
        let mut v = Vec::new();
        push_gguf_str(&mut v, scaling);
        kvs.push((format!("{arch}.rope.scaling.type"), 8, v));
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes()); // kv_count

    for (k, vtype, vbytes) in &kvs {
        push_gguf_str(&mut buf, k);
        buf.extend_from_slice(&vtype.to_le_bytes());
        buf.extend_from_slice(vbytes);
    }

    // 1 F32 tensor: test.weight [4]
    push_gguf_str(&mut buf, "test.weight");
    buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims = 1
    buf.extend_from_slice(&4u64.to_le_bytes()); // dim[0] = 4
    buf.extend_from_slice(&0u32.to_le_bytes()); // GGML F32 = 0
    buf.extend_from_slice(&0u64.to_le_bytes()); // offset = 0

    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad, 0);
    for val in [0.1f32, -0.2, 0.3, -0.4] {
        buf.extend_from_slice(&val.to_le_bytes());
    }
    let tail_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + tail_pad, 0);
    buf
}

fn assert_refuses_rope_value(err: &dyn std::fmt::Display, bad: u32, path_name: &str) {
    let msg = err.to_string();
    assert!(
        msg.contains("rope_type") && msg.contains(&bad.to_string()),
        "{path_name}: error must name 'rope_type' and value {bad}, got: {msg}"
    );
}

#[test]
fn q4k_converter_matches_loader_for_all_neox_llama_mistral_and_unknown() {
    let dir = TempDir::new().expect("tempdir");

    for (arch, expected) in NEOX_ARCHITECTURES
        .iter()
        .map(|&a| (a, ROPE_TYPE_NEOX))
        .chain([("llama", ROPE_TYPE_NORM), ("mistral", ROPE_TYPE_NORM)])
    {
        let gguf_path = dir.path().join(format!("{arch}.gguf"));
        let apr_path = dir.path().join(format!("{arch}.apr"));
        std::fs::write(&gguf_path, build_minimal_gguf(arch, None)).expect("write gguf");

        GgufToAprQ4KConverter::convert(&gguf_path, &apr_path).expect("convert gguf to apr");
        let apr_bytes = std::fs::read(&apr_path).expect("read apr");
        let reader = AprV2Reader::from_bytes(&apr_bytes).expect("read apr metadata");
        assert_eq!(
            reader.metadata().rope_type,
            Some(expected),
            "GgufToAprQ4KConverter rope_type mismatch for '{arch}'"
        );
        assert_eq!(
            infer_rope_type(arch),
            expected,
            "loader infer_rope_type mismatch for '{arch}'"
        );
    }

    // GGUF rope.scaling.type = "none" or "linear" MUST NOT downgrade NEOX architectures to 0.
    for arch in ["gemma2", "falcon", "starcoder2", "phi", "qwen2"] {
        for scaling in ["none", "linear"] {
            let gguf_path = dir.path().join(format!("{arch}_{scaling}.gguf"));
            let apr_path = dir.path().join(format!("{arch}_{scaling}.apr"));
            std::fs::write(&gguf_path, build_minimal_gguf(arch, Some(scaling)))
                .expect("write gguf");
            GgufToAprQ4KConverter::convert(&gguf_path, &apr_path).expect("convert gguf");
            let apr_bytes = std::fs::read(&apr_path).expect("read apr");
            let reader = AprV2Reader::from_bytes(&apr_bytes).expect("parse apr");
            assert_eq!(
                reader.metadata().rope_type,
                Some(ROPE_TYPE_NEOX),
                "NEOX arch '{arch}' with rope.scaling.type='{scaling}' must keep rope_type=2"
            );
        }
    }

    // Unknown architecture must omit "rope_type" from metadata so the loader decides.
    let unk_gguf = dir.path().join("custom_unknown_arch.gguf");
    let unk_apr = dir.path().join("custom_unknown_arch.apr");
    std::fs::write(&unk_gguf, build_minimal_gguf("custom_unknown_arch", None))
        .expect("write unknown gguf");
    GgufToAprQ4KConverter::convert(&unk_gguf, &unk_apr).expect("convert unknown gguf");
    let unk_bytes = std::fs::read(&unk_apr).expect("read unknown apr");
    let unk_reader = AprV2Reader::from_bytes(&unk_bytes).expect("parse unknown apr");
    assert_eq!(unk_reader.metadata().rope_type, None);
    let header = unk_reader.header();
    let start = header.metadata_offset as usize;
    let end = start + header.metadata_size as usize;
    let raw_meta: serde_json::Value =
        serde_json::from_slice(&unk_bytes[start..end]).expect("parse raw json");
    assert!(
        raw_meta.get("rope_type").is_none(),
        "unknown arch must omit 'rope_type' key, got: {raw_meta}"
    );
}

#[test]
fn invalid_rope_type_7_and_1_refused_across_all_apr_loaders_and_forward_paths() {
    let dir = TempDir::new().expect("tempdir");

    for bad in [1u32, 7] {
        let apr_bytes = build_tiny_apr_v2("llama", Some(bad));
        let apr_path = dir.path().join(format!("bad_rope_{bad}.apr"));
        std::fs::write(&apr_path, &apr_bytes).expect("write bad apr");

        let e = AprV2Model::from_bytes(apr_bytes.clone())
            .expect_err("AprV2Model::from_bytes must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "AprV2Model::from_bytes");

        let e = AprV2Model::load(&apr_path)
            .expect_err("AprV2Model::load must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "AprV2Model::load");

        let e = MappedAprModel::from_path(&apr_path)
            .expect_err("MappedAprModel::from_path must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "MappedAprModel::from_path");

        let e = AprTransformer::from_apr_bytes(&apr_bytes)
            .expect_err("AprTransformer::from_apr_bytes must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "AprTransformer::from_apr_bytes");

        let e = AprTransformer::from_apr_file(&apr_path)
            .expect_err("AprTransformer::from_apr_file must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "AprTransformer::from_apr_file");

        // GgufToAprConverter::from_apr_bytes
        let bad_cfg = AprTransformerConfig {
            architecture: "llama".to_string(),
            hidden_dim: 16,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            vocab_size: 16,
            intermediate_dim: 32,
            context_length: 64,
            rope_theta: 10_000.0,
            eps: 1e-6,
            rope_type: Some(bad),
            ..Default::default()
        };
        let bad_transformer = AprTransformer::new(bad_cfg.clone());
        let conv_bytes =
            GgufToAprConverter::to_apr_bytes(&bad_transformer).expect("serialize converter bytes");
        let e = GgufToAprConverter::from_apr_bytes(&conv_bytes)
            .expect_err("GgufToAprConverter::from_apr_bytes must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "GgufToAprConverter::from_apr_bytes");

        // ValidatedModelConfig::validate
        let gguf_cfg = GGUFConfig {
            architecture: "llama".to_string(),
            constraints: ArchConstraints::from_architecture("llama"),
            hidden_dim: 16,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            vocab_size: 16,
            intermediate_dim: 32,
            context_length: 64,
            rope_theta: 10_000.0,
            eps: 1e-6,
            rope_type: bad,
            explicit_head_dim: None,
            query_pre_attn_scalar: None,
            bos_token_id: None,
            eos_token_id: None,
        };
        let e = ValidatedModelConfig::validate(gguf_cfg)
            .expect_err("ValidatedModelConfig::validate must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "ValidatedModelConfig::validate");

        // Direct forward paths on AprTransformer
        let e = bad_transformer
            .forward(&[1, 2])
            .expect_err("AprTransformer::forward must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "AprTransformer::forward");

        let mut kv_cache = AprKVCache::new(&bad_cfg);
        let e = bad_transformer
            .forward_with_cache(1, &mut kv_cache, 0)
            .expect_err("AprTransformer::forward_with_cache must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "AprTransformer::forward_with_cache");

        let e = bad_transformer
            .forward_traced(&[1, 2])
            .expect_err("AprTransformer::forward_traced must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "AprTransformer::forward_traced");

        // Direct forward paths on QuantizedAprTransformerQ4
        let q4 = QuantizedAprTransformerQ4 {
            config: bad_cfg.clone(),
            token_embedding: vec![0.0; 16 * 16],
            layers: Vec::new(),
            output_norm_weight: vec![1.0; 16],
            lm_head_weight: QuantizedAprTensorQ4::zeros(16, 16),
        };
        let e = q4
            .forward(&[1, 2])
            .expect_err("QuantizedAprTransformerQ4::forward must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "QuantizedAprTransformerQ4::forward");

        let mut scratch = q4.create_scratch();
        let e = q4
            .forward_single_with_scratch(1, &mut scratch)
            .expect_err("QuantizedAprTransformerQ4::forward_single_with_scratch must refuse");
        assert_refuses_rope_value(
            &e,
            bad,
            "QuantizedAprTransformerQ4::forward_single_with_scratch",
        );

        let mut q4_cache = q4.create_kv_cache();
        let e = q4
            .forward_with_cache(&[1, 2], &mut q4_cache)
            .expect_err("QuantizedAprTransformerQ4::forward_with_cache must refuse");
        assert_refuses_rope_value(&e, bad, "QuantizedAprTransformerQ4::forward_with_cache");

        // Hand-built configs passed to validator and GPU adapters must also refuse
        let e = realizar::ValidatedAprTransformer::validate(bad_transformer.clone())
            .expect_err("ValidatedAprTransformer::validate must refuse invalid rope_type");
        assert_refuses_rope_value(&e, bad, "ValidatedAprTransformer::validate");

        #[cfg(feature = "gpu")]
        {
            use realizar::gpu::adapters::{AprF32ToGpuAdapter, AprToGpuAdapter};
            match AprF32ToGpuAdapter::to_gpu_model(&bad_transformer) {
                Ok(_) => {
                    panic!("AprF32ToGpuAdapter::to_gpu_model must refuse invalid rope_type {bad}")
                },
                Err(e) => assert_refuses_rope_value(&e, bad, "AprF32ToGpuAdapter::to_gpu_model"),
            }

            match AprToGpuAdapter::to_gpu_model(&q4) {
                Ok(_) => {
                    panic!("AprToGpuAdapter::to_gpu_model must refuse invalid rope_type {bad}")
                },
                Err(e) => assert_refuses_rope_value(&e, bad, "AprToGpuAdapter::to_gpu_model"),
            }
        }
    }
}

#[test]
fn legacy_stored_zero_for_neox_computes_with_neox_and_both_apr_paths_agree() {
    let dir = TempDir::new().expect("tempdir");
    let tokens = [1u32, 3, 5, 2];

    let norm_bytes = build_tiny_apr_v2("llama", Some(ROPE_TYPE_NORM));
    let norm_v2 = AprV2Model::from_bytes(norm_bytes.clone())
        .expect("load norm AprV2Model")
        .forward(&tokens)
        .expect("forward norm AprV2Model");
    let norm_tr = AprTransformer::from_apr_bytes(&norm_bytes)
        .expect("load norm AprTransformer")
        .forward(&tokens)
        .expect("forward norm AprTransformer");
    assert!(
        max_abs_diff(&norm_v2, &norm_tr) < 1e-4,
        "AprV2Model and AprTransformer must agree on NORM llama"
    );

    for arch in ["gemma2", "falcon", "starcoder2", "phi", "qwen2"] {
        let legacy_zero = build_tiny_apr_v2(arch, Some(ROPE_TYPE_NORM));
        let neox_ref = build_tiny_apr_v2(arch, Some(ROPE_TYPE_NEOX));

        let legacy_v2 = AprV2Model::from_bytes(legacy_zero.clone())
            .expect("load legacy-0 AprV2Model")
            .forward(&tokens)
            .expect("forward legacy-0 AprV2Model");
        let neox_v2 = AprV2Model::from_bytes(neox_ref.clone())
            .expect("load neox AprV2Model")
            .forward(&tokens)
            .expect("forward neox AprV2Model");
        assert!(
            max_abs_diff(&legacy_v2, &neox_v2) < 1e-5,
            "AprV2Model legacy stored 0 on '{arch}' must match NEOX (2)"
        );
        assert!(
            max_abs_diff(&legacy_v2, &norm_v2) > 1e-4,
            "AprV2Model legacy stored 0 on '{arch}' must diverge from NORM (0)"
        );

        let tr_legacy =
            AprTransformer::from_apr_bytes(&legacy_zero).expect("load legacy-0 AprTransformer");
        let legacy_tr = tr_legacy.forward(&tokens).expect("forward legacy-0");
        let neox_tr = AprTransformer::from_apr_bytes(&neox_ref)
            .expect("load neox AprTransformer")
            .forward(&tokens)
            .expect("forward neox");
        assert!(
            max_abs_diff(&legacy_tr, &neox_tr) < 1e-5,
            "AprTransformer legacy stored 0 on '{arch}' must match NEOX (2)"
        );
        assert!(
            max_abs_diff(&legacy_tr, &legacy_v2) < 1e-4,
            "AprTransformer and AprV2Model must agree on legacy-0 '{arch}'"
        );
        assert!(
            max_abs_diff(&legacy_tr, &norm_tr) > 1e-4,
            "AprTransformer legacy stored 0 on '{arch}' must diverge from NORM (0)"
        );

        // Also check forward_with_cache on AprTransformer agrees with forward.
        let mut cache = AprKVCache::new(tr_legacy.config());
        let mut cached_logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            cached_logits = tr_legacy
                .forward_with_cache(tok, &mut cache, pos)
                .expect("forward_with_cache");
        }
        assert!(
            max_abs_diff(&cached_logits, &legacy_tr) < 1e-4,
            "AprTransformer cached forward on legacy-0 '{arch}' must match uncached NEOX"
        );

        // GGUFConfig::from_apr must also resolve legacy 0 -> NEOX (2).
        let path = dir.path().join(format!("legacy_{arch}.apr"));
        std::fs::write(&path, &legacy_zero).expect("write legacy apr");
        let mapped = MappedAprModel::from_path(&path).expect("mmap legacy apr");
        let gguf_cfg = GGUFConfig::from_apr(&mapped, 16).expect("GGUFConfig::from_apr");
        assert_eq!(
            gguf_cfg.rope_type, ROPE_TYPE_NEOX,
            "GGUFConfig::from_apr must override legacy stored 0 to NEOX (2) for '{arch}'"
        );
    }

    // Both APR paths must also resolve an explicit stored 2 on "llama" identically (NEOX).
    let llama_explicit_neox = build_tiny_apr_v2("llama", Some(ROPE_TYPE_NEOX));
    let v2_explicit = AprV2Model::from_bytes(llama_explicit_neox.clone())
        .expect("load llama rope_type=2 AprV2Model")
        .forward(&tokens)
        .expect("forward llama rope_type=2 AprV2Model");
    let tr_explicit = AprTransformer::from_apr_bytes(&llama_explicit_neox)
        .expect("load llama rope_type=2 AprTransformer")
        .forward(&tokens)
        .expect("forward llama rope_type=2 AprTransformer");
    assert!(
        max_abs_diff(&v2_explicit, &tr_explicit) < 1e-4,
        "AprV2Model and AprTransformer must both honor explicit stored rope_type=2 on llama"
    );
    assert!(
        max_abs_diff(&tr_explicit, &norm_tr) > 1e-4,
        "AprTransformer must honor explicit stored rope_type=2 rather than ignoring it"
    );
}

#[test]
fn apr_loaders_refuse_non_u32_and_alias_duplicate_invalid_rope_type() {
    let dir = TempDir::new().expect("tempdir");

    for (label, bad_val) in [
        ("neg1", serde_json::json!(-1)),
        ("str_neox", serde_json::json!("neox")),
        ("float", serde_json::json!(2.5)),
        ("overflow_u32", serde_json::json!(4_294_967_296u64)),
    ] {
        let mut custom = HashMap::new();
        custom.insert("rope_type".to_string(), bad_val);
        let meta = AprV2Metadata {
            model_type: "transformer_lm".to_string(),
            architecture: Some("llama".to_string()),
            rope_type: None,
            custom,
            ..Default::default()
        };
        let mut writer = AprV2Writer::new(meta);
        writer.add_f32_tensor("w", vec![2], &[1.0, 2.0]);
        let bytes = writer.write().expect("write apr");
        let path = dir.path().join(format!("non_u32_{label}.apr"));
        std::fs::write(&path, &bytes).expect("write file");

        let e = AprV2Model::from_bytes(bytes.clone())
            .expect_err("AprV2Model must refuse non-u32 rope_type");
        assert!(e.to_string().contains("rope_type"), "{label}: {e}");

        let e = MappedAprModel::from_path(&path)
            .expect_err("MappedAprModel must refuse non-u32 rope_type");
        assert!(e.to_string().contains("rope_type"), "{label}: {e}");

        let e = AprTransformer::from_apr_bytes(&bytes)
            .expect_err("AprTransformer must refuse non-u32 rope_type");
        assert!(e.to_string().contains("rope_type"), "{label}: {e}");
    }

    // Duplicate serde alias (hidden_size + hidden_dim) alongside rope_type=7 must NOT fall back to Default.
    let mut dup_custom = HashMap::new();
    dup_custom.insert("hidden_dim".to_string(), serde_json::json!(16));
    let dup_meta = AprV2Metadata {
        model_type: "transformer_lm".to_string(),
        architecture: Some("llama".to_string()),
        hidden_size: Some(16),
        rope_type: Some(7),
        custom: dup_custom,
        ..Default::default()
    };
    let mut dup_writer = AprV2Writer::new(dup_meta);
    dup_writer.add_f32_tensor("w", vec![2], &[1.0, 2.0]);
    let dup_bytes = dup_writer.write().expect("write dup alias apr");
    let dup_path = dir.path().join("dup_alias_rope7.apr");
    std::fs::write(&dup_path, &dup_bytes).expect("write dup file");

    let e = AprV2Model::from_bytes(dup_bytes)
        .expect_err("AprV2Model must refuse rope_type=7 with duplicate alias");
    assert_refuses_rope_value(&e, 7, "AprV2Model(dup alias)");

    let e = MappedAprModel::from_path(&dup_path)
        .expect_err("MappedAprModel must refuse rope_type=7 with duplicate alias");
    assert_refuses_rope_value(&e, 7, "MappedAprModel(dup alias)");
}

#[test]
fn text_config_rope_type_refused_when_invalid_and_matches_across_loaders_when_valid() {
    let dir = TempDir::new().expect("tempdir");
    let tokens = [1u32, 3, 5, 2];

    // 1. Invalid nested text_config.rope_type = 7 must be refused by every loader.
    let mut bad_custom = HashMap::new();
    bad_custom.insert(
        "text_config".to_string(),
        serde_json::json!({"rope_type": 7}),
    );
    let bad_meta = AprV2Metadata {
        model_type: "transformer_lm".to_string(),
        architecture: Some("llama".to_string()),
        rope_type: None,
        custom: bad_custom,
        ..Default::default()
    };
    let mut bad_writer = AprV2Writer::new(bad_meta);
    bad_writer.add_f32_tensor("w", vec![2], &[1.0, 2.0]);
    let bad_bytes = bad_writer.write().expect("write bad nested apr");
    let bad_path = dir.path().join("nested_rope7.apr");
    std::fs::write(&bad_path, &bad_bytes).expect("write file");

    assert_refuses_rope_value(
        &AprV2Reader::from_bytes(&bad_bytes).expect_err("AprV2Reader"),
        7,
        "AprV2Reader(text_config)",
    );
    assert_refuses_rope_value(
        &AprV2Model::from_bytes(bad_bytes.clone()).expect_err("AprV2Model"),
        7,
        "AprV2Model(text_config)",
    );
    assert_refuses_rope_value(
        &MappedAprModel::from_path(&bad_path).expect_err("MappedAprModel"),
        7,
        "MappedAprModel(text_config)",
    );
    assert_refuses_rope_value(
        &AprTransformer::from_apr_bytes(&bad_bytes).expect_err("AprTransformer"),
        7,
        "AprTransformer(text_config)",
    );

    // 2. Valid text_config.rope_type = 2 on llama must resolve identically to NEOX across all paths.
    let mut nested_custom = HashMap::new();
    nested_custom.insert(
        "text_config".to_string(),
        serde_json::json!({"rope_type": 2}),
    );
    let nested_bytes = build_tiny_apr_v2_with_metadata(AprV2Metadata {
        model_type: "transformer_lm".to_string(),
        architecture: Some("llama".to_string()),
        hidden_size: Some(16),
        num_layers: Some(2),
        num_heads: Some(2),
        num_kv_heads: Some(2),
        vocab_size: Some(16),
        intermediate_size: Some(32),
        max_position_embeddings: Some(64),
        rope_theta: Some(10_000.0),
        rope_type: None,
        rms_norm_eps: Some(1e-6),
        custom: nested_custom,
        ..Default::default()
    });
    let nested_path = dir.path().join("nested_rope2.apr");
    std::fs::write(&nested_path, &nested_bytes).expect("write nested 2");

    let norm_logits = AprV2Model::from_bytes(build_tiny_apr_v2("llama", Some(ROPE_TYPE_NORM)))
        .expect("norm")
        .forward(&tokens)
        .expect("norm fwd");
    let v2_logits = AprV2Model::from_bytes(nested_bytes.clone())
        .expect("v2 nested")
        .forward(&tokens)
        .expect("v2 fwd");
    let tr_logits = AprTransformer::from_apr_bytes(&nested_bytes)
        .expect("tr nested")
        .forward(&tokens)
        .expect("tr fwd");
    assert!(
        max_abs_diff(&v2_logits, &tr_logits) < 1e-4,
        "AprV2Model and AprTransformer must agree on text_config.rope_type=2"
    );
    assert!(
        max_abs_diff(&v2_logits, &norm_logits) > 1e-4,
        "text_config.rope_type=2 must compute NEOX, diverging from NORM"
    );
    let mapped = MappedAprModel::from_path(&nested_path).expect("mmap nested");
    let gguf_cfg = GGUFConfig::from_apr(&mapped, 16).expect("from_apr");
    assert_eq!(gguf_cfg.rope_type, ROPE_TYPE_NEOX);
}

#[test]
fn gguf_yarn_scaling_does_not_force_neox_on_llama_or_unknown() {
    let dir = TempDir::new().expect("tempdir");

    let llama_gguf_bytes = build_minimal_gguf("llama", Some("yarn"));
    let llama_model = GGUFModel::from_bytes(&llama_gguf_bytes).expect("parse llama yarn gguf");
    assert_eq!(
        llama_model.rope_type(),
        Some(ROPE_TYPE_NORM),
        "GGUFModel::rope_type must not treat llama + yarn scaling as NEOX (2)"
    );
    let llama_gguf = dir.path().join("llama_yarn.gguf");
    let llama_apr = dir.path().join("llama_yarn.apr");
    std::fs::write(&llama_gguf, &llama_gguf_bytes).expect("write llama gguf");
    GgufToAprQ4KConverter::convert(&llama_gguf, &llama_apr).expect("convert llama yarn");
    let llama_reader =
        AprV2Reader::from_bytes(&std::fs::read(&llama_apr).expect("read")).expect("parse");
    assert_eq!(
        llama_reader.metadata().rope_type,
        Some(ROPE_TYPE_NORM),
        "GgufToAprQ4KConverter must stamp NORM (0) for llama + yarn"
    );

    let unk_gguf_bytes = build_minimal_gguf("custom_unknown_arch", Some("yarn"));
    let unk_model = GGUFModel::from_bytes(&unk_gguf_bytes).expect("parse unknown yarn gguf");
    assert_eq!(
        unk_model.rope_type(),
        Some(ROPE_TYPE_NORM),
        "GGUFModel::rope_type must not treat unknown + yarn scaling as NEOX (2)"
    );
    let unk_gguf = dir.path().join("unk_yarn.gguf");
    let unk_apr = dir.path().join("unk_yarn.apr");
    std::fs::write(&unk_gguf, &unk_gguf_bytes).expect("write unk gguf");
    GgufToAprQ4KConverter::convert(&unk_gguf, &unk_apr).expect("convert unk yarn");
    let unk_reader =
        AprV2Reader::from_bytes(&std::fs::read(&unk_apr).expect("read")).expect("parse");
    assert_eq!(
        unk_reader.metadata().rope_type,
        None,
        "GgufToAprQ4KConverter must omit rope_type for unknown arch + yarn"
    );
}

#[test]
fn placeholder_architecture_auto_or_empty_falls_back_to_model_type_identically() {
    let tokens = [1u32, 3, 5, 2];
    let norm_logits = AprV2Model::from_bytes(build_tiny_apr_v2("llama", Some(ROPE_TYPE_NORM)))
        .expect("norm")
        .forward(&tokens)
        .expect("norm fwd");
    let neox_logits = AprV2Model::from_bytes(build_tiny_apr_v2("qwen2", Some(ROPE_TYPE_NEOX)))
        .expect("neox")
        .forward(&tokens)
        .expect("neox fwd");

    for placeholder in ["auto", ""] {
        let bytes = build_tiny_apr_v2_with_metadata(AprV2Metadata {
            model_type: "qwen2".to_string(),
            architecture: Some(placeholder.to_string()),
            hidden_size: Some(16),
            num_layers: Some(2),
            num_heads: Some(2),
            num_kv_heads: Some(2),
            vocab_size: Some(16),
            intermediate_size: Some(32),
            max_position_embeddings: Some(64),
            rope_theta: Some(10_000.0),
            rope_type: None,
            rms_norm_eps: Some(1e-6),
            ..Default::default()
        });
        let v2_logits = AprV2Model::from_bytes(bytes.clone())
            .expect("v2")
            .forward(&tokens)
            .expect("v2 fwd");
        let tr_logits = AprTransformer::from_apr_bytes(&bytes)
            .expect("tr")
            .forward(&tokens)
            .expect("tr fwd");

        assert!(
            max_abs_diff(&v2_logits, &tr_logits) < 1e-4,
            "AprV2Model and AprTransformer diverged for architecture={placeholder:?}, model_type='qwen2'"
        );
        assert!(
            max_abs_diff(&tr_logits, &neox_logits) < 1e-4,
            "AprTransformer must fall back from {placeholder:?} to model_type='qwen2' (NEOX)"
        );
        assert!(
            max_abs_diff(&tr_logits, &norm_logits) > 1e-4,
            "architecture={placeholder:?}, model_type='qwen2' must diverge from NORM"
        );
    }
}

#[test]
fn gguf_to_apr_converter_honors_header_rope_type_and_rejects_corrupt_metadata() {
    let cfg = AprTransformerConfig {
        architecture: "llama".to_string(),
        hidden_dim: 16,
        num_layers: 1,
        num_heads: 2,
        num_kv_heads: 2,
        vocab_size: 16,
        intermediate_dim: 32,
        context_length: 64,
        rope_theta: 10_000.0,
        eps: 1e-6,
        rope_type: Some(ROPE_TYPE_NORM),
        ..Default::default()
    };
    let base_bytes = GgufToAprConverter::to_apr_bytes(&AprTransformer::new(cfg)).expect("to_apr");
    let needle = b"\"rope_type\":0";
    let pos = base_bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("header metadata must contain rope_type:0");

    // 1. Header metadata edited to rope_type:2 must override payload 0.
    let mut edited = base_bytes.clone();
    edited[pos + needle.len() - 1] = b'2';
    let loaded = GgufToAprConverter::from_apr_bytes(&edited).expect("from_apr_bytes");
    assert_eq!(
        loaded.config.rope_type,
        Some(ROPE_TYPE_NEOX),
        "GgufToAprConverter::from_apr_bytes must honor header metadata rope_type=2"
    );

    // 2. Header metadata edited to invalid rope_type:7 must be refused even though payload has 0.
    let mut bad_hdr = base_bytes.clone();
    bad_hdr[pos + needle.len() - 1] = b'7';
    let err = GgufToAprConverter::from_apr_bytes(&bad_hdr)
        .expect_err("header metadata rope_type=7 must be refused");
    assert_refuses_rope_value(&err, 7, "GgufToAprConverter(header rope_type=7)");

    // 3. Corrupted header metadata JSON must be refused, not silently skipped.
    let mut corrupt = base_bytes;
    corrupt[pos + needle.len() - 1] = b'!';
    assert!(
        GgufToAprConverter::from_apr_bytes(&corrupt).is_err(),
        "GgufToAprConverter::from_apr_bytes must refuse malformed header metadata JSON"
    );
}

#[test]
fn quantized_apr_q4_nonempty_layer_norm_vs_neox_and_refuses_invalid() {
    fn det_q4_tensor(in_dim: usize, out_dim: usize, seed: u64) -> QuantizedAprTensorQ4 {
        let num_blocks = (in_dim * out_dim).div_ceil(32);
        let mut data = Vec::with_capacity(num_blocks * 18);
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        for _ in 0..num_blocks {
            // f16 scale = 0.0625 (0x2C00 LE)
            data.extend_from_slice(&0x2C00u16.to_le_bytes());
            for _ in 0..16 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                data.push((state >> 48) as u8);
            }
        }
        QuantizedAprTensorQ4::new(data, in_dim, out_dim)
    }

    let make_q4 = |arch: &str, rope_type: Option<u32>| {
        let hidden = 32usize;
        let inter = 32usize;
        let vocab = 8usize;
        let config = AprTransformerConfig {
            architecture: arch.to_string(),
            hidden_dim: hidden,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 4,
            vocab_size: vocab,
            intermediate_dim: inter,
            context_length: 32,
            rope_theta: 10_000.0,
            eps: 1e-6,
            rope_type,
            ..Default::default()
        };
        let layer = QuantizedAprLayerQ4 {
            attn_norm_weight: det_norms(hidden, 10),
            qkv_weight: det_q4_tensor(hidden, hidden * 3, 20),
            attn_output_weight: det_q4_tensor(hidden, hidden, 30),
            ffn_up_weight: det_q4_tensor(hidden, inter, 40),
            ffn_down_weight: det_q4_tensor(inter, hidden, 50),
            ffn_gate_weight: Some(det_q4_tensor(hidden, inter, 60)),
            ffn_norm_weight: Some(det_norms(hidden, 70)),
        };
        QuantizedAprTransformerQ4 {
            config,
            token_embedding: det_weights(vocab * hidden, 1, 0.25),
            layers: vec![layer],
            output_norm_weight: det_norms(hidden, 80),
            lm_head_weight: det_q4_tensor(hidden, vocab, 90),
        }
    };

    let tokens = [1u32, 3, 5];
    let norm_logits = make_q4("llama", Some(ROPE_TYPE_NORM))
        .forward(&tokens)
        .expect("q4 llama norm");
    let neox_logits = make_q4("qwen2", Some(ROPE_TYPE_NEOX))
        .forward(&tokens)
        .expect("q4 qwen2 neox");
    let legacy_zero_logits = make_q4("qwen2", Some(ROPE_TYPE_NORM))
        .forward(&tokens)
        .expect("q4 qwen2 legacy 0");

    assert!(
        max_abs_diff(&norm_logits, &neox_logits) > 1e-4,
        "1-layer QuantizedAprTransformerQ4 NORM and NEOX logits must diverge"
    );
    assert!(
        max_abs_diff(&legacy_zero_logits, &neox_logits) < 1e-5,
        "1-layer QuantizedAprTransformerQ4 legacy 0 on qwen2 must match NEOX"
    );
    let err = make_q4("llama", Some(7))
        .forward(&tokens)
        .expect_err("1-layer QuantizedAprTransformerQ4 must refuse rope_type=7");
    assert_refuses_rope_value(&err, 7, "QuantizedAprTransformerQ4(1-layer)");
}
