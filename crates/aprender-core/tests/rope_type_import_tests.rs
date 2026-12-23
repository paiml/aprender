#![allow(clippy::expect_used, clippy::panic)]

use apr_format::rope::{NEOX_ARCHITECTURES, ROPE_TYPE_NEOX, ROPE_TYPE_NORM};
use apr_format::v2::AprV2Reader;
use aprender::format::gguf::{
    export_tensors_to_gguf, load_gguf_raw, load_gguf_with_tokenizer, GgmlType, GgufTensor,
    GgufValue,
};
use aprender::format::{apr_import, ImportOptions};
use aprender::serialization::safetensors::save_safetensors;
use std::collections::BTreeMap;
use tempfile::{NamedTempFile, TempDir};

fn centered_weights(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(1);
    let mut vals: Vec<f32> = (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (unit - 0.5) * 0.24
        })
        .collect();
    let mean = vals.iter().sum::<f32>() / (len as f32);
    for v in &mut vals {
        *v -= mean;
    }
    vals
}

fn write_minimal_gguf(arch: &str) -> NamedTempFile {
    let file = NamedTempFile::with_suffix(".gguf").expect("create temp gguf");
    let tensors = vec![GgufTensor {
        name: "test.weight".to_string(),
        shape: vec![4],
        dtype: GgmlType::F32,
        data: vec![0u8; 16],
    }];
    let metadata = vec![(
        "general.architecture".to_string(),
        GgufValue::String(arch.to_string()),
    )];
    let mut bytes = Vec::new();
    export_tensors_to_gguf(&mut bytes, &tensors, &metadata).expect("export gguf");
    std::fs::write(file.path(), &bytes).expect("write gguf");
    file
}

fn import_minimal_safetensors(arch: &str) -> (Vec<u8>, AprV2Reader) {
    let dir = TempDir::new().expect("create temp dir");
    let st_path = dir.path().join("model.safetensors");
    let cfg_path = dir.path().join("config.json");
    let apr_path = dir.path().join("model.apr");

    let vocab = 16usize;
    let hidden = 8usize;
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        (centered_weights(vocab * hidden, 11), vec![vocab, hidden]),
    );
    tensors.insert(
        "model.norm.weight".to_string(),
        (vec![1.0f32; hidden], vec![hidden]),
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        (centered_weights(vocab * hidden, 29), vec![vocab, hidden]),
    );
    save_safetensors(&st_path, &tensors).expect("save safetensors");

    let config = serde_json::json!({
        "model_type": arch,
        "hidden_size": hidden,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": vocab,
        "intermediate_size": 16,
        "max_position_embeddings": 32,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6
    });
    std::fs::write(&cfg_path, config.to_string()).expect("write config.json");

    apr_import(
        st_path.to_str().expect("utf8 path"),
        &apr_path,
        ImportOptions::default(),
    )
    .expect("apr_import must succeed");

    let bytes = std::fs::read(&apr_path).expect("read apr");
    let reader = AprV2Reader::from_bytes(&bytes).expect("parse apr");
    (bytes, reader)
}

#[test]
fn gguf_importers_match_loader_for_all_neox_and_llama_mistral() {
    for (arch, expected) in NEOX_ARCHITECTURES
        .iter()
        .map(|&a| (a, Some(ROPE_TYPE_NEOX)))
        .chain([
            ("llama", Some(ROPE_TYPE_NORM)),
            ("mistral", Some(ROPE_TYPE_NORM)),
        ])
    {
        let file = write_minimal_gguf(arch);

        let f32_res = load_gguf_with_tokenizer(file.path()).expect("load_gguf_with_tokenizer");
        assert_eq!(
            f32_res.model_config.rope_type, expected,
            "load_gguf_with_tokenizer rope_type mismatch for '{arch}'"
        );

        let raw_res = load_gguf_raw(file.path()).expect("load_gguf_raw");
        assert_eq!(
            raw_res.model_config.rope_type, expected,
            "load_gguf_raw rope_type mismatch for '{arch}'"
        );
    }
}

#[test]
fn gguf_importers_store_none_for_unknown_architecture() {
    let file = write_minimal_gguf("custom_unknown_arch");

    let f32_res = load_gguf_with_tokenizer(file.path()).expect("load_gguf_with_tokenizer");
    assert_eq!(
        f32_res.model_config.rope_type, None,
        "unknown GGUF architecture must store None, not Some(0)"
    );

    let raw_res = load_gguf_raw(file.path()).expect("load_gguf_raw");
    assert_eq!(
        raw_res.model_config.rope_type, None,
        "unknown GGUF raw architecture must store None, not Some(0)"
    );
}

#[test]
fn safetensors_importer_matches_loader_for_all_neox_and_llama_mistral() {
    for (arch, expected) in NEOX_ARCHITECTURES
        .iter()
        .map(|&a| (a, Some(ROPE_TYPE_NEOX)))
        .chain([
            ("llama", Some(ROPE_TYPE_NORM)),
            ("mistral", Some(ROPE_TYPE_NORM)),
        ])
    {
        let (_bytes, reader) = import_minimal_safetensors(arch);
        assert_eq!(
            reader.metadata().rope_type,
            expected,
            "SafeTensors apr_import rope_type mismatch for '{arch}'"
        );
    }
}

#[test]
fn safetensors_importer_omits_rope_type_for_unknown_architecture() {
    let (bytes, reader) = import_minimal_safetensors("custom_unknown_arch");
    assert_eq!(
        reader.metadata().rope_type,
        None,
        "unknown SafeTensors architecture must leave rope_type as None"
    );

    let header = reader.header();
    let start = header.metadata_offset as usize;
    let end = start + header.metadata_size as usize;
    let raw_meta: serde_json::Value =
        serde_json::from_slice(&bytes[start..end]).expect("parse raw apr metadata json");
    assert!(
        raw_meta.get("rope_type").is_none(),
        "unknown architecture must omit 'rope_type' key from APR JSON metadata, got: {raw_meta}"
    );
}

#[test]
fn apr_v2_and_serialization_readers_refuse_invalid_rope_type_1_and_7() {
    use aprender::format::v2::{AprV2Metadata, AprV2Reader, AprV2ReaderRef, AprV2Writer};
    use aprender::serialization::apr::AprReader;

    for bad in [1u32, 7] {
        let mut meta = AprV2Metadata::new("llama");
        meta.architecture = Some("llama".to_string());
        meta.rope_type = Some(bad);
        let mut writer = AprV2Writer::new(meta);
        writer.add_f32_tensor("w", vec![2], &[1.0, 2.0]);
        let bytes = writer.write().expect("write bad apr");

        let err = AprV2Reader::from_bytes(&bytes)
            .expect_err("aprender AprV2Reader must refuse invalid rope_type");
        let msg = err.to_string();
        assert!(
            msg.contains("rope_type") && msg.contains(&bad.to_string()),
            "AprV2Reader error must name rope_type and {bad}, got: {msg}"
        );

        let err = AprV2ReaderRef::from_bytes(&bytes)
            .expect_err("aprender AprV2ReaderRef must refuse invalid rope_type");
        let msg = err.to_string();
        assert!(
            msg.contains("rope_type") && msg.contains(&bad.to_string()),
            "AprV2ReaderRef error must name rope_type and {bad}, got: {msg}"
        );

        let err = AprReader::from_bytes(bytes)
            .expect_err("serialization::apr::AprReader must refuse invalid rope_type");
        assert!(
            err.contains("rope_type") && err.contains(&bad.to_string()),
            "AprReader error must name rope_type and {bad}, got: {err}"
        );
    }
}

#[test]
fn apr_convert_q4k_preserves_source_architecture_and_rope_type() {
    use aprender::format::{apr_convert, ConvertOptions, QuantizationType};

    for (arch, expected) in [
        ("llama", Some(ROPE_TYPE_NORM)),
        ("gemma2", Some(ROPE_TYPE_NEOX)),
        ("custom_unknown_arch", None),
    ] {
        let dir = TempDir::new().expect("tempdir");
        let st_path = dir.path().join("model.safetensors");
        let cfg_path = dir.path().join("config.json");
        let out_path = dir.path().join("out_q4k.apr");

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (centered_weights(16 * 16, 1), vec![16, 16]),
        );
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (centered_weights(16 * 16, 2), vec![16, 16]),
        );
        tensors.insert(
            "model.norm.weight".to_string(),
            (vec![1.0f32; 16], vec![16]),
        );
        tensors.insert(
            "lm_head.weight".to_string(),
            (centered_weights(16 * 16, 3), vec![16, 16]),
        );
        save_safetensors(&st_path, &tensors).expect("save safetensors");

        let cfg = serde_json::json!({
            "model_type": arch,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": 16,
            "intermediate_size": 32
        });
        std::fs::write(&cfg_path, cfg.to_string()).expect("write config.json");

        apr_convert(
            &st_path,
            &out_path,
            ConvertOptions {
                quantize: Some(QuantizationType::Q4K),
                ..Default::default()
            },
        )
        .expect("apr_convert Q4K");

        let bytes = std::fs::read(&out_path).expect("read apr");
        let reader = AprV2Reader::from_bytes(&bytes).expect("parse apr");
        assert_eq!(
            reader.metadata().architecture.as_deref(),
            Some(arch),
            "apr_convert(Q4K) must preserve source architecture '{arch}'"
        );
        assert_eq!(
            reader.metadata().rope_type,
            expected,
            "apr_convert(Q4K) wrote wrong rope_type for '{arch}'"
        );
    }
}

#[test]
fn apr_convert_without_config_json_preserves_apr_llama_and_never_stamps_qwen2() {
    use apr_format::v2::{AprV2Metadata, AprV2Writer};
    use aprender::format::{apr_convert, ConvertOptions, QuantizationType};

    // 1. Source .apr carrying architecture="llama" + rope_type=0 with GGUF-named blk.0.* tensors
    //    and no sibling config.json must keep llama + rope_type=0, never stamp qwen2.
    let dir = TempDir::new().expect("tempdir");
    let in_apr = dir.path().join("in_llama.apr");
    let out_apr = dir.path().join("out_fp16.apr");

    let meta = AprV2Metadata {
        model_type: "llama".to_string(),
        architecture: Some("llama".to_string()),
        hidden_size: Some(8),
        num_layers: Some(1),
        num_heads: Some(2),
        num_kv_heads: Some(2),
        vocab_size: Some(16),
        rope_type: Some(ROPE_TYPE_NORM),
        ..Default::default()
    };
    let mut writer = AprV2Writer::new(meta);
    writer.add_f32_tensor("token_embd.weight", vec![16, 8], &centered_weights(128, 1));
    writer.add_f32_tensor("blk.0.attn_q.weight", vec![8, 8], &centered_weights(64, 2));
    writer.add_f32_tensor("blk.0.attn_k.weight", vec![8, 8], &centered_weights(64, 3));
    writer.add_f32_tensor("output_norm.weight", vec![8], &vec![1.0f32; 8]);
    writer.add_f32_tensor("output.weight", vec![16, 8], &centered_weights(128, 4));
    std::fs::write(&in_apr, writer.write().expect("write in apr")).expect("save in apr");

    apr_convert(
        &in_apr,
        &out_apr,
        ConvertOptions {
            quantize: Some(QuantizationType::Fp16),
            ..Default::default()
        },
    )
    .expect("apr_convert Fp16");

    let out_bytes = std::fs::read(&out_apr).expect("read out apr");
    let out_reader = AprV2Reader::from_bytes(&out_bytes).expect("parse out apr");
    assert_eq!(out_reader.metadata().architecture.as_deref(), Some("llama"));
    assert_eq!(out_reader.metadata().rope_type, Some(ROPE_TYPE_NORM));
    assert_ne!(out_reader.metadata().model_type, "qwen2");

    // 2. Source .apr with NO architecture metadata and ambiguous blk.0.* tensors must not stamp
    //    model_type="qwen2" on fallback save.
    let in_anon = dir.path().join("in_anon.apr");
    let out_anon = dir.path().join("out_anon.apr");
    let mut anon_writer = AprV2Writer::new(AprV2Metadata::new("transformer"));
    anon_writer.add_f32_tensor("token_embd.weight", vec![16, 8], &centered_weights(128, 1));
    anon_writer.add_f32_tensor("blk.0.attn_q.weight", vec![8, 8], &centered_weights(64, 2));
    std::fs::write(&in_anon, anon_writer.write().expect("write anon")).expect("save anon");

    apr_convert(
        &in_anon,
        &out_anon,
        ConvertOptions {
            quantize: Some(QuantizationType::Fp16),
            ..Default::default()
        },
    )
    .expect("apr_convert anon Fp16");

    let anon_bytes = std::fs::read(&out_anon).expect("read anon out");
    let anon_reader = AprV2Reader::from_bytes(&anon_bytes).expect("parse anon out");
    assert_ne!(
        anon_reader.metadata().model_type,
        "qwen2",
        "fallback converter must not fabricate model_type='qwen2'"
    );
    assert_eq!(anon_reader.metadata().rope_type, None);
}

#[test]
fn serialization_apr_reader_and_writer_roundtrip_rope_type() {
    use aprender::format::v2::{AprV2Metadata, AprV2Writer};
    use aprender::serialization::apr::{AprReader, AprWriter};

    // AprV2Writer -> serialization::apr::AprReader exposes typed rope_type.
    let mut meta = AprV2Metadata::new("qwen2");
    meta.architecture = Some("qwen2".to_string());
    meta.rope_type = Some(ROPE_TYPE_NEOX);
    let mut v2_writer = AprV2Writer::new(meta);
    v2_writer.add_f32_tensor("w", vec![2], &[1.0, 2.0]);
    let bytes = v2_writer.write().expect("write apr");

    let reader = AprReader::from_bytes(bytes).expect("AprReader::from_bytes");
    assert_eq!(
        reader.get_metadata("rope_type"),
        Some(&serde_json::json!(2)),
        "serialization::apr::AprReader must expose typed rope_type in flat metadata"
    );

    // serialization::apr::AprWriter -> AprV2Reader maps rope_type to typed struct field.
    let mut writer = AprWriter::new();
    writer.set_metadata("architecture", serde_json::json!("qwen2"));
    writer.set_metadata("rope_type", serde_json::json!(2));
    writer.add_tensor_f32("w", vec![2], &[1.0, 2.0]);
    let out_bytes = writer.to_bytes().expect("AprWriter::to_bytes");
    let v2_reader = AprV2Reader::from_bytes(&out_bytes).expect("AprV2Reader::from_bytes");
    assert_eq!(
        v2_reader.metadata().rope_type,
        Some(ROPE_TYPE_NEOX),
        "AprWriter must populate typed AprV2Metadata.rope_type"
    );
    assert!(
        !v2_reader.metadata().custom.contains_key("rope_type"),
        "rope_type must not be duplicated in custom map"
    );
}
