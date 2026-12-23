//! A written file holds what the command says (#6532).

use super::super::*;
use crate::format::rosetta::{ConversionOptions, RosettaStone};
use crate::format::v2::{AprV2Reader, TensorDType};
use tempfile::TempDir;

/// A tiny llama APR, self-contained: 4 heads, 2 of them key/value, own tokenizer.
fn llama_apr(path: &Path) {
    let mut meta = AprV2Metadata::new("llama");
    meta.name = Some("tiny".to_string());
    meta.architecture = Some("llama".to_string());
    meta.hf_architecture = Some("LlamaForCausalLM".to_string());
    meta.hf_model_type = Some("llama".to_string());
    meta.hidden_size = Some(64);
    meta.num_layers = Some(1);
    meta.num_heads = Some(4);
    meta.num_kv_heads = Some(2);
    meta.vocab_size = Some(40);
    meta.intermediate_size = Some(128);
    meta.max_position_embeddings = Some(128);
    meta.rope_theta = Some(10000.0);
    meta.custom.insert(
        "tokenizer.vocabulary".to_string(),
        serde_json::Value::from(vec!["a", "b", "c"]),
    );
    let mut writer = AprV2Writer::new(meta);
    for (name, shape) in [
        ("model.embed_tokens.weight", vec![40, 64]),
        ("model.layers.0.self_attn.q_proj.weight", vec![64, 64]),
        ("lm_head.weight", vec![40, 64]),
        ("model.norm.weight", vec![64]),
    ] {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| (i % 17) as f32 / 17.0 - 0.5).collect();
        writer.add_f32_tensor(name, shape, &data);
    }
    fs::write(path, writer.write().expect("serialize")).expect("write apr");
}

fn metadata_of(path: &Path) -> AprV2Metadata {
    let bytes = fs::read(path).expect("read apr");
    AprV2Reader::from_bytes(&bytes).expect("parse apr").metadata().clone()
}

fn quantize_opts(quantize: QuantizationType) -> ConvertOptions {
    ConvertOptions {
        quantize: Some(quantize),
        ..Default::default()
    }
}

#[test]
fn apr_source_keeps_its_metadata_and_tokenizer_in_every_scheme() {
    let dir = TempDir::new().expect("tempdir");
    let src = dir.path().join("m.apr");
    llama_apr(&src);
    for quant in [
        QuantizationType::Int8,
        QuantizationType::Int4,
        QuantizationType::Fp16,
        QuantizationType::Q4K,
    ] {
        let out = dir.path().join("out.apr");
        apr_convert(&src, &out, quantize_opts(quant)).expect("convert");
        let meta = metadata_of(&out);
        assert_eq!(meta.architecture.as_deref(), Some("llama"), "{quant:?}");
        assert_eq!(meta.hf_architecture.as_deref(), Some("LlamaForCausalLM"), "{quant:?}");
        assert_eq!(meta.num_heads, Some(4), "{quant:?}");
        assert_eq!(meta.num_kv_heads, Some(2), "{quant:?}");
        assert_eq!(meta.rope_theta, Some(10000.0), "{quant:?}");
        assert_eq!(meta.max_position_embeddings, Some(128), "{quant:?}");
        assert_eq!(meta.name.as_deref(), Some("tiny"), "{quant:?}");
        assert!(meta.custom.contains_key("tokenizer.vocabulary"), "{quant:?}");
    }
}

#[test]
fn q4k_from_safetensors_says_what_config_json_says() {
    let dir = TempDir::new().expect("tempdir");
    let src = dir.path().join("m.safetensors");
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        (vec![0.25f32; 64 * 64], vec![64, 64]),
    );
    save_safetensors(&src, &tensors).expect("write");
    fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":64,
            "num_hidden_layers":1,"num_attention_heads":4,"vocab_size":40,"rope_theta":10000.0}"#,
    )
    .expect("config");
    let out = dir.path().join("out.apr");
    apr_convert(&src, &out, quantize_opts(QuantizationType::Q4K)).expect("convert");
    let meta = metadata_of(&out);
    assert_eq!(meta.architecture.as_deref(), Some("llama"));
    assert_eq!(meta.hf_architecture.as_deref(), Some("LlamaForCausalLM"));
    assert_eq!(meta.num_heads, Some(4));
    assert_eq!(meta.rope_theta, Some(10000.0));
    assert_eq!(meta.original_format.as_deref(), Some("safetensors"));
}

#[test]
fn convert_refuses_what_the_output_cannot_hold() {
    let dir = TempDir::new().expect("tempdir");
    let src = dir.path().join("m.apr");
    llama_apr(&src);
    for (name, quant, compress) in [
        ("o.safetensors", Some(QuantizationType::Int8), None),
        ("o.safetensors", Some(QuantizationType::Int4), None),
        ("o.safetensors", Some(QuantizationType::Q4K), None),
        ("o.gguf", Some(QuantizationType::Int8), None),
        ("o.apr", None, Some(Compression::ZstdDefault)),
        ("o.apr", Some(QuantizationType::Int8), Some(Compression::Lz4)),
    ] {
        let out = dir.path().join(name);
        let options = ConvertOptions {
            quantize: quant,
            compress,
            validate: true,
        };
        let result = apr_convert(&src, &out, options);
        assert!(result.is_err(), "{name} {quant:?} {compress:?} was accepted");
        assert!(!out.exists(), "{name} {quant:?} {compress:?} left a file");
    }
    // fp16 has no scale factors to lose, so SafeTensors can hold it.
    let out = dir.path().join("f.safetensors");
    apr_convert(&src, &out, quantize_opts(QuantizationType::Fp16)).expect("fp16");
}

#[test]
fn export_refuses_a_quantization_it_would_write_as_f32() {
    let dir = TempDir::new().expect("tempdir");
    let src = dir.path().join("m.apr");
    llama_apr(&src);
    for (format, name, quant) in [
        (ExportFormat::SafeTensors, "o.safetensors", QuantizationType::Int8),
        (ExportFormat::SafeTensors, "o.safetensors", QuantizationType::Fp16),
        (ExportFormat::Mlx, "mlx", QuantizationType::Int4),
        (ExportFormat::Gguf, "o.gguf", QuantizationType::Int8),
        (ExportFormat::Gguf, "o.gguf", QuantizationType::Fp16),
    ] {
        let out = dir.path().join(name);
        let options = ExportOptions {
            format,
            quantize: Some(quant),
            skip_completeness_check: true,
            ..Default::default()
        };
        let result = apr_export(&src, &out, options);
        assert!(result.is_err(), "{format:?} {quant:?} was accepted");
        assert!(!out.exists(), "{format:?} {quant:?} left a file");
    }
}

fn safetensors_export() -> ExportOptions {
    ExportOptions {
        skip_completeness_check: true,
        ..Default::default()
    }
}

#[test]
fn export_config_json_comes_from_the_source_metadata() {
    let dir = TempDir::new().expect("tempdir");
    let src = dir.path().join("m.apr");
    llama_apr(&src);
    let out = dir.path().join("model.safetensors");
    apr_export(&src, &out, safetensors_export()).expect("export");
    let text = fs::read_to_string(dir.path().join("config.json")).expect("config.json");
    let config: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(config["architectures"][0], "LlamaForCausalLM");
    assert_eq!(config["model_type"], "llama");
    assert_eq!(config["num_attention_heads"], 4);
    assert_eq!(config["num_key_value_heads"], 2);
    assert_eq!(config["rope_theta"], 10000.0);
    assert_eq!(config["tie_word_embeddings"], false);
    // The same export again finds its own config.json and goes through.
    apr_export(&src, &out, safetensors_export()).expect("export again");
}

#[test]
fn export_does_not_overwrite_a_config_json_that_differs() {
    let dir = TempDir::new().expect("tempdir");
    let src = dir.path().join("m.apr");
    llama_apr(&src);
    let config = dir.path().join("config.json");
    fs::write(&config, r#"{"MY":"precious config"}"#).expect("write");
    let out = dir.path().join("model.safetensors");
    let result = apr_export(&src, &out, safetensors_export());
    assert!(result.is_err(), "export replaced a user's config.json");
    assert!(!out.exists());
    assert_eq!(
        fs::read_to_string(&config).expect("read"),
        r#"{"MY":"precious config"}"#
    );
}

#[test]
fn rosetta_same_format_quantize_is_not_a_copy() {
    let dir = TempDir::new().expect("tempdir");
    let src = dir.path().join("m.apr");
    llama_apr(&src);
    let out = dir.path().join("q.apr");
    let options = ConversionOptions {
        quantization: Some("int8".to_string()),
        ..Default::default()
    };
    RosettaStone::new()
        .convert(&src, &out, Some(options))
        .expect("convert");
    let bytes = fs::read(&out).expect("read");
    let reader = AprV2Reader::from_bytes(&bytes).expect("parse");
    let tensor = reader
        .get_tensor("model.layers.0.self_attn.q_proj.weight")
        .expect("tensor");
    assert_eq!(tensor.dtype, TensorDType::AprQ8);
}
