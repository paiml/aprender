use std::collections::BTreeMap;

use tempfile::TempDir;

use super::super::super::gguf::{GgufModelConfig, GgufRawTensor, GgufTokenizer};
use super::super::super::v2::AprV2Reader;
use super::super::{
    save_model_tensors_with_gguf_config_and_tokenizer, write_apr_file_raw, ImportOptions,
};
use crate::error::AprenderError;

fn minimal_raw_tensors() -> BTreeMap<String, GgufRawTensor> {
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "model.norm.weight".to_string(),
        GgufRawTensor {
            data: vec![0u8; 16],
            shape: vec![4],
            dtype: 0, // F32
        },
    );
    tensors
}

fn minimal_f32_tensors() -> BTreeMap<String, (Vec<f32>, Vec<usize>)> {
    let mut tensors = BTreeMap::new();
    tensors.insert("model.norm.weight".to_string(), (vec![1.0f32; 4], vec![4]));
    tensors
}

fn sized_config(architecture: Option<&str>) -> GgufModelConfig {
    GgufModelConfig {
        architecture: architecture.map(str::to_string),
        hidden_size: Some(4),
        num_layers: Some(1),
        num_heads: Some(2),
        num_kv_heads: Some(2),
        vocab_size: Some(8),
        ..Default::default()
    }
}

#[test]
fn f_ccg_101b_write_apr_file_raw_rejects_missing_or_blank_architecture() {
    let dir = TempDir::new().expect("tempdir");
    let out = dir.path().join("out.apr");
    let tensors = minimal_raw_tensors();
    let opts = ImportOptions::default();
    let tok = GgufTokenizer::default();

    let expected =
        "Missing general.architecture in GGUF model config: refusing silent fallback to 'qwen2'";

    let none_arch_cfg = sized_config(None);
    match write_apr_file_raw(
        &tensors,
        &out,
        &opts,
        Some(&tok),
        Some(&none_arch_cfg),
        None,
    ) {
        Err(AprenderError::FormatError { message }) => assert_eq!(message, expected),
        other => panic!("expected FormatError for None architecture, got {other:?}"),
    }

    for bad in ["   ", "\u{FEFF}", " \u{200B} ", "\u{2060}"] {
        let blank_arch_cfg = sized_config(Some(bad));
        match write_apr_file_raw(
            &tensors,
            &out,
            &opts,
            Some(&tok),
            Some(&blank_arch_cfg),
            None,
        ) {
            Err(AprenderError::FormatError { message }) => assert_eq!(message, expected, "{bad:?}"),
            other => panic!("expected FormatError for {bad:?}, got {other:?}"),
        }
    }

    // Positive control: whitespace-padded explicit architecture is trimmed once and persisted uniformly.
    let qwen4_cfg = sized_config(Some("  qwen4  "));
    write_apr_file_raw(&tensors, &out, &opts, Some(&tok), Some(&qwen4_cfg), None)
        .expect("explicit qwen4 architecture must succeed");
    let bytes = std::fs::read(&out).expect("read written apr");
    let reader = AprV2Reader::from_bytes(&bytes).expect("parse written apr");
    let meta = reader.metadata();
    assert_eq!(meta.model_type, "qwen4");
    assert_eq!(meta.name.as_deref(), Some("qwen4"));
    assert_eq!(meta.architecture.as_deref(), Some("qwen4"));
    assert_eq!(meta.hf_model_type.as_deref(), Some("qwen4"));
    assert_eq!(meta.hf_architecture.as_deref(), Some("Qwen4ForCausalLM"));
    assert_eq!(
        meta.custom
            .get("model.architecture")
            .and_then(|v| v.as_str()),
        Some("qwen4")
    );
}

#[test]
fn f_ccg_101b_save_model_tensors_rejects_missing_or_blank_architecture() {
    let dir = TempDir::new().expect("tempdir");
    let out = dir.path().join("out.apr");
    let tensors = minimal_f32_tensors();
    let expected =
        "Missing general.architecture in GGUF config: refusing silent fallback to 'qwen2'";

    let none_arch = GgufModelConfig::default();
    match save_model_tensors_with_gguf_config_and_tokenizer(
        &tensors, &out, None, &none_arch, None, None,
    ) {
        Err(AprenderError::FormatError { message }) => assert_eq!(message, expected),
        other => panic!("expected FormatError for None architecture, got {other:?}"),
    }

    for bad in [" \t ", "\u{FEFF}", " \u{200B} ", "\u{2060}"] {
        let blank_arch = GgufModelConfig {
            architecture: Some(bad.to_string()),
            ..Default::default()
        };
        match save_model_tensors_with_gguf_config_and_tokenizer(
            &tensors,
            &out,
            None,
            &blank_arch,
            None,
            None,
        ) {
            Err(AprenderError::FormatError { message }) => assert_eq!(message, expected, "{bad:?}"),
            other => panic!("expected FormatError for {bad:?}, got {other:?}"),
        }
    }

    // Positive control: whitespace-padded explicit architecture is trimmed uniformly.
    let qwen4_cfg = GgufModelConfig {
        architecture: Some("  qwen4  ".to_string()),
        ..Default::default()
    };
    save_model_tensors_with_gguf_config_and_tokenizer(&tensors, &out, None, &qwen4_cfg, None, None)
        .expect("explicit qwen4 architecture must succeed");
    let bytes = std::fs::read(&out).expect("read written apr");
    let reader = AprV2Reader::from_bytes(&bytes).expect("parse written apr");
    let meta = reader.metadata();
    assert_eq!(meta.model_type, "qwen4");
    assert_eq!(meta.architecture.as_deref(), Some("qwen4"));
}
