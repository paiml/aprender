use std::collections::BTreeMap;

use tempfile::TempDir;

use super::super::super::gguf::{GgufModelConfig, GgufRawTensor, GgufTokenizer, GGUF_MAGIC};
use super::super::super::v2::AprV2Reader;
use super::super::{
    save_model_tensors_with_gguf_config_and_tokenizer, streaming_quantize_gguf_to_q4k,
    write_apr_file_raw, ImportOptions,
};
use crate::error::AprenderError;

const BAD_ARCHS: &[&str] = &[
    "",
    "   ",
    " \t ",
    " qwen4 ",
    "qw en4",
    "\x07qwen4",
    "\0qwen4",
    "qwen4\x7F",
    "\u{0085}qwen4",
    "\u{00A0}qwen4",
    "\u{2028}qwen4",
    "\u{FEFF}",
    "\u{FEFF}qwen4",
    "\u{200B}",
    "qwen4\u{200B}x",
    "\u{2060}",
];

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

fn write_minimal_gguf_with_arch(path: &std::path::Path, arch: Option<&str>) {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&u64::from(arch.is_some()).to_le_bytes());
    if let Some(a) = arch {
        let key = "general.architecture";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(a.len() as u64).to_le_bytes());
        buf.extend_from_slice(a.as_bytes());
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    std::fs::write(path, buf).expect("write minimal gguf");
}

#[test]
fn f_ccg_101b_write_apr_file_raw_rejects_missing_or_invalid_architecture() {
    let dir = TempDir::new().expect("tempdir");
    let out = dir.path().join("out.apr");
    let tensors = minimal_raw_tensors();
    let opts = ImportOptions::default();
    let tok = GgufTokenizer::default();
    let expected =
        "Missing or invalid general.architecture in GGUF model config: refusing silent fallback to 'qwen2'";

    let none_arch_cfg = sized_config(None);
    match write_apr_file_raw(
        tensors.clone(),
        &out,
        &opts,
        Some(&tok),
        Some(&none_arch_cfg),
        None,
    ) {
        Err(AprenderError::FormatError { message }) => assert_eq!(message, expected),
        other => panic!("expected FormatError for None architecture, got {other:?}"),
    }

    for &bad in BAD_ARCHS {
        let cfg = sized_config(Some(bad));
        match write_apr_file_raw(tensors.clone(), &out, &opts, Some(&tok), Some(&cfg), None) {
            Err(AprenderError::FormatError { message }) => assert_eq!(message, expected, "{bad:?}"),
            other => panic!("expected FormatError for {bad:?}, got {other:?}"),
        }
    }
    assert!(!out.exists(), "must not create APR file on error");

    let qwen4_cfg = sized_config(Some("qwen4"));
    write_apr_file_raw(tensors.clone(), &out, &opts, Some(&tok), Some(&qwen4_cfg), None)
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
fn f_ccg_101b_save_model_tensors_rejects_missing_or_invalid_architecture() {
    let dir = TempDir::new().expect("tempdir");
    let out = dir.path().join("out.apr");
    let tensors = minimal_f32_tensors();
    let expected =
        "Missing or invalid general.architecture in GGUF config: refusing silent fallback to 'qwen2'";

    let none_arch = GgufModelConfig::default();
    match save_model_tensors_with_gguf_config_and_tokenizer(
        &tensors, &out, None, &none_arch, None, None,
    ) {
        Err(AprenderError::FormatError { message }) => assert_eq!(message, expected),
        other => panic!("expected FormatError for None architecture, got {other:?}"),
    }

    for &bad in BAD_ARCHS {
        let cfg = GgufModelConfig {
            architecture: Some(bad.to_string()),
            ..Default::default()
        };
        match save_model_tensors_with_gguf_config_and_tokenizer(
            &tensors, &out, None, &cfg, None, None,
        ) {
            Err(AprenderError::FormatError { message }) => assert_eq!(message, expected, "{bad:?}"),
            other => panic!("expected FormatError for {bad:?}, got {other:?}"),
        }
    }
    assert!(!out.exists(), "must not create APR file on error");

    let qwen4_cfg = GgufModelConfig {
        architecture: Some("qwen4".to_string()),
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

#[test]
fn f_ccg_101b_streaming_quantize_rejects_missing_or_invalid_architecture() {
    let dir = TempDir::new().expect("tempdir");
    let expected =
        "Missing or invalid general.architecture in GGUF header: refusing streaming Q4K export";

    for (idx, arch) in std::iter::once(None)
        .chain(BAD_ARCHS.iter().map(|&s| Some(s)))
        .enumerate()
    {
        let input = dir.path().join(format!("in_{idx}.gguf"));
        let output = dir.path().join(format!("out_{idx}.apr"));
        write_minimal_gguf_with_arch(&input, arch);
        match streaming_quantize_gguf_to_q4k(&input, &output) {
            Err(AprenderError::FormatError { message }) => {
                assert_eq!(message, expected, "{arch:?}");
            }
            other => panic!("expected FormatError for {arch:?}, got {other:?}"),
        }
        assert!(!output.exists(), "must not create APR file for {arch:?}");
    }
}

#[test]
fn f_ccg_101b_insert_model_config_metadata_omits_invalid_architecture() {
    for &bad in BAD_ARCHS {
        let cfg = sized_config(Some(bad));
        let mut custom = std::collections::HashMap::new();
        super::super::write::insert_model_config_metadata(&cfg, &mut custom);
        assert!(
            !custom.contains_key("model.architecture"),
            "insert_model_config_metadata must omit invalid arch {bad:?}"
        );
    }
    for good in ["qwen4", "!qwen4", "qwen4~"] {
        let cfg = sized_config(Some(good));
        let mut custom = std::collections::HashMap::new();
        super::super::write::insert_model_config_metadata(&cfg, &mut custom);
        assert_eq!(
            custom.get("model.architecture").and_then(|v| v.as_str()),
            Some(good)
        );
    }
}
