//! UMD-08 fail-closed `<100ms` refusal tests (`F-UMD-05`).
use std::path::Path;
use std::time::Instant;

use super::tune::{self, TuneMethod};

fn minimal_causal_gguf(arch: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    let key = b"general.architecture";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(arch.len() as u64).to_le_bytes());
    buf.extend_from_slice(arch.as_bytes());
    buf
}

#[test]
fn umd08_tune_refuses_unimplemented_flags_fail_closed() {
    let err_freeze = tune::run(
        None,
        TuneMethod::Auto,
        None,
        24.0,
        true,
        Some("7B"),
        true,
        None,
        true,
    )
    .unwrap_err();
    assert_eq!(err_freeze.exit_code_value(), 12);
    assert!(err_freeze.to_string().contains("--freeze-base"));

    let err_train = tune::run(
        None,
        TuneMethod::Auto,
        None,
        24.0,
        true,
        Some("7B"),
        false,
        Some(Path::new("train.jsonl")),
        true,
    )
    .unwrap_err();
    assert_eq!(err_train.exit_code_value(), 12);
    assert!(err_train.to_string().contains("--train-data"));
}

#[cfg(feature = "inference")]
#[test]
fn umd08_embed_and_rerank_refuse_causal_qwen4exp_under_100ms() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("qwen4exp.gguf");
    std::fs::write(&path, minimal_causal_gguf("qwen4exp")).expect("write gguf");

    let t0 = Instant::now();
    let rerank_err = super::model_kind_gate::refuse_gguf_path(&path, "rerank").unwrap_err();
    assert!(t0.elapsed().as_millis() < 100, "rerank refusal > 100ms");
    assert!(
        rerank_err.to_string().contains("NOT_SUPPORTED"),
        "got: {rerank_err}"
    );

    let flags = super::embed_gguf::EmbedFlags {
        texts: &["hello".to_string()],
        text_file: None,
        vocab: None,
        pool: "mean",
        normalize: true,
        task: None,
        title: None,
        dim: None,
        sizes: super::embed_gguf::BertSizes::default(),
        json: false,
    };
    let t1 = Instant::now();
    let embed_err = super::embed_gguf::run(&path, &flags).unwrap_err();
    assert!(t1.elapsed().as_millis() < 100, "embed refusal > 100ms");
    assert!(
        embed_err.to_string().contains("NOT_SUPPORTED"),
        "got: {embed_err}"
    );
}
