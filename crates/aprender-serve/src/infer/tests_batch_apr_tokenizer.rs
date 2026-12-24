//! `run_batch_apr` loads its tokenizers once; every row must read as if each prompt loaded them.

use super::{
    clean_model_output, decode_apr_tokens, decode_apr_tokens_with, dense_cpu,
    find_fallback_tokenizer, load_apr_decoder, run_batch_apr, run_batch_loop, BatchInferenceConfig,
    BatchModel, BatchStats,
};
use crate::apr::{AprV2Model, BpeTokenizer};
use std::path::{Path, PathBuf};

/// The tiny executable APR with `tokenizer` (JSON members) added to its metadata.
fn apr_with_metadata(tokenizer: &str) -> Vec<u8> {
    let base = crate::apr::test_factory::build_executable_pygmy_apr();
    let u64_at = |at: usize| u64::from_le_bytes(base[at..at + 8].try_into().expect("8 bytes"));
    let (meta_at, index_at, data_at) = (u64_at(12) as usize, u64_at(24), u64_at(32));
    let meta_len = u32::from_le_bytes(base[20..24].try_into().expect("4 bytes")) as usize;

    let mut meta = base[meta_at..meta_at + meta_len].to_vec();
    if !tokenizer.is_empty() {
        let end = meta.iter().rposition(|&b| b == b'}').expect("object");
        meta.truncate(end);
        meta.extend_from_slice(format!(", {tokenizer}}}").as_bytes());
    }
    let new_index = (meta_at + meta.len().div_ceil(64) * 64) as u64;

    let mut out = base[..meta_at].to_vec();
    out[20..24].copy_from_slice(&(meta.len() as u32).to_le_bytes());
    out[24..32].copy_from_slice(&new_index.to_le_bytes());
    out[32..40].copy_from_slice(&(new_index + data_at - index_at).to_le_bytes());
    out.extend_from_slice(&meta);
    out.resize(new_index as usize, 0);
    out.extend_from_slice(&base[index_at as usize..]);
    out
}

const BPE: &str = r#""tokenizer.vocabulary": ["a", "b", "ab", "abab", "<|im_start|>", "<|im_end|>", "u", "s", "us", "Ċ"],
    "tokenizer.merges": ["a b", "ab ab", "u s"], "tokenizer.bos_token_id": 4, "tokenizer.eos_token_id": 5"#;
const SENTENCEPIECE: &str = r#""tokenizer.vocabulary": ["<unk>", "a", "b", "ab", "s", "u", "us", "▁", "e", "er"],
    "tokenizer.scores": [0.0, -1.0, -1.5, -2.0, -1.0, -1.0, -0.5, -3.0, -1.0, -1.25],
    "tokenizer.model_type": "llama""#;
const SIBLING: &str = r#"{"model": {"vocab": {"a": 0, "b": 1, "ab": 2, "u": 3, "s": 4, "us": 5}, "merges": ["a b", "u s"]},
    "added_tokens": [{"content": "<|im_start|>", "id": 8}, {"content": "<|im_end|>", "id": 9}]}"#;

const TEXTS: [&str; 6] = ["", "a", "abab user", "ü\n\"q\"", "ab<|im_end|>ab", "   "];

fn config(model_path: PathBuf) -> BatchInferenceConfig {
    BatchInferenceConfig {
        model_path,
        max_tokens: 3,
        temperature: 0.0,
        top_k: 1,
        no_gpu: true,
        verbose: false,
        stop_tokens: vec![7],
    }
}

/// Rows without their two timings, and the counters.
fn rows(out: &[u8], stats: &BatchStats) -> (Vec<serde_json::Value>, [usize; 4]) {
    let rows = std::str::from_utf8(out)
        .expect("utf8")
        .lines()
        .map(|line| {
            let mut row: serde_json::Value = serde_json::from_str(line).expect("row is JSON");
            let fields = row.as_object_mut().expect("object");
            fields.remove("inference_ms");
            fields.remove("tok_per_sec");
            row
        })
        .collect();
    let counts = [
        stats.total_prompts,
        stats.successful,
        stats.failed,
        stats.total_tokens_generated,
    ];
    (rows, counts)
}

/// Encoding an .apr prompt as it was: embedded BPE, else embedded SentencePiece, else refused.
fn reference_encode(path: &Path, text: &str) -> Option<Vec<u32>> {
    let model = AprV2Model::load(path).ok()?;
    if let Some(tokenizer) = model.load_embedded_bpe_tokenizer() {
        return Some(tokenizer.encode(text));
    }
    let tokenizer = model.load_embedded_sentencepiece_tokenizer()?;
    Some(tokenizer.encode(text))
}

/// Decoding a reply as it was.
fn reference_decode(path: &Path, ids: &[u32]) -> String {
    let text = if let Some(tokenizer) = AprV2Model::load_tokenizer(path) {
        tokenizer.decode(ids)
    } else if let Some(tokenizer) = find_fallback_tokenizer(path) {
        tokenizer.decode(ids)
    } else {
        format!("[{} tokens generated, tokenizer not found]", ids.len())
    };
    clean_model_output(&text)
}

/// The batch as it was: both tokenizers resolved again for every prompt.
fn per_prompt_batch(config: &BatchInferenceConfig, input: &str) -> (Vec<u8>, BatchStats) {
    let mapped = crate::apr::MappedAprModel::from_path(&config.model_path).expect("map");
    let model = crate::gguf::OwnedQuantizedModel::from_apr(&mapped).expect("model");
    let batch_model = BatchModel {
        #[cfg(feature = "cuda")]
        gpu: None,
        #[cfg(feature = "gpu")]
        wgpu: None,
        cpu: Some(dense_cpu(model)),
    };
    let mut out = Vec::new();
    let stats = run_batch_loop(
        config,
        input.as_bytes(),
        &mut out,
        &config.stop_tokens,
        0.0,
        batch_model,
        &|text: &str| reference_encode(&config.model_path, text),
        &|tokens: &[u32]| reference_decode(&config.model_path, tokens),
    )
    .expect("batch");
    (out, stats)
}

fn assert_loaded_once_equals_loaded_each_time(path: &Path) {
    let encoder = AprV2Model::load_text_encoder(path);
    for text in TEXTS {
        let want = reference_encode(path, text);
        assert_eq!(encoder.as_ref().map(|e| e.encode(text)), want, "{text:?}");
        assert_eq!(AprV2Model::encode_text(path, text), want, "{text:?}");
    }
    let decoder = load_apr_decoder(path);
    for ids in [&[][..], &[0], &[2, 4, 5, 3], &[9, 8, 7, 200, u32::MAX]] {
        let want = reference_decode(path, ids);
        assert_eq!(
            decode_apr_tokens_with(decoder.as_ref(), ids),
            want,
            "{ids:?}"
        );
        assert_eq!(decode_apr_tokens(path, ids), want, "{ids:?}");
    }
}

#[test]
fn a_batch_with_shared_tokenizers_writes_the_rows_of_one_load_per_prompt() {
    let mut input = String::from("not json\n\n");
    for (i, text) in TEXTS.iter().enumerate() {
        let prompt = serde_json::json!({"prompt": text, "task_id": format!("t{i}")});
        input.push_str(&format!("{prompt}\n"));
    }

    let mut generated = 0;
    for (name, embedded, sibling) in [
        ("bpe", BPE, None),
        ("sentencepiece", SENTENCEPIECE, None),
        // The encoder reads the embedded tokenizer, the decoder prefers the sibling file.
        ("bpe-and-sibling", BPE, Some(SIBLING)),
        // An .apr never encodes with a sibling: every prompt is an error row.
        ("sibling-only", "", Some(SIBLING)),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("model.apr");
        std::fs::write(&path, apr_with_metadata(embedded)).expect("write model");
        if let Some(json) = sibling {
            std::fs::write(dir.path().join("tokenizer.json"), json).expect("write tokenizer");
        }
        assert_loaded_once_equals_loaded_each_time(&path);
        assert_eq!(
            AprV2Model::encode_text(&path, "ab").is_some(),
            !embedded.is_empty()
        );

        let config = config(path);
        let mut out = Vec::new();
        let stats = run_batch_apr(&config, input.as_bytes(), &mut out).expect("batch");
        let (want_out, want_stats) = per_prompt_batch(&config, &input);
        let got = rows(&out, &stats);
        assert_eq!(got, rows(&want_out, &want_stats), "{name}");
        assert_eq!(got.1[0], TEXTS.len() + 1, "{name}");
        generated += stats.total_tokens_generated;
    }
    assert!(generated > 0, "no case reached the decoder");
}

#[test]
fn a_text_encoder_from_a_sibling_file_encodes_as_encode_text() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("model.safetensors");
    assert!(
        AprV2Model::load_text_encoder(&path).is_none(),
        "no such file"
    );
    std::fs::write(&path, b"").expect("write");
    std::fs::write(dir.path().join("tokenizer.json"), SIBLING).expect("write");
    let encoder = AprV2Model::load_text_encoder(&path).expect("sibling tokenizer");
    assert_eq!(encoder.encode("abus<|im_end|>a"), vec![2, 5, 9, 0]);

    // SIBLING, spelled out.
    let ids = |pairs: &[(&str, u32)]| pairs.iter().map(|&(t, id)| (t.to_string(), id)).collect();
    let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
    let want = BpeTokenizer {
        token_to_id: ids(&[("a", 0), ("b", 1), ("ab", 2), ("u", 3), ("s", 4), ("us", 5)]),
        id_to_token: Vec::new(),
        merge_rules: vec![pair("a", "b"), pair("u", "s")],
        bos_id: None,
        eos_id: None,
        special_tokens: ids(&[("<|im_start|>", 8), ("<|im_end|>", 9)]),
    };
    for text in TEXTS {
        assert_eq!(encoder.encode(text), want.encode(text), "{text:?}");
        assert_eq!(
            AprV2Model::encode_text(&path, text),
            Some(want.encode(text))
        );
    }
}
