//! `run_batch_apr` loads its tokenizers once; every row must read as if each prompt loaded them.

use super::{
    clean_model_output, decode_apr_tokens, decode_apr_tokens_with, dense_cpu,
    find_fallback_tokenizer, keep_loaded, run_batch_apr, run_batch_loop, AprDecoder,
    BatchInferenceConfig, BatchModel, BatchStats,
};
use crate::apr::{AprV2Model, BpeTokenizer, TextEncoder};
use std::collections::HashMap;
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
fn per_prompt_batch(
    config: &BatchInferenceConfig,
    input: impl std::io::BufRead,
) -> (Vec<u8>, BatchStats) {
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
        input,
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
    let decoder = AprDecoder::default();
    for ids in [&[][..], &[0], &[2, 4, 5, 3], &[9, 8, 7, 200, u32::MAX]] {
        let want = reference_decode(path, ids);
        assert_eq!(
            decode_apr_tokens_with(decoder.tokenizer(path), ids),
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
        let (want_out, want_stats) = per_prompt_batch(&config, input.as_bytes());
        let got = rows(&out, &stats);
        assert_eq!(got, rows(&want_out, &want_stats), "{name}");
        assert_eq!(got.1[0], TEXTS.len() + 1, "{name}");
        generated += stats.total_tokens_generated;
    }
    assert!(generated > 0, "no case reached the decoder");
}

/// Three prompts, one per read. `file` is missing while the first one is processed.
struct HiddenDuringFirstPrompt {
    file: PathBuf,
    line: Vec<u8>,
    next: usize,
}

impl HiddenDuringFirstPrompt {
    fn new(file: PathBuf) -> Self {
        Self {
            file,
            line: Vec::new(),
            next: 0,
        }
    }
}

impl std::io::Read for HiddenDuringFirstPrompt {
    fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
        unreachable!("the batch reads through BufRead")
    }
}

impl std::io::BufRead for HiddenDuringFirstPrompt {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.line.is_empty() && self.next < 3 {
            let away = self.file.with_extension("away");
            match self.next {
                0 => std::fs::rename(&self.file, &away)?,
                1 => std::fs::rename(&away, &self.file)?,
                _ => {},
            }
            let task_id = format!("t{}", self.next);
            let prompt = serde_json::json!({"prompt": "abab us", "task_id": task_id});
            self.line = format!("{prompt}\n").into_bytes();
            self.next += 1;
        }
        Ok(&self.line)
    }

    fn consume(&mut self, amount: usize) {
        self.line.drain(..amount);
    }
}

#[test]
fn a_tokenizer_that_fails_to_load_once_is_tried_again_for_the_next_prompt() {
    // Without the model file no prompt encodes; without the sibling the reply is decoded by the
    // embedded tokenizer.
    for (hidden, successful) in [("model.apr", 2), ("tokenizer.json", 3)] {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("model.apr");
        std::fs::write(&path, apr_with_metadata(BPE)).expect("write model");
        std::fs::write(dir.path().join("tokenizer.json"), SIBLING).expect("write tokenizer");

        let config = config(path);
        let prompts = || HiddenDuringFirstPrompt::new(dir.path().join(hidden));
        let mut out = Vec::new();
        let stats = run_batch_apr(&config, prompts(), &mut out).expect("batch");
        let (want_out, want_stats) = per_prompt_batch(&config, prompts());
        let got = rows(&out, &stats);
        assert_eq!(got, rows(&want_out, &want_stats), "{hidden}");
        assert_eq!(got.1[..2], [3, successful], "{hidden}");
        let text = |row: usize| got.0[row]["text"].as_str().expect("text").to_string();
        assert_eq!(text(1), text(2), "{hidden}");
        assert_ne!(text(0), text(1), "{hidden}");
    }
}

#[test]
fn a_decoder_with_no_tokenizer_yet_looks_again() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("model.apr");
    let decoder = AprDecoder::default();
    assert!(decoder.tokenizer(&path).is_none(), "no file at all");
    std::fs::write(&path, apr_with_metadata(BPE)).expect("write model");
    let embedded = decoder.tokenizer(&path).expect("embedded").decode(&[3]);
    std::fs::write(dir.path().join("tokenizer.json"), SIBLING).expect("write tokenizer");
    let sibling = decoder.tokenizer(&path).expect("sibling").decode(&[3]);
    assert_eq!((embedded.as_str(), sibling.as_str()), ("abab", "u"));
    // Both are loaded now, and stay.
    std::fs::remove_file(&path).expect("remove model");
    std::fs::remove_file(dir.path().join("tokenizer.json")).expect("remove tokenizer");
    assert_eq!(decoder.tokenizer(&path).expect("kept").decode(&[3]), "u");
}

/// The encoder of a sibling tokenizer.json as it was read before: vocabulary, rules, specials.
#[allow(clippy::type_complexity)]
fn reference_sibling_encoder(
    content: &str,
) -> Option<(
    HashMap<String, u32>,
    Vec<(String, String)>,
    HashMap<String, u32>,
)> {
    let json: serde_json::Value = serde_json::from_str(content).ok()?;
    let vocab_obj = json.get("model")?.get("vocab")?;
    let vocab_map = vocab_obj.as_object()?;
    let token_to_id = vocab_map
        .iter()
        .filter_map(|(token, id)| Some((token.clone(), id.as_u64()? as u32)))
        .collect();
    let special_tokens = json
        .get("added_tokens")
        .and_then(|arr| arr.as_array())
        .map(|tokens| {
            tokens
                .iter()
                .filter_map(|t| {
                    let content = t.get("content")?.as_str()?;
                    let id = t.get("id")?.as_u64()? as u32;
                    Some((content.to_string(), id))
                })
                .collect()
        })
        .unwrap_or_default();
    let merges = json.get("model")?.get("merges")?.as_array()?;
    let merge_rules = merges
        .iter()
        .filter_map(|m| {
            let s = m.as_str()?;
            let parts: Vec<&str> = s.splitn(2, ' ').collect();
            if parts.len() == 2 {
                Some((parts[0].to_string(), parts[1].to_string()))
            } else {
                None
            }
        })
        .collect();
    Some((token_to_id, merge_rules, special_tokens))
}

#[test]
fn a_sibling_tokenizer_json_is_read_as_before() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("model.safetensors");
    std::fs::write(&path, b"").expect("write");
    let mut readable = 0;
    for content in [
        SIBLING,
        "",
        "{",
        "[]",
        "{}",
        r#"{"model": 3}"#,
        r#"{"model": {"merges": []}}"#,
        r#"{"model": {"vocab": ["a"], "merges": []}}"#,
        r#"{"model": {"vocab": {"a": 0}}}"#,
        r#"{"model": {"vocab": {"a": 0}, "merges": {}}}"#,
        r#"{"model": {"vocab": {}, "merges": []}}"#,
        // An id that is no u64, one that does not fit u32, and rules of every odd form.
        r#"{"model": {"vocab": {"a": 0, "b": -1, "c": "2", "d": 4294967297},
            "merges": ["a b", "ab", "a b c", " a", "a ", " ", "", 7, ["a", "b"], null, "a  b"]}}"#,
        r#"{"model": {"vocab": {"a": 0}, "merges": []}, "added_tokens": {"content": "x", "id": 1}}"#,
        r#"{"model": {"vocab": {"a": 0}, "merges": []}, "added_tokens": [
            {"content": "x", "id": 1}, {"content": "x", "id": 2}, {"id": 3}, {"content": "y"},
            {"content": 4, "id": 4}, {"content": "z", "id": -5}, 6, null]}"#,
    ] {
        std::fs::write(dir.path().join("tokenizer.json"), content).expect("write");
        let got = AprV2Model::load_text_encoder(&path).map(|encoder| match encoder {
            TextEncoder::Bpe(t) => {
                assert!(t.id_to_token.is_empty() && t.bos_id.is_none() && t.eos_id.is_none());
                (t.token_to_id, t.merge_rules, t.special_tokens)
            },
            TextEncoder::SentencePiece(_) => unreachable!("a sibling is BPE"),
        });
        readable += usize::from(got.is_some());
        assert_eq!(got, reference_sibling_encoder(content), "{content}");
    }
    assert_eq!(readable, 5);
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

/// The case table that Lean checks too, at the end of `Theorems/Inference/LoadedOnce.lean`.
#[test]
fn keep_loaded_gives_the_proved_cases() {
    let table = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../aprender-contracts-staging/lean/",
        "ProvableContracts/Theorems/Inference/LoadedOnce.lean"
    );
    let text = std::fs::read_to_string(table).expect("case table");
    let mut seen = 0;
    for line in text.lines().filter(|l| l.starts_with("  ([")) {
        let lists: Vec<Vec<usize>> = line
            .split('[')
            .skip(1)
            .map(|list| list.split(']').next().unwrap_or(""))
            .map(|list| {
                list.split(',')
                    .filter_map(|x| x.trim().parse().ok())
                    .collect()
            })
            .collect();
        let cell = std::cell::OnceCell::new();
        let mut loads = 0;
        // What each prompt works with; 0 is "nothing", as in the table.
        let used: Vec<usize> = lists[0]
            .iter()
            .map(|&outcome| {
                let kept = keep_loaded(&cell, || {
                    loads += 1;
                    (outcome != 0).then_some(outcome)
                });
                kept.copied().unwrap_or(0)
            })
            .collect();
        assert_eq!(used, lists[1], "{line}");
        assert_eq!(vec![loads], lists[2], "{line}");
        seen += 1;
    }
    assert_eq!(seen, 5, "not every case was read");
}
