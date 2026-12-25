//! #8079: `apr run` sends a Qwen4 GGUF the chat format the file carries.
//!
//! The model is 34 KB of made-up weights with one of two Qwen4 chat templates: the published
//! one, or the one a public GGUF build carries. One token is one byte or one mark, so the number
//! of prompt tokens says what the model was sent, and each expected number is counted off a
//! golden rendering of that template.
#![cfg(feature = "inference")]

#[path = "support/tiny_qwen4.rs"]
mod tiny_qwen4;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tiny_qwen4::{byte_vocab, TinyQwen4};

/// The published template, the one the golden renderings were made from.
const TEMPLATE: &str =
    include_str!("../../aprender-core/src/text/chat_template/golden/qwen4_exp/chat_template.jinja");
/// System "Be brief.", user "Hi", thinking off.
const NO_THINKING: &str =
    include_str!("../../aprender-core/src/text/chat_template/golden/qwen4_exp/no_thinking.txt");
/// The same two messages with thinking on.
const THINKING: &str = include_str!(
    "../../aprender-core/src/text/chat_template/golden/qwen4_exp/default_system_user.txt"
);
/// The template a public Qwen4 GGUF carries: it reads its messages with `.get`.
const GGUF_TEMPLATE: &str =
    include_str!("../../aprender-serve/tests/fixtures/qwen4_gguf_unsloth/chat_template.jinja");
/// Its rendering of user "Hi", thinking off.
const GGUF_NO_THINKING: &str =
    include_str!("../../aprender-serve/tests/fixtures/qwen4_gguf_unsloth/no_thinking.txt");
/// The same message with thinking on.
const GGUF_THINKING: &str =
    include_str!("../../aprender-serve/tests/fixtures/qwen4_gguf_unsloth/thinking.txt");

/// One token per mark and one per other byte: what the file makes of a golden rendering.
fn tokens_of(golden: &str) -> usize {
    let mut rest = golden.to_string();
    let mut marks = 0;
    for mark in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
        marks += rest.matches(mark).count();
        rest = rest.replace(mark, "");
    }
    marks + rest.len()
}

/// How an answer of the made-up model can end.
enum Ends {
    /// The published template's short prompt is answered "Z" and then `<|endoftext|>`, an end
    /// mark that is not the file's declared end token (`<|im_end|>`): three strings no prompt
    /// uses are traded.
    AtZ,
    /// The file has no end mark and declares none, so only the budget ends an answer.
    Never,
}

/// Write a model file.
fn model(dir: &Path, chat_template: Option<&str>, ends: Ends) -> PathBuf {
    let mut vocab = byte_vocab();
    match ends {
        Ends::AtZ => {
            vocab.swap(0, 95);
            vocab.swap(95, 11);
        }
        Ends::Never => {
            vocab[0] = "<pad0>".to_string();
            vocab[2] = "<pad2>".to_string();
        }
    }
    let vocab: Vec<&str> = vocab.iter().map(String::as_str).collect();
    let file = TinyQwen4 {
        vocab: &vocab,
        eos_id: matches!(ends, Ends::AtZ).then_some(2),
        byte_bpe: true,
        chat_template,
    };
    let path = dir.join("q4.gguf");
    std::fs::write(&path, file.bytes()).expect("write the model");
    path
}

fn apr_run(model: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_apr"))
        .arg("run")
        .arg(model)
        .args(args)
        .args(["--max-tokens", "4", "--json"])
        .output()
        .expect("start apr")
}

fn answer(model: &Path, args: &[&str]) -> serde_json::Value {
    let out = apr_run(model, args);
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{args:?}: {said}");
    serde_json::from_slice(&out.stdout).expect("apr run --json prints one JSON object")
}

/// 27 is `no_thinking.txt` without its system turn: the five marks `<|im_start|>` (twice),
/// `<|im_end|>`, `<think>`, `</think>` and the 22 bytes between them.
#[test]
fn chat_with_thinking_off_sends_the_golden_prompt_and_stops_at_the_end_mark() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let user_only = NO_THINKING
        .strip_prefix("<|im_start|>system\nBe brief.<|im_end|>\n")
        .expect("the golden starts with its system turn");
    assert_eq!(tokens_of(user_only), 27);
    let json = answer(&model, &["--prompt", "Hi", "--chat", "--thinking", "off"]);
    assert_eq!(json["prompt_tokens"], 27);
    assert_eq!(json["text"], "Z");
    assert_eq!(json["completion_tokens"], 1);
    assert_eq!(json["finish_reason"], "stop");
    assert_eq!(json["stop_reason"], "end-of-turn");
}

/// The GGUF build's template, user "Hi": 64 is its `no_thinking.txt` (seven marks, 57 bytes).
/// Its `thinking.txt` is 64 too, so on and off are told apart by the published template.
#[test]
fn the_template_a_public_gguf_carries_is_rendered() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = model(dir.path(), Some(GGUF_TEMPLATE), Ends::AtZ);
    for (thinking, golden) in [("off", GGUF_NO_THINKING), ("on", GGUF_THINKING)] {
        assert_eq!(tokens_of(golden), 64);
        let json = answer(
            &model,
            &["--prompt", "Hi", "--chat", "--thinking", thinking],
        );
        assert_eq!(json["prompt_tokens"], 64, "--thinking {thinking}");
    }
}

/// As for every GGUF family, the file's format is used without `--chat` too, and `-i` is read.
#[test]
fn a_prompt_from_a_file_goes_in_the_chat_format_without_the_flag() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let prompt = dir.path().join("prompt.txt");
    std::fs::write(&prompt, "Hi").expect("write the prompt");
    let prompt = prompt.to_str().expect("utf-8 temp path");
    let json = answer(&model, &["-i", prompt]);
    assert_eq!(json["prompt_tokens"], 27);
    assert_eq!(json["text"], "Z");
}

/// With thinking on, the template adds its effort line: `default_system_user.txt` without the
/// caller's "Be brief.".
#[test]
fn thinking_on_reaches_the_template() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let expected = tokens_of(&THINKING.replace("\n\nBe brief.", ""));
    assert_eq!(expected, 240);
    let json = answer(&model, &["--prompt", "Hi", "--thinking", "on"]);
    assert_eq!(json["prompt_tokens"], expected);
}

/// Without a chat format the text goes as typed ("Hi" is 2 tokens), and `--chat` is refused by
/// name: apr has no built-in Qwen4 format, and the family table would send the Llama-2 one.
#[test]
fn a_file_without_a_chat_format_is_sent_the_text_and_refuses_chat() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = model(dir.path(), None, Ends::Never);
    let json = answer(&model, &["--prompt", "Hi"]);
    assert_eq!(json["prompt_tokens"], 2);
    assert_eq!(json["completion_tokens"], 4);
    assert_eq!(json["finish_reason"], "length");
    let out = apr_run(&model, &["--prompt", "Hi", "--chat"]);
    assert!(!out.status.success(), "--chat must not be dropped");
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        said.contains("--chat") && said.contains("tokenizer.chat_template"),
        "{said}"
    );
}

/// A build without a GPU backend refuses `--gpu` by name and generates nothing. This is apr's
/// general refusal, made before the load: no test here runs the CUDA way.
#[cfg(not(any(feature = "cuda", feature = "wgpu")))]
#[test]
fn gpu_on_a_build_without_a_backend_is_refused_by_name() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let out = apr_run(&model, &["--prompt", "Hi", "--gpu"]);
    assert!(!out.status.success(), "--gpu must not be dropped");
    let answered = String::from_utf8_lossy(&out.stdout);
    assert!(answered.is_empty(), "{answered}");
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(said.contains("--gpu was requested"), "{said}");
}
