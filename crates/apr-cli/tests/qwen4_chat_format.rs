//! #8079: `apr run` sends a Qwen4 GGUF the chat format the file carries.
//!
//! The model is 34 KB of made-up weights with one of two Qwen4 chat templates: the published
//! one, or the one a public GGUF build carries. One token is one byte or one mark, so the number
//! of prompt tokens says what the model was sent, and each expected number is counted off a
//! golden rendering of that template.
#![cfg(feature = "inference")]

#[path = "support/tiny_qwen4.rs"]
mod tiny_qwen4;

use std::path::Path;
use std::process::{Command, Output};
use tiny_qwen4::{tokens_of, write_model, Ends};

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
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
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
    let model = write_model(dir.path(), Some(GGUF_TEMPLATE), Ends::AtZ);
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
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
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
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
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
    let model = write_model(dir.path(), None, Ends::Never);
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
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let out = apr_run(&model, &["--prompt", "Hi", "--gpu"]);
    assert!(!out.status.success(), "--gpu must not be dropped");
    let answered = String::from_utf8_lossy(&out.stdout);
    assert!(answered.is_empty(), "{answered}");
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(said.contains("--gpu was requested"), "{said}");
}

/// One row for each option the run would drop.
#[test]
fn each_option_the_decoder_has_not_built_is_refused_by_name() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), None, Ends::Never);
    let cases: [(&[&str], &str); 8] = [
        (&["--repeat-penalty", "1.3"], "--repeat-penalty"),
        (&["--logprobs", "3"], "--logprobs"),
        (&["--json-schema", r#"{"type":"object"}"#], "--json-schema"),
        (&["--grammar", "start: \"a\""], "--grammar"),
        (&["--trace"], "--trace"),
        (&["--trace-steps", "tokenize"], "--trace-steps"),
        (&["--trace-verbose"], "--trace-verbose"),
        (&["--trace-output", "never-written.json"], "--trace-output"),
    ];
    for (flags, named) in cases {
        let mut args = vec!["--prompt", "Hi"];
        args.extend_from_slice(flags);
        let out = apr_run(&model, &args);
        assert!(!out.status.success(), "{named} must not be dropped");
        let answered = String::from_utf8_lossy(&out.stdout);
        assert!(!answered.contains("\"tokens\""), "{answered}");
        let said = String::from_utf8_lossy(&out.stderr);
        let why = format!("{named} is not built for qwen4exp");
        assert!(said.contains(&why), "{named}: {said}");
    }
}

/// Values the greedy decoder already satisfies, and the trace levels that print for Qwen4.
#[test]
fn an_option_that_changes_nothing_is_accepted() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), None, Ends::Never);
    for flags in [
        &["--temperature", "0"][..],
        &["--top-p", "1"],
        &["--top-k", "1"],
        &["--top-k", "0"],
        &["--top-k", "40"],
        &["--seed", "299792458"],
        &["--repeat-penalty", "1.0"],
        &["--repeat-last-n", "8"],
        &["--trace", "--trace-level", "payload"],
    ] {
        let mut args = vec!["--prompt", "Hi"];
        args.extend_from_slice(flags);
        assert_eq!(answer(&model, &args)["completion_tokens"], 4, "{flags:?}");
    }
}

/// The batch loop loads a dense GGUF, which a Qwen4 file is not.
#[test]
fn batch_jsonl_is_refused_by_name() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), None, Ends::Never);
    let prompts = dir.path().join("prompts.jsonl");
    std::fs::write(&prompts, "{\"prompt\":\"Hi\"}\n").expect("write the prompts");
    let out = apr_run(
        &model,
        &["--batch-jsonl", prompts.to_str().expect("utf-8 path")],
    );
    assert!(!out.status.success(), "the batch must be refused");
    let said = String::from_utf8_lossy(&out.stderr);
    let why = "--batch-jsonl is not built for qwen4exp";
    assert!(said.contains(why), "{said}");
}

/// What apr 0.82.0 answers to "Hi" on the file with no end mark.
const TODAY: ([u32; 4], &str) = ([4, 11, 9, 7], "</think>\u{6}\u{4}\u{2}");

#[test]
fn temperature_zero_is_byte_equal_to_the_greedy_answer_of_today() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), None, Ends::Never);
    for flags in [
        &[][..],
        &["--temperature", "0"],
        &[
            "--temperature",
            "0",
            "--seed",
            "7",
            "--top-p",
            "0.5",
            "--top-k",
            "5",
        ],
    ] {
        let mut args = vec!["--prompt", "Hi"];
        args.extend_from_slice(flags);
        let json = answer(&model, &args);
        assert_eq!(json["tokens"], serde_json::json!(TODAY.0), "{flags:?}");
        assert_eq!(json["text"], TODAY.1, "{flags:?}");
    }
}

/// At temperature 100 every token of the 261 is about as likely as any other, so a flag that
/// did not reach the decoder would show: the answer would be the greedy one.
#[test]
fn temperature_top_k_top_p_and_seed_reach_the_decoder() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), None, Ends::Never);
    let hot = |more: &[&str]| {
        let mut args = vec!["--prompt", "Hi", "--temperature", "100"];
        args.extend_from_slice(more);
        answer(&model, &args)["text"].clone()
    };
    let one = hot(&["--top-k", "0", "--seed", "1"]);
    assert_ne!(one, TODAY.1, "--temperature");
    assert_eq!(
        one,
        hot(&["--top-k", "0", "--seed", "1"]),
        "one seed, one text"
    );
    assert_ne!(one, hot(&["--top-k", "0", "--seed", "2"]), "--seed");
    assert_eq!(hot(&["--top-k", "1"]), TODAY.1, "--top-k");
    assert_eq!(hot(&["--top-p", "0.000001"]), TODAY.1, "--top-p");
}

#[test]
fn a_sampling_value_out_of_range_is_refused_by_name() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), None, Ends::Never);
    // Another check of the temperature, for every model, may speak first: the name is what counts.
    for (flag, why) in [
        ("--temperature=-1", "--temperature must be"),
        ("--top-p=5", "--top-p must be between 0 and 1"),
    ] {
        let out = apr_run(&model, &["--prompt", "Hi", flag]);
        assert!(!out.status.success(), "{flag} must not be used");
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(said.contains(why), "{flag}: {said}");
        let answered = String::from_utf8_lossy(&out.stdout);
        assert!(!answered.contains("\"text\""), "{flag}: {answered}");
    }
}
