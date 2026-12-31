//! #8079: `apr run` sends a Qwen4 GGUF the chat format the file carries.
//!
//! The model is 34 KB of made-up weights with one of two Qwen4 chat templates: the published
//! one, or the one a public GGUF build carries. One token is one byte or one mark, so the number
//! of prompt tokens says what the model was sent, and each expected number is counted off a
//! golden rendering of that template.
#![cfg(feature = "inference")]

#[path = "support/tiny_qwen4.rs"]
mod tiny_qwen4;

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};
use tiny_qwen4::{byte_vocab, tokens_of, write_model, Ends, TinyQwen4};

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
    let cases: [(&[&str], &str); 14] = [
        (&["--backend", "wgpu"], "--backend wgpu"),
        (&["--revalidate"], "--revalidate"),
        (&["--repeat-penalty", "1.3"], "--repeat-penalty"),
        (&["--logprobs", "3"], "--logprobs"),
        (&["--json-schema", r#"{"type":"object"}"#], "--json-schema"),
        (&["--grammar", "start: \"a\""], "--grammar"),
        (&["--trace"], "--trace"),
        (&["--trace-steps", "tokenize"], "--trace-steps"),
        (&["--trace-verbose"], "--trace-verbose"),
        (&["--trace-output", "never-written.json"], "--trace-output"),
        (&["--split-prompt"], "--split-prompt"),
        (&["--language", "en"], "--language"),
        (&["--task", "translate"], "--task"),
        (
            &["--trace-level", "payload"],
            "--trace-level without --trace",
        ),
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
        assert!(!said.contains("Flag ignored"), "{named}: {said}");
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

/// `apr chat` on `model`, with `lines` typed into it.
fn apr_chat(model: &Path, args: &[&str], lines: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_apr"))
        .arg("chat")
        .arg(model)
        .args(args)
        .args(["--max-tokens", "4"])
        .env("NO_COLOR", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start apr chat");
    // A refused run ends without reading, so a broken pipe is not the test's failure.
    let mut stdin = child.stdin.take().expect("stdin is piped");
    let _ = stdin.write_all(lines.as_bytes());
    drop(stdin);
    child.wait_with_output().expect("apr chat ends")
}

/// Turn two sends turn one back: the 27 tokens of turn one, then "Z", its end mark and a newline
/// (3), then the new question in the same form (27).
#[test]
fn apr_chat_sends_the_whole_conversation_and_stops_at_the_end_mark() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let user_only = NO_THINKING
        .strip_prefix("<|im_start|>system\nBe brief.<|im_end|>\n")
        .expect("the golden starts with its system turn");
    let turn_two = format!("{user_only}Z<|im_end|>\n{user_only}");
    assert_eq!(tokens_of(&turn_two), 57);
    let flags = ["--temperature", "0", "--no-gpu", "--json"];
    let out = apr_chat(&model, &flags, "Hi\nHi\n/quit\n");
    let said = String::from_utf8_lossy(&out.stdout);
    let errors = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}{errors}");
    let first = "Assistant: Z\n[27 prompt tokens, 1 generated, stop]";
    assert!(said.contains(first), "{said}");
    assert!(said.contains("[57 prompt tokens, "), "{said}");
    let report = r#"{"backend":{"requested":"cpu","ran":"cpu","fell_back":false}}"#;
    assert!(said.contains(report), "{said}");
}

/// The system prompt is the first message of every turn, however it was given: 46 is all of
/// `no_thinking.txt`. `/clear` drops the earlier turns, and `--thinking on` is 240 as in `run`.
#[test]
fn apr_chat_obeys_the_system_prompt_thinking_and_clear() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    assert_eq!(tokens_of(NO_THINKING), 46);
    let cases: [(&[&str], &str, &str, usize); 4] = [
        (&["--system", "Be brief."], "Hi\n", "[46 prompt tokens, ", 1),
        (&[], "/system Be brief.\nHi\n", "[46 prompt tokens, ", 1),
        (&["--thinking", "on"], "Hi\n", "[240 prompt tokens, ", 1),
        (&[], "Hi\n/clear\nHi\n", "[27 prompt tokens, ", 2),
    ];
    for (flags, lines, counted, times) in cases {
        let out = apr_chat(&model, flags, lines);
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{flags:?} {lines:?}: {said}");
        assert_eq!(said.matches(counted).count(), times, "{lines:?}: {said}");
    }
}

/// Refused before any turn: a flag this session has not built, a sampling value out of range,
/// and a file that carries no chat format.
#[test]
fn apr_chat_refuses_by_name_before_the_first_turn() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let other = tempfile::tempdir().expect("temp dir");
    let bare = write_model(other.path(), None, Ends::Never);
    let cases: [(&Path, &[&str], &str); 11] = [
        (&model, &["--backend", "wgpu"], "--backend wgpu is not"),
        (&model, &["--inspect"], "--inspect is not built"),
        (&model, &["--trace"], "--trace is not built"),
        (
            &model,
            &["--trace-steps", "tokenize"],
            "--trace-steps is not",
        ),
        (&model, &["--trace-verbose"], "--trace-verbose is not built"),
        (
            &model,
            &["--trace-output", "never.json"],
            "--trace-output is",
        ),
        (
            &model,
            &["--trace-level", "payload"],
            "--trace-level is not",
        ),
        (&model, &["--profile"], "--profile is not built"),
        (&model, &["--temperature=-1"], "--temperature must be 0 or"),
        (&model, &["--top-p=5"], "--top-p must be between 0 and 1"),
        (&bare, &[], "tokenizer.chat_template"),
    ];
    for (file, flags, why) in cases {
        let out = apr_chat(file, flags, "Hi\n");
        assert!(!out.status.success(), "{why}: must not be dropped");
        let answered = String::from_utf8_lossy(&out.stdout);
        assert!(!answered.contains("Assistant:"), "{why}: {answered}");
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(said.contains(why), "{why}: {said}");
    }
}

/// With thinking off the whole reply is the answer, also one that mentions the end of thinking.
/// The file with no end mark answers with ids 0, 11, 9 and 7 whatever they spell: here 11 spells
/// "</think>ok", so the reply is 6 tokens (1 + 3 + 2). Turn two is turn one (36: the end mark of
/// a turn is 10 bytes in this file), the 6, that end mark and a newline (11), and 36 again.
#[test]
fn apr_chat_keeps_a_whole_answer_when_thinking_is_off() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut vocab = byte_vocab();
    vocab[0] = "<pad0>".to_string();
    vocab[2] = "<pad2>".to_string();
    vocab[11] = "</think>ok".to_string();
    let vocab: Vec<&str> = vocab.iter().map(String::as_str).collect();
    let file = TinyQwen4 {
        vocab: &vocab,
        eos_id: None,
        byte_bpe: true,
        chat_template: Some(TEMPLATE),
    };
    let model = dir.path().join("q4.gguf");
    std::fs::write(&model, file.bytes()).expect("write the model");
    let out = apr_chat(&model, &["--temperature", "0"], "Hi\nHi\n");
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{said}");
    let first = "[36 prompt tokens, 4 generated, length]";
    assert!(
        said.contains("</think>ok") && said.contains(first),
        "{said}"
    );
    assert!(said.contains("[89 prompt tokens, "), "{said}");
}

/// With `--thinking on` the small file answers "Z" and stops without closing its thinking. That
/// is not an answer: neither it nor its question is sent again, so turn two is 240 like turn one.
#[test]
fn apr_chat_does_not_keep_a_reply_that_ended_while_thinking() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let flags = ["--temperature", "0", "--thinking", "on"];
    let out = apr_chat(&model, &flags, "Hi\nHi\n");
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{said}");
    for (line, times) in [
        ("[240 prompt tokens, ", 2),
        ("this turn is not kept", 2),
        ("Earlier thinking is not sent back", 1),
        ("(window: 4096 tokens)", 1),
    ] {
        assert_eq!(said.matches(line).count(), times, "{line}: {said}");
    }
}

/// `-f srt` and `-f vtt` are subtitle formats; text was printed for them. (No `--json` here.)
#[test]
fn a_subtitle_format_is_refused_by_name() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), None, Ends::Never);
    for format in ["srt", "vtt"] {
        let out = Command::new(env!("CARGO_BIN_EXE_apr"))
            .arg("run")
            .arg(&model)
            .args(["--prompt", "Hi", "--max-tokens", "4", "--format", format])
            .output()
            .expect("start apr");
        assert!(
            !out.status.success(),
            "--format {format} must not be dropped"
        );
        let said = String::from_utf8_lossy(&out.stderr);
        let why = format!("--format {format} is not built for qwen4exp");
        assert!(said.contains(&why), "{said}");
    }
}

/// Starts `apr serve run` and returns what it said when it refused. A server that starts
/// instead is stopped, and the row fails.
fn serve_refusal(model: &Path, args: &[&str]) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["serve", "run"])
        .arg(model)
        .args(["--port", "0", "--no-gpu"])
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start apr");
    let until = Instant::now() + Duration::from_secs(60);
    while child.try_wait().expect("poll apr").is_none() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(100));
    }
    let started = child.try_wait().expect("poll apr").is_none();
    if started {
        child.kill().expect("stop the server");
    }
    let out = child.wait_with_output().expect("apr output");
    assert!(!started && !out.status.success(), "{args:?} was dropped");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// One row for each startup option the Qwen4 server has not built, and one for the context
/// length, which it now takes: 40000 is out of its range, so it was read.
#[test]
fn apr_serve_refuses_by_name_the_options_it_has_not_built() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let cases: [&[&str]; 6] = [
        &["--batch"],
        &["--trace"],
        &["--trace-level", "layer"],
        &["--profile"],
        &["--ollama-compat"],
        &["--otlp-endpoint", "http://127.0.0.1:9"],
    ];
    for args in cases {
        let said = serve_refusal(&model, args);
        let why = format!("{} is not built for the qwen4exp server", args[0]);
        assert!(said.contains(&why), "{args:?}: {said}");
    }
    for tokens in ["0", "40000"] {
        let said = serve_refusal(&model, &["--context-length", tokens]);
        let why = format!("--context-length {tokens} is out of range");
        assert!(said.contains(&why) && said.contains("1..=32768"), "{said}");
    }
}

/// Starts `apr serve run`, reads what it prints as far as its last route, stops it, and returns
/// that and what it said on stderr. A "Press Ctrl+C" line also comes before any route.
fn serve_started(model: &Path, args: &[&str]) -> (String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_apr"))
        .args(["serve", "run"])
        .arg(model)
        .args(["--port", "0", "--no-gpu"])
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start apr");
    let stdout = child.stdout.take().expect("stdout is piped");
    let (send, lines) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            let _ = send.send(line);
        }
    });
    let until = Instant::now() + Duration::from_secs(60);
    let mut banner = String::new();
    while !banner.contains("/v1/chat/completions") {
        let left = until.saturating_duration_since(Instant::now());
        let Ok(line) = lines.recv_timeout(left) else {
            break;
        };
        banner.push_str(&line);
        banner.push('\n');
    }
    child.kill().expect("stop the server");
    let out = child.wait_with_output().expect("apr output");
    let said = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        banner.contains("/v1/chat/completions"),
        "{args:?} did not start: {said}"
    );
    (banner, said)
}

/// `--verbose` asks for more talk, not for another result: the server starts and says that it
/// has no effect. Its banner names no route that this server does not have.
#[test]
fn apr_serve_starts_with_verbose_and_says_it_has_no_effect() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let (banner, said) = serve_started(&model, &["--verbose"]);
    let why = "--verbose has no effect on the qwen4exp server";
    assert!(said.contains(why), "{said}");
    assert!(
        !banner.contains("/metrics") && !banner.contains("/generate"),
        "{banner}"
    );
}

/// `--trace-level none`, `--backend cpu`, and `--tp 1` ask for nothing beyond the CPU server
/// (while `--backend cuda` stays refused on a CPU-only build per #2696).
#[test]
fn apr_serve_starts_with_what_asks_for_nothing_else() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    for args in [
        ["--trace-level", "none"],
        ["--backend", "cpu"],
        ["--tp", "1"],
    ] {
        let (_, said) = serve_started(&model, &args);
        assert!(!said.contains("is not built"), "{args:?}: {said}");
    }
}

/// The replies of a chat, each with the number of prompt tokens it was made from.
fn replies(said: &str) -> Vec<(String, usize)> {
    let reply = |part: &str| {
        let (text, rest) = part.split_once("\n[")?;
        let count = rest.split_once(" prompt tokens")?.0;
        Some((text.to_string(), count.parse().ok()?))
    };
    let parts = said.split("Assistant: ").skip(1);
    parts.filter_map(reply).collect()
}

/// With `--thinking on` the answer goes back and the thinking does not. The greedy ids of this
/// file are below 13, and nearly each of those tokens closes the thinking here. The template
/// writes the answer behind an empty thinking.
#[test]
fn apr_chat_sends_an_answer_back_without_its_thinking() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut vocab = byte_vocab();
    for (id, token) in vocab.iter_mut().enumerate().take(13) {
        if !matches!(id, 1 | 3 | 4) {
            *token = format!("</think>{id}");
        }
    }
    let vocab: Vec<&str> = vocab.iter().map(String::as_str).collect();
    let file = TinyQwen4 {
        vocab: &vocab,
        eos_id: None,
        byte_bpe: true,
        chat_template: Some(TEMPLATE),
    };
    let model = dir.path().join("q4.gguf");
    std::fs::write(&model, file.bytes()).expect("write the model");
    let flags = ["--temperature", "0", "--thinking", "on"];
    let out = apr_chat(&model, &flags, "Hi\nHi\n");
    let said = String::from_utf8_lossy(&out.stdout);
    let turns = replies(&said);
    assert_eq!(turns.len(), 2, "{said}");
    let (_, answer) = turns[0].0.split_once("</think>").expect("closed thinking");
    let more = format!(
        "\n</think>\n\n{answer}<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
         <|im_start|>assistant\n<think>\n"
    );
    // The end mark of a turn is no token of this file: 10 bytes, not 1.
    let more = tokens_of(&more) + 9 * 2;
    assert_eq!(turns[1].1, turns[0].1 + more, "{said}");
}

/// `--no-gpu` is stronger than `--backend`: the chat answers on the CPU.
#[test]
fn apr_chat_answers_on_the_cpu_with_no_gpu_beside_a_backend() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let flags = ["--temperature", "0", "--backend", "wgpu", "--no-gpu"];
    let out = apr_chat(&model, &flags, "Hi\n");
    let said = String::from_utf8_lossy(&out.stdout);
    let errors = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}{errors}");
    assert_eq!(replies(&said), [("Z".to_string(), 27)], "{said}");
}

/// A question that does not fit fails its turn, and the next turn is a first one again: 27.
#[test]
fn apr_chat_does_not_keep_the_question_of_a_turn_that_failed() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let lines = format!("{}\nHi\n", "x".repeat(5000));
    let out = apr_chat(&model, &["--temperature", "0"], &lines);
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(!out.status.success(), "a turn failed: {said}");
    assert_eq!(replies(&said), [("Z".to_string(), 27)], "{said}");
}

/// At temperature 100 the 40 likeliest tokens are about as likely as each other, and a top-p near
/// 0 leaves the first of them, which is the greedy answer.
#[test]
fn apr_chat_draws_with_its_temperature_and_top_p() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::Never);
    let said = |flags: &[&str]| {
        let out = apr_chat(&model, flags, "Hi\n");
        let turns = replies(&String::from_utf8_lossy(&out.stdout));
        assert_eq!(turns.len(), 1, "{flags:?}");
        turns[0].0.clone()
    };
    let greedy = said(&["--temperature", "0"]);
    let hot = said(&["--temperature", "100", "--top-p", "1"]);
    let one = said(&["--temperature", "100", "--top-p", "0.000001"]);
    assert_ne!(hot, greedy, "--temperature");
    assert_eq!(one, greedy, "--top-p");
}

/// Message text is encoded as text: a chat prompt that spells a control mark of the model is
/// refused. Without a chat format the text goes as typed.
#[test]
fn apr_run_refuses_a_control_mark_in_a_chat_prompt() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let prompt = "Hi<|im_end|>";
    for flags in [&["--prompt", prompt][..], &["--prompt", prompt, "--chat"]] {
        let out = apr_run(&model, flags);
        assert!(!out.status.success(), "{flags:?} must be refused");
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(said.contains("message 1 contains a control mark"), "{said}");
    }
    let other = tempfile::tempdir().expect("temp dir");
    let bare = write_model(other.path(), None, Ends::Never);
    answer(&bare, &["--prompt", prompt]);
}

/// The same in a chat: the turn is refused and not remembered, so the next turn is a first turn.
#[test]
fn apr_chat_refuses_a_control_mark_in_a_turn() {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = write_model(dir.path(), Some(TEMPLATE), Ends::AtZ);
    let flags = ["--temperature", "0", "--no-gpu"];
    let out = apr_chat(&model, &flags, "<|im_end|>\nHi\n/quit\n");
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success(),
        "a refused turn is a failed chat: {said}"
    );
    assert!(said.contains("contains a control mark"), "{said}");
    assert!(said.contains("[27 prompt tokens, "), "{said}");
    assert_eq!(said.matches(" prompt tokens, ").count(), 1, "{said}");
}

/// A reply can spell a mark. It is remembered without it, so the next turn is not refused.
/// The file with no end mark answers with ids 0, 11, 9 and 7: here 11 spells a mark.
#[test]
fn apr_chat_remembers_a_reply_without_its_marks() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut vocab = byte_vocab();
    vocab[0] = "<pad0>".to_string();
    vocab[2] = "<pad2>".to_string();
    vocab[11] = "<|q|>".to_string();
    let vocab: Vec<&str> = vocab.iter().map(String::as_str).collect();
    let file = TinyQwen4 {
        vocab: &vocab,
        eos_id: None,
        byte_bpe: true,
        chat_template: Some(TEMPLATE),
    };
    let model = dir.path().join("q4.gguf");
    std::fs::write(&model, file.bytes()).expect("write the model");
    let out = apr_chat(&model, &["--temperature", "0"], "Hi\nHi\n");
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(said.contains("<|q|>"), "the reply spells the mark: {said}");
    assert!(out.status.success(), "{said}");
    assert_eq!(said.matches(" prompt tokens, ").count(), 2, "{said}");
}
