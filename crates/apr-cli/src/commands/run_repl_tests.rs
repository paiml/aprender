use super::*;
use crate::commands::aliases::resolve_short_name;
use std::io::Cursor;

#[test]
fn family_tag_aliases_resolve_qwen4_and_friends() {
    assert_eq!(
        resolve_short_name("qwen4:35b-a3b").as_deref(),
        Some("hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M")
    );
    assert_eq!(
        resolve_short_name("Qwen4:35B-A3B").as_deref(),
        Some("hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M")
    );
    assert_eq!(
        resolve_short_name("qwen4:35b-a3b-q8").as_deref(),
        Some("hf://unsloth/Qwen4-35B-A3B-GGUF:Q8_0")
    );
    assert_eq!(
        resolve_short_name("qwen3:30b-a3b").as_deref(),
        Some("hf://unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M")
    );
    assert_eq!(
        resolve_short_name("llama3:latest").as_deref(),
        Some("hf://meta-llama/Meta-Llama-3-8B-Instruct")
    );
    assert_eq!(resolve_short_name("qwen4:does-not-exist"), None);
}

#[test]
fn repl_session_formats_turns_and_clears() {
    let mut s = ReplSession::new();
    assert_eq!(s.turn_count(), 0);
    assert_eq!(s.format_turn_prompt("Hello"), "Hello");
    s.record_turn("Hello".into(), "Hi there".into());
    assert_eq!(s.turn_count(), 1);
    let turn2 = s.format_turn_prompt("Follow up");
    assert!(turn2.contains("User: Hello\nAssistant: Hi there\nUser: Follow up"));
    s.clear();
    assert_eq!(s.turn_count(), 0);
    assert_eq!(s.format_turn_prompt("Fresh"), "Fresh");
}

#[test]
fn repl_loop_handles_turns_clear_empty_and_exit() {
    let input = b"\nHello\nSecond\n/clear\nAfterClear\n/exit\nUnreachable\n";
    let mut reader = Cursor::new(&input[..]);
    let mut out = Vec::new();
    let mut seen = Vec::new();

    run_repl_loop(&mut reader, &mut out, |prompt| {
        seen.push(prompt.to_string());
        Ok(format!("echo:{}", seen.len()))
    })
    .expect("repl ok");

    let text = String::from_utf8(out).expect("utf8");
    assert!(text.contains(">>> "), "must emit >>> prompt: {text}");
    assert!(text.contains("echo:1\n"), "got: {text}");
    assert!(
        text.contains("Cleared conversation history.\n"),
        "got: {text}"
    );
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0], "Hello");
    assert!(seen[1].contains("User: Hello\nAssistant: echo:1\nUser: Second"));
    assert_eq!(seen[2], "AfterClear");
}

#[test]
fn repl_loop_handles_eof_and_quit_variants() {
    for cmd in ["/quit\n", "exit\n", "quit\n", ""] {
        let mut reader = Cursor::new(cmd.as_bytes());
        let mut out = Vec::new();
        let mut calls = 0usize;
        run_repl_loop(&mut reader, &mut out, |_| {
            calls += 1;
            Ok("ok".into())
        })
        .expect("clean exit");
        assert_eq!(calls, 0);
    }
}

#[test]
fn repl_loop_propagates_inference_error() {
    let mut reader = Cursor::new(b"boom\n".as_slice());
    let mut out = Vec::new();
    let err = run_repl_loop(&mut reader, &mut out, |_| {
        Err(crate::error::CliError::ValidationFailed("fail".into()))
    })
    .expect_err("must propagate error");
    assert!(err.to_string().contains("fail"));
}
