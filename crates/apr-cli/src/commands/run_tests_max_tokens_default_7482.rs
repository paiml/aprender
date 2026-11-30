// FIRST-RUN U-04 (#7482): a bare `apr run` reply is not cut at 32 tokens. The default
// `--max-tokens` is the context-window ceiling, so generation stops at end-of-turn; an
// explicit `--max-tokens 8` still stops at 8 with stop reason `length`.

/// Parse argv on a 16 MB stack (clap's recursive enum destructuring overflows the default
/// 2 MiB test-thread stack in debug builds, as in run_tests_top_k_default_3754.rs).
fn parse_run_max_tokens(args: &[&'static str]) -> usize {
    let args = args.to_vec();
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            use clap::Parser;
            let cli = crate::Cli::try_parse_from(args).expect("parse");
            match *cli.command {
                crate::Commands::Run { max_tokens, .. } => max_tokens,
                _ => panic!("expected `run`"),
            }
        })
        .expect("spawn parse thread")
        .join()
        .expect("join parse thread")
}

/// done_when, default leg: a bare `apr run` generates past 32 tokens, bounded by the
/// context window (the constant), not by the old 32-token cap.
#[test]
fn run_bare_max_tokens_is_the_context_bound_not_32() {
    let n = parse_run_max_tokens(&["apr", "run", "m.gguf"]);
    assert_eq!(n, crate::commands::run::DEFAULT_MAX_TOKENS);
    assert!(n > 32, "default must not cut a reply at 32 tokens (F-04)");
}

/// done_when, capped leg: an explicit `--max-tokens 8` stays 8.
#[test]
fn run_explicit_max_tokens_eight_is_kept() {
    assert_eq!(parse_run_max_tokens(&["apr", "run", "m.gguf", "--max-tokens", "8"]), 8);
}

/// The JSON stop reason: realizar's EOS-stop (`stop`) is reported as `end-of-turn`; a
/// length cut stays `length`; no finish reason stays absent.
#[test]
fn stop_reason_label_maps_eos_to_end_of_turn() {
    use crate::commands::run::stop_reason_label;
    assert_eq!(stop_reason_label(Some("stop")), Some("end-of-turn"));
    assert_eq!(stop_reason_label(Some("length")), Some("length"));
    assert_eq!(stop_reason_label(None), None);
}
