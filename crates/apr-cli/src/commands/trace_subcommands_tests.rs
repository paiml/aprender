use crate::{rewrite_trace_dashdash, Cli, Commands, TraceSubcommand};
use clap::Parser;
use std::path::PathBuf;

/// Parse argv on a 16 MB stack (clap's recursive enum destructuring overflows the default
/// 2 MiB test-thread stack in debug builds).
fn parse_cli(args: Vec<String>) -> Cli {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || Cli::try_parse_from(args).expect("parse cli"))
        .expect("spawn parse thread")
        .join()
        .expect("join parse thread")
}

fn argv(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn trace_parses_bare_model_and_all_subcommands() {
    // 1. Backwards-compatible bare model path
    let bare = parse_cli(argv(&["apr", "trace", "model.gguf"]));
    match *bare.command {
        Commands::Trace {
            subcommand: None,
            file: Some(f),
            ..
        } => assert_eq!(f.to_path_buf(), PathBuf::from("model.gguf")),
        other => panic!("unexpected bare parse: {other:?}"),
    }

    // 2. Explicit `apr trace model <file>`
    let model = parse_cli(argv(&["apr", "trace", "model", "model.gguf"]));
    match &*model.command {
        Commands::Trace { subcommand, .. } => match subcommand.as_deref() {
            Some(TraceSubcommand::Model { file, .. }) => {
                assert_eq!(file.to_path_buf(), PathBuf::from("model.gguf"));
            }
            other => panic!("unexpected model parse: {other:?}"),
        },
        other => panic!("unexpected model parse: {other:?}"),
    }

    // 3. `apr trace exec -- echo hi`
    let exec = parse_cli(argv(&["apr", "trace", "exec", "--", "echo", "hi"]));
    match &*exec.command {
        Commands::Trace { subcommand, .. } => match subcommand.as_deref() {
            Some(TraceSubcommand::Exec { cmd }) => {
                let s: Vec<&str> = cmd.iter().map(|c| c.as_str()).collect();
                assert_eq!(s, vec!["echo", "hi"]);
            }
            other => panic!("unexpected exec parse: {other:?}"),
        },
        other => panic!("unexpected exec parse: {other:?}"),
    }

    // 4. `apr trace syscall -- echo hi`
    let sys = parse_cli(argv(&["apr", "trace", "syscall", "--", "echo", "hi"]));
    match &*sys.command {
        Commands::Trace { subcommand, .. } => match subcommand.as_deref() {
            Some(TraceSubcommand::Syscall { cmd }) => {
                let s: Vec<&str> = cmd.iter().map(|c| c.as_str()).collect();
                assert_eq!(s, vec!["echo", "hi"]);
            }
            other => panic!("unexpected syscall parse: {other:?}"),
        },
        other => panic!("unexpected syscall parse: {other:?}"),
    }

    // 5. `apr trace attach 1234`
    let att = parse_cli(argv(&["apr", "trace", "attach", "1234"]));
    match &*att.command {
        Commands::Trace { subcommand, .. } => match subcommand.as_deref() {
            Some(TraceSubcommand::Attach { pid }) => assert_eq!(*pid, 1234),
            other => panic!("unexpected attach parse: {other:?}"),
        },
        other => panic!("unexpected attach parse: {other:?}"),
    }
}

#[test]
fn trace_dashdash_rewrites_to_exec_and_parses() {
    let rewritten = rewrite_trace_dashdash(argv(&["apr", "trace", "--", "echo", "hi"]));
    assert_eq!(rewritten, vec!["apr", "trace", "exec", "--", "echo", "hi"]);
    let cli = parse_cli(rewritten);
    match &*cli.command {
        Commands::Trace { subcommand, .. } => {
            assert!(matches!(
                subcommand.as_deref(),
                Some(TraceSubcommand::Exec { .. })
            ));
        }
        other => panic!("unexpected dashdash parse: {other:?}"),
    }
}

#[test]
fn extract_model_paths_only_extracts_bare_and_model_subcommand() {
    let bare = parse_cli(argv(&["apr", "trace", "m.apr"]));
    assert_eq!(
        crate::extract_model_paths(&bare.command),
        vec![PathBuf::from("m.apr")]
    );
    let model = parse_cli(argv(&["apr", "trace", "model", "m.apr"]));
    assert_eq!(
        crate::extract_model_paths(&model.command),
        vec![PathBuf::from("m.apr")]
    );
    let exec = parse_cli(argv(&["apr", "trace", "exec", "--", "echo", "hi"]));
    assert!(crate::extract_model_paths(&exec.command).is_empty());
    let att = parse_cli(argv(&["apr", "trace", "attach", "42"]));
    assert!(crate::extract_model_paths(&att.command).is_empty());
}

#[test]
fn trace_existing_file_named_like_subcommand_routes_to_model() {
    let dir = std::env::temp_dir().join(format!("apr-trace-subcmd-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let exec_file = dir.join("exec");
    std::fs::write(&exec_file, b"stub").expect("write stub file");
    let exec_str = exec_file.to_string_lossy().into_owned();

    // Direct file path with basename `exec` is not a bare subcommand keyword; parses as bare file.
    let direct = parse_cli(rewrite_trace_dashdash(argv(&["apr", "trace", &exec_str])));
    assert_eq!(
        crate::extract_model_paths(&direct.command),
        vec![exec_file.clone()]
    );

    // Bare `apr trace exec` when a file named `exec` exists in cwd rewrites to `apr trace model exec`.
    let rewritten = crate::rewrite_trace_dashdash_with(argv(&["apr", "trace", "exec"]), |p| {
        p == "exec" && exec_file.is_file()
    });
    assert_eq!(rewritten, vec!["apr", "trace", "model", "exec"]);
    let cli = parse_cli(rewritten);
    match &*cli.command {
        Commands::Trace { subcommand, .. } => match subcommand.as_deref() {
            Some(TraceSubcommand::Model { file, .. }) => {
                assert_eq!(file.to_path_buf(), PathBuf::from("exec"));
            }
            other => panic!("expected Model subcommand, got: {other:?}"),
        },
        other => panic!("expected Trace command, got: {other:?}"),
    }

    // `apr trace exec -- echo hi` is NOT rewritten to model even if a file named `exec` exists.
    let kept = crate::rewrite_trace_dashdash_with(
        argv(&["apr", "trace", "exec", "--", "echo", "hi"]),
        |_| true,
    );
    assert_eq!(kept, vec!["apr", "trace", "exec", "--", "echo", "hi"]);

    // Leading global flags (`--verbose`, `--quiet`) still disambiguate `trace exec` -> `model`.
    let verbose_rewritten =
        crate::rewrite_trace_dashdash_with(argv(&["apr", "--verbose", "trace", "exec"]), |p| {
            p == "exec"
        });
    assert_eq!(
        verbose_rewritten,
        vec!["apr", "--verbose", "trace", "model", "exec"]
    );
    let verbose_cli = parse_cli(verbose_rewritten);
    match &*verbose_cli.command {
        Commands::Trace { subcommand, .. } => {
            assert!(matches!(
                subcommand.as_deref(),
                Some(TraceSubcommand::Model { file, .. }) if file.to_path_buf() == PathBuf::from("exec")
            ));
        }
        other => panic!("expected Trace Model after --verbose, got: {other:?}"),
    }

    // `apr trace attach 1234` stays `Attach { pid: 1234 }` even when a file named `attach` exists.
    let attach_kept =
        crate::rewrite_trace_dashdash_with(argv(&["apr", "trace", "attach", "1234"]), |p| {
            p == "attach"
        });
    assert_eq!(attach_kept, vec!["apr", "trace", "attach", "1234"]);
    let attach_cli = parse_cli(attach_kept);
    match &*attach_cli.command {
        Commands::Trace { subcommand, .. } => {
            assert!(matches!(
                subcommand.as_deref(),
                Some(TraceSubcommand::Attach { pid: 1234 })
            ));
        }
        other => panic!("expected Trace Attach, got: {other:?}"),
    }

    let _ = std::fs::remove_dir_all(&dir);
}
