use super::*;
use clap::CommandFactory;
use std::collections::HashSet;
use std::path::Path;

/// Source and example files that print runnable CLI commands to users.
const PRINTED_COMMAND_FILES: &[&str] = &[
    "examples/full_transpilation.rs",
    "src/oracle/recommender.rs",
    "src/oracle/cookbook/recipes.rs",
    "src/cli/workflow.rs",
    "src/cli/pipeline_cmds.rs",
    "src/cli/pipeline_cmds_transpile.rs",
    "src/cli/pipeline_cmds_optimize.rs",
    "src/cli/pipeline_cmds_validate.rs",
    "src/cli/pipeline_cmds_build.rs",
    "src/stack/drift.rs",
];

fn truncate_command(raw: &str) -> &str {
    let mut end = raw.len();
    for delim in ["\"", "`", "'", "\\n"] {
        if let Some(idx) = raw.find(delim) {
            end = end.min(idx);
        }
    }
    &raw[..end]
}

fn extract_first_quoted(line: &str) -> Option<&str> {
    let start = line.find('"')? + 1;
    let rest = &line[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn strip_program_prefix(line: &str) -> Option<&str> {
    for prefix in ["aprender-orchestrate ", "batuta "] {
        if let Some(idx) = line.find(prefix) {
            return Some(&line[idx + prefix.len()..]);
        }
    }
    None
}

fn extract_printed_commands(
    text: &str,
    subcommands: &HashSet<String>,
) -> Vec<(usize, Vec<String>)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];
        let start_line = i + 1;
        i += 1;

        if line.trim_start().starts_with("//") {
            continue;
        }
        let Some(after) = strip_program_prefix(line) else {
            continue;
        };

        let raw = truncate_command(after);
        let Some(first) = raw.split_whitespace().next() else {
            continue;
        };
        if !subcommands.contains(first) {
            continue;
        }

        let mut cmd = raw.to_string();
        while cmd.trim_end().ends_with('\\') {
            cmd = cmd.trim_end().trim_end_matches('\\').trim_end().to_string();
            if let Some(next_line) = lines.get(i) {
                let cont = extract_first_quoted(next_line).unwrap_or(next_line).trim();
                cmd.push(' ');
                cmd.push_str(cont);
                i += 1;
            } else {
                break;
            }
        }

        for sep in [" | ", " && ", " ; ", " # "] {
            if let Some((head, _)) = cmd.split_once(sep) {
                cmd = head.to_string();
            }
        }

        if cmd.contains('[') || cmd.contains('<') || cmd.contains('{') {
            continue;
        }

        let args: Vec<String> =
            cmd.split_whitespace().map(|tok| tok.trim_matches('"').to_string()).collect();
        if !args.is_empty() {
            out.push((start_line, args));
        }
    }

    out
}

#[test]
fn every_printed_command_parses_with_cli() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let subcommands: HashSet<String> =
        Cli::command().get_subcommands().map(|sub| sub.get_name().to_string()).collect();
    let mut checked = 0;

    for rel in PRINTED_COMMAND_FILES {
        let path = root.join(rel);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
        for (line_no, args) in extract_printed_commands(&text, &subcommands) {
            let argv = std::iter::once("aprender-orchestrate".to_string()).chain(args.clone());
            if let Err(err) = Cli::try_parse_from(argv) {
                panic!("{rel}:{line_no}: printed command failed to parse: {:?}\n{err}", args);
            }
            checked += 1;
        }
    }

    assert!(checked >= 30, "expected at least 30 printed commands, only checked {checked}");
}

#[test]
fn rejected_invalid_pipeline_cli_invocations_do_not_parse() {
    let invalid: &[&[&str]] = &[
        &["aprender-orchestrate", "transpile", "--input", "in.py", "--output", "out"],
        &["aprender-orchestrate", "transpile", "--source", "my_project.py", "--output", "out"],
        &["aprender-orchestrate", "transpile", "sklearn_model.py", "--output", "src/model.rs"],
        &["aprender-orchestrate", "optimize", "--enable-gpu", "--enable-simd", "rust_project"],
        &["aprender-orchestrate", "validate", "--trace-syscalls", "rust_project"],
        &["aprender-orchestrate", "build", "--release", "rust_project"],
    ];

    for argv in invalid {
        assert!(
            Cli::try_parse_from(argv.iter().copied()).is_err(),
            "expected invalid CLI invocation to fail parsing: {argv:?}"
        );
    }
}
