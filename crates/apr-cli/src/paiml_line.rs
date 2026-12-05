//! #7667 — every `--help` and `--version` ends with one bare `paiml.com` line.
//!
//! Pure string work: no network, no I/O (contract C2).

use clap::{Command, CommandFactory, FromArgMatches};

/// The bare closing line (contract C1).
pub const PAIML_LINE: &str = "paiml.com";

fn join(existing: Option<String>) -> String {
    match existing {
        Some(text) if !text.is_empty() => format!("{text}\n\n{PAIML_LINE}"),
        _ => PAIML_LINE.to_string(),
    }
}

/// Append the line to the help of `cmd` and, recursively, of every subcommand.
#[must_use]
pub fn with_paiml_line(cmd: Command) -> Command {
    let short = join(cmd.get_after_help().map(ToString::to_string));
    let long = cmd.get_after_long_help().map(|l| join(Some(l.to_string())));
    let cmd = cmd.after_help(short);
    let cmd = match long {
        Some(l) => cmd.after_long_help(l),
        None => cmd,
    };
    cmd.mut_subcommands(with_paiml_line)
}

/// Like `Parser::parse`, but with the closing line on every help screen.
pub fn parse_with_paiml_line<P: CommandFactory + FromArgMatches>() -> P {
    let mut matches = with_paiml_line(P::command()).get_matches();
    match P::from_arg_matches_mut(&mut matches) {
        Ok(parsed) => parsed,
        Err(e) => e.exit(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cli;

    /// The full `Cli` command tree is deep; build it on a roomy stack.
    fn big_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .stack_size(512 * 1024 * 1024)
            .spawn(f)
            .expect("spawn")
            .join()
            .expect("join")
    }

    fn walk(cmd: &Command, out: &mut Vec<Command>) {
        out.push(cmd.clone());
        for s in cmd.get_subcommands() {
            walk(s, out);
        }
    }

    fn ends_with_one_line(text: &str) -> bool {
        let lines: Vec<&str> = text.trim_end().lines().collect();
        lines.last() == Some(&PAIML_LINE) && lines.iter().filter(|l| **l == PAIML_LINE).count() == 1
    }

    #[test]
    fn c1_every_help_screen_ends_with_one_paiml_line() {
        big_stack(|| {
            let mut all = Vec::new();
            walk(&with_paiml_line(Cli::command()), &mut all);
            assert!(all.len() > 50);
            for mut c in all {
                let name = c.get_name().to_string();
                assert!(
                    ends_with_one_line(&c.render_long_help().to_string()),
                    "long {name}"
                );
                assert!(
                    ends_with_one_line(&c.render_help().to_string()),
                    "short {name}"
                );
            }
        });
    }

    #[test]
    fn c1_existing_after_help_is_kept() {
        let cmd = with_paiml_line(Command::new("x").after_help("Examples: x"));
        let help = cmd.clone().render_help().to_string();
        assert!(help.contains("Examples: x"));
        assert!(ends_with_one_line(&help));
    }

    #[test]
    fn c1_cli_version_string_ends_with_line() {
        let v = big_stack(|| Cli::command().render_version());
        assert!(ends_with_one_line(&v), "{v:?}");
    }
}
