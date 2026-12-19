//! Interactive `>>> ` REPL for `apr run <model>` when no prompt is supplied (FUJ-08).
use crate::commands::run::RunOptions;
use crate::error::Result;
use std::io::{BufRead, Write};

/// Multi-turn REPL session state reusing `tokenizer.chat_template` across turns.
#[derive(Debug, Default)]
pub(crate) struct ReplSession {
    history: Vec<(String, String)>,
}

impl ReplSession {
    pub(crate) fn new() -> Self {
        Self {
            history: Vec::new(),
        }
    }

    pub(crate) fn turn_count(&self) -> usize {
        self.history.len()
    }

    pub(crate) fn clear(&mut self) {
        self.history.clear();
    }

    pub(crate) fn record_turn(&mut self, user: String, assistant: String) {
        self.history.push((user, assistant));
    }

    /// Build the prompt for the next turn, preserving prior turns without double-wrapping turn 1.
    pub(crate) fn format_turn_prompt(&self, user_input: &str) -> String {
        if self.history.is_empty() {
            return user_input.to_string();
        }
        let mut out = String::new();
        for (u, a) in &self.history {
            out.push_str("User: ");
            out.push_str(u);
            out.push_str("\nAssistant: ");
            out.push_str(a);
            out.push('\n');
        }
        out.push_str("User: ");
        out.push_str(user_input);
        out
    }
}

/// Run the interactive `>>> ` REPL loop against arbitrary reader/writer/inference callback.
pub(crate) fn run_repl_loop<R, W, F>(reader: &mut R, writer: &mut W, mut infer: F) -> Result<()>
where
    R: BufRead,
    W: Write,
    F: FnMut(&str) -> Result<String>,
{
    let mut session = ReplSession::new();
    let mut line = String::new();
    loop {
        write!(writer, ">>> ")?;
        writer.flush()?;
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/exit" | "/quit" | "exit" | "quit") {
            break;
        }
        if trimmed == "/clear" {
            session.clear();
            writeln!(writer, "Cleared conversation history.")?;
            continue;
        }
        let prompt = session.format_turn_prompt(trimmed);
        let reply = infer(&prompt)?;
        writeln!(writer, "{reply}")?;
        session.record_turn(trimmed.to_string(), reply);
    }
    Ok(())
}

/// Interactive `>>> ` REPL entry point for `apr run <model>` (reuses `tokenizer.chat_template`).
pub(crate) fn run_interactive_repl(source: &str, base: &RunOptions) -> Result<()> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    run_repl_loop(&mut reader, &mut writer, |turn_prompt| {
        let mut opts = base.clone();
        opts.prompt = Some(turn_prompt.to_string());
        opts.chat_template = true;
        let res = crate::commands::run::run_model(source, &opts)?;
        Ok(res.text)
    })
}

#[cfg(test)]
#[path = "run_repl_tests.rs"]
mod tests;
