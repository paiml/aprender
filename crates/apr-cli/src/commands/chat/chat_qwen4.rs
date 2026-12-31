//! `apr chat` on a `qwen4exp` GGUF (#8079). The prompt rule is that of `apr run`: the file's own
//! chat template with `--thinking`, the whole conversation at every turn, an answer that ends at
//! the end mark. An option is obeyed or refused by name.

use super::{chat_backend_report, forced_gpu_turn_check, print_welcome_banner_for, read_repl_line};
use super::{render_assistant_turn, session_exit_result, ChatConfig, CliError, ModelFormat};
use crate::commands::qwen4_run::{decode_for_run, open_for_run};
use crate::commands::qwen4_run::{Qwen4CpuSession, Qwen4Sampling};
use colored::Colorize;
use realizar::chat_template::ChatMessage;
use realizar::control_marks::{refuse_control_marks, ControlMarks};
use std::path::Path;

/// What a user asked for that this session has not built, refused by name.
pub(super) fn refuse_unbuilt_flags(flags: &[(bool, &str)]) -> Result<(), CliError> {
    match flags.iter().find(|(given, _)| *given) {
        Some((_, flag)) => Err(CliError::InvalidInput(format!(
            "{flag} is not built for qwen4exp chat yet: refused, not ignored (#8079)"
        ))),
        None => Ok(()),
    }
}

/// Every chat option is named: a new field of [`ChatConfig`] does not compile until somebody
/// decides here that a Qwen4 chat obeys it or refuses it by name. Never add `..`.
fn check_options(config: &ChatConfig) -> Result<(), CliError> {
    let ChatConfig {
        // Obeyed: each turn, the first message, the device and the closing report.
        max_tokens: _,
        system: _,
        thinking: _,
        force_cpu: _,
        accel_forced: _,
        json: _,
        // Obeyed inside their range, refused by name outside it.
        temperature,
        top_p,
        // Refused by name.
        inspect,
        trace,
        trace_output,
    } = config;
    refuse_unbuilt_flags(&[
        (*inspect, "--inspect"),
        (*trace, "--trace"),
        (trace_output.is_some(), "--trace-output"),
    ])?;
    let why = if !temperature.is_finite() || *temperature < 0.0 {
        "--temperature must be 0 or more"
    } else if !(0.0..=1.0).contains(top_p) {
        "--top-p must be between 0 and 1"
    } else {
        return Ok(());
    };
    Err(CliError::InvalidInput(format!("{why} (#8079)")))
}

/// What a reply goes back into the conversation as. With `--thinking on` it starts inside the
/// thinking: the answer is what follows the first end mark of it, and without one there is none.
/// A message here has no field for thinking, so that part is not sent back.
fn answer_part(reply: &str, thinking: Option<bool>) -> Option<&str> {
    if thinking != Some(true) {
        return Some(reply);
    }
    let after = reply.split_once("</think>");
    after.map(|(_, answer)| answer.trim_start_matches('\n'))
}

/// What a chat remembers. `ProvableContracts/Theorems/Inference/ChatHistory.lean` speaks about it.
struct Memory {
    system: Option<String>,
    history: Vec<ChatMessage>,
}

impl Memory {
    /// The messages of a turn: the system text, the kept turns and the question.
    fn sent(&self, input: &str) -> Vec<ChatMessage> {
        let system = self.system.as_deref().map(|s| ChatMessage::system(s));
        let mut messages: Vec<ChatMessage> = system.into_iter().collect();
        messages.extend(self.history.iter().cloned());
        messages.push(ChatMessage::user(input));
        messages
    }

    fn keep(&mut self, input: &str, answer: &str) {
        self.history.push(ChatMessage::user(input));
        self.history.push(ChatMessage::assistant(answer));
    }

    /// `/clear` drops the turns and `/system` sets the system text. What was done, or `None` for
    /// any other word.
    fn command(&mut self, word: &str, rest: &str) -> Option<&'static str> {
        match word {
            "/clear" => {
                self.history.clear();
                Some("Conversation cleared.")
            }
            "/system" => {
                self.system = Some(rest.to_string());
                Some("System prompt set:")
            }
            _ => None,
        }
    }
}

/// The loaded model and the conversation so far.
/// Why `messages` cannot be rendered: one of them spells a control mark of the model. A Qwen4
/// chat is rendered by the file's own template, so each field stands as typed.
fn refuse_marked(marks: &ControlMarks, messages: &[ChatMessage]) -> Result<(), String> {
    let turns: Vec<_> = messages
        .iter()
        .map(|m| vec![m.role.as_str(), m.content.as_str()])
        .collect();
    refuse_control_marks(marks, &turns, "")
}

struct Conversation<'a> {
    sess: Qwen4CpuSession,
    config: &'a ChatConfig,
    memory: Memory,
    on_gpu: bool,
    failed: bool,
}

impl Conversation<'_> {
    /// One user line: render every message, decode, print, and keep both sides. A turn that
    /// fails, or ends inside its thinking, leaves the history as it was.
    fn turn(&mut self, input: &str) -> Result<(), CliError> {
        let messages = self.memory.sent(input);
        // message text is encoded as text: a turn that spells a control mark is not sent
        let marks = self.sess.control_marks();
        if let Err(e) = refuse_marked(&marks, &messages) {
            let shown = render_assistant_turn(Err(e), &mut self.failed);
            println!("{} {shown}\n", "Assistant:".blue().bold());
            return Ok(());
        }
        let use_gpu = self.config.accel_forced && !self.config.force_cpu;
        let max_tokens = self.config.max_tokens;
        let decoded = self
            .sess
            .chat_text(&messages, self.config.thinking)
            .and_then(|p| decode_for_run(&mut self.sess, &p, max_tokens, false, use_gpu));
        match decoded {
            Ok((tokens, text, prompt_n, _, used_gpu)) => {
                self.on_gpu = used_gpu;
                forced_gpu_turn_check(self.config, used_gpu)?;
                println!("{} {text}", "Assistant:".blue().bold());
                let why = self.sess.finish_reason(tokens.len(), max_tokens, prompt_n);
                let made = tokens.len();
                let counts = format!("[{prompt_n} prompt tokens, {made} generated, {why}]");
                println!("{}", counts.dimmed());
                if let Some(answer) = answer_part(&text, self.config.thinking) {
                    self.memory.keep(input, &marks.removed_from(answer));
                } else {
                    println!("The reply ended while still thinking: this turn is not kept.");
                }
            }
            Err(e) => {
                let shown = render_assistant_turn(Err(e.to_string()), &mut self.failed);
                println!("{} {shown}", "Assistant:".blue().bold());
            }
        }
        println!();
        Ok(())
    }

    fn repl(&mut self) -> Result<(), CliError> {
        while let Some(line) = read_repl_line()? {
            if line.is_empty() {
                continue;
            }
            if !line.starts_with('/') {
                self.turn(&line)?;
                continue;
            }
            let (word, rest) = line.split_once(' ').unwrap_or((line.as_str(), ""));
            match word.to_lowercase().as_str() {
                "/quit" | "/exit" | "/q" => break,
                "/system" if rest.trim().is_empty() => {
                    println!("{}", "Usage: /system <prompt>".yellow());
                }
                "/help" | "/h" | "/?" => println!("  /quit  /clear  /system <prompt>  /help"),
                command => match self.memory.command(command, rest.trim()) {
                    Some(done) if command == "/system" => {
                        println!("{} {}", done.yellow(), rest.trim());
                    }
                    Some(done) => println!("{}", done.yellow()),
                    None => println!("{} {word}", "Unknown command:".red()),
                },
            }
        }
        Ok(())
    }
}

/// Load the file, refuse what cannot be served before the first turn, then take turns.
pub(super) fn run(path: &Path, format: ModelFormat, config: &ChatConfig) -> Result<(), CliError> {
    check_options(config)?;
    println!("{}", "Loading model...".cyan());
    let mut sess = open_for_run(path, config.accel_forced && !config.force_cpu)?;
    // A file with no chat format, or no thinking mode for `--thinking on`, is refused here.
    sess.chat_text(&[ChatMessage::user("Hi")], config.thinking)?;
    sess.sampling = Qwen4Sampling {
        temperature: config.temperature,
        top_k: realizar::infer::sampling_top_k(config.temperature, None),
        top_p: Some(config.top_p),
        seed: realizar::sampling::DEFAULT_SEED,
    };
    print_welcome_banner_for(path, format, config);
    if config.thinking == Some(true) {
        let window = sess.max_ctx();
        println!("Earlier thinking is not sent back to the model (window: {window} tokens).");
    }
    let mut talk = Conversation {
        sess,
        config,
        memory: Memory {
            system: config.system.clone(),
            history: Vec::new(),
        },
        on_gpu: false,
        failed: false,
    };
    let outcome = talk.repl();
    println!("{}", "Goodbye!".cyan());
    if config.json {
        println!("{}", chat_backend_report(config, talk.on_gpu));
    }
    outcome?;
    session_exit_result(talk.failed)
}

#[cfg(test)]
#[path = "chat_qwen4_tests.rs"]
mod tests;
